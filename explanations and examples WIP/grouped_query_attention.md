# Grouped Query Attention и Multi-Query Attention

## Коротко

Обычный multi-head attention даёт каждой голове свои Query, Key и
Value. `GQA` (Grouped Query Attention) — grouped query attention:
Key и Value общие на группу Query-голов. Одна пара Key и Value
обслуживает несколько Query. На inference — генерации — это резко режет
размер KV cache. Качество почти не падает. `MQA` (Multi-Query
Attention) — multi-query attention — доводит идею до края: один Key и
один Value на все Query-головы. `MHA` (Multi-Head Attention) —
обычный multi-head attention, у каждой головы свои K и V.

## Где это важно

Каждый раз, когда модель на inference пишет новый токен, она кладёт
векторы Key и Value этого токена в KV cache. В обычном MHA кэш хранит
один K и один V на голову, на слой, на токен.

```
Обычный MHA (12 голов):
  Каждый новый токен добавляет: 12 векторов K + 12 векторов V
  Размер кэша на 1000 токенов: 24 × 1000 × head_dim чисел

GQA (12 Q-голов, 4 KV-головы):
  Каждый новый токен добавляет: 4 вектора K + 4 вектора V
  Размер кэша на 1000 токенов: 8 × 1000 × head_dim чисел
  Экономия памяти: кэш в 3 раза меньше

MQA (12 Q-голов, 1 KV-голова):
  Каждый новый токен добавляет: 1 вектор K + 1 вектор V
  Размер кэша на 1000 токенов: 2 × 1000 × head_dim чисел
  Экономия памяти: кэш в 12 раз меньше
```

Экономия настоящая. У модели на 70 миллиардов параметров при генерации
4096 токенов KV cache может занимать гигабайты. Срезать его в 4 или 8
раз — это разница между «влезло в память GPU» и «упало».

## Почему это работает

Точно ли нужны двенадцать отдельных голов Key и Value. В обычном MHA
у каждой головы свой взгляд на вход. Query-головам это разнообразие
нужно. Разные query ищут разные закономерности. Грамматические головы
ищут согласование подлежащего и сказуемого. Смысловые — смысловые
связи. Позиционные — порядок слов.

А Keys и Values столько разнообразия не требуют. Они описывают, что
токен может дать. Токен даёт одну и ту же базовую информацию, какая бы
Query-голова на него ни смотрела. Глагол *sat* несёт один и тот же
смысл и для грамматической головы, и для смысловой. Общие Keys и Values
почти ничего не теряют.

GQA держит баланс. Несколько KV-голов дают Query-головам достаточно
разнообразия. Удачное соотношение — примерно четыре–восемь Query-голов
на одну KV-голову. Дальше качество уже заметно падает.

## Чем код отличается от обычного MHA

Разница маленькая. Обычный MHA проецирует в 3 × d_model для Q, K и V.
GQA проецирует в d_model × d_model + 2 × kv_heads × head_dim.

```python
# Обычный Multi-Head Attention
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        # Проекции: Q (d_model) + K (d_model) + V (d_model)
        # У каждой головы свои Q, K, V

# Grouped Query Attention
class GroupedQueryAttention(nn.Module):
    def __init__(self, d_model, num_heads, num_kv_heads):
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = d_model // num_heads

        # Проекция Q: полный размер (по одной на голову)
        self.q_proj = nn.Linear(d_model, num_heads * self.head_dim, bias=False)

        # Проекции K и V: меньше (по одной на KV-голову)
        kv_dim = num_kv_heads * self.head_dim
        self.k_proj = nn.Linear(d_model, kv_dim, bias=False)
        self.v_proj = nn.Linear(d_model, kv_dim, bias=False)

        self.out_proj = nn.Linear(d_model, d_model, bias=False)
```

Главное отличие: `k_proj` и `v_proj` проецируют в `num_kv_heads × head_dim`,
а не в `num_heads × head_dim`. Меньше KV-проекций. Меньше памяти.
Быстрее inference.

### Прямой проход

На прямом проходе один лишний шаг. KV-головы надо повторить, чтобы
совпало число Query-голов.

```python
def forward(self, x, mask=None):
    batch, seq, d_model = x.shape

    # Q полностью, K и V с меньшим числом голов
    q = self.q_proj(x)
    q = q.reshape(batch, seq, self.num_heads, self.head_dim)
    q = q.permute(0, 2, 1, 3)

    k = self.k_proj(x)
    k = k.reshape(batch, seq, self.num_kv_heads, self.head_dim)
    k = k.permute(0, 2, 1, 3)

    v = self.v_proj(x)
    v = v.reshape(batch, seq, self.num_kv_heads, self.head_dim)
    v = v.permute(0, 2, 1, 3)

    # Повторяем KV-головы, чтобы совпало с Query-головами
    # Пример: 12 Q-голов, 4 KV-головы → каждую KV повторяем 3 раза
    repeat_factor = self.num_heads // self.num_kv_heads
    k = k.repeat_interleave(repeat_factor, dim=1)
    v = v.repeat_interleave(repeat_factor, dim=1)

    # Дальше обычный attention
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))
    weights = F.softmax(scores, dim=-1)
    output = weights @ v

    output = output.transpose(1, 2).contiguous()
    output = output.reshape(batch, seq, d_model)
    return self.out_proj(output)
```

`repeat_interleave` на строке 25 — единственная новая операция. Берёт
четыре KV-головы и каждую повторяет три раза, получается двенадцать.
Двенадцать Query-голов дальше смотрят на эти повторённые KV-головы.

На inference KV cache хранит только `num_kv_heads` Keys и Values на
слой. Повтор делается на лету. Счёт тот же, что у обычного attention.
Меняется только след в памяти.

## Multi-Query Attention: крайний случай

MQA — это GQA с `num_kv_heads`, равным 1. Один Key и один Value на все
Query-головы. Коэффициент повтора равен `num_heads`.

```python
# MQA: num_kv_heads = 1
# k_proj проецирует всего в 1 × head_dim измерений
# v_proj проецирует всего в 1 × head_dim измерений
# repeat_interleave(num_heads) размножает под Query-головы
```

MQA придумали в Google в 2019 для моделей перевода. Памяти экономит
максимум, но качество падает сильнее, чем у GQA. PaLM и Gemini берут
MQA успешно: модели достаточно большие, и потеря от общих голов
перекрывается выигрышем от масштаба.

## Кто что использует

| Модель | Архитектура | Q-головы | KV-головы | Соотношение |
|---|---|---|---|---|
| GPT-2 | MHA | 12 | 12 | 1:1 |
| GPT-3 | MHA | 96 | 96 | 1:1 |
| LLaMA 1 | MHA | разное | разное | 1:1 |
| LLaMA 2 7B/13B | MHA | 32 | 32 | 1:1 |
| LLaMA 2 70B | GQA | 64 | 8 | 8:1 |
| LLaMA 3 8B | GQA | 32 | 8 | 4:1 |
| LLaMA 3 70B | GQA | 64 | 8 | 8:1 |
| Mistral 7B | GQA | 32 | 8 | 4:1 |
| Gemma 7B | MHA | 16 | 16 | 1:1 |
| PaLM | MQA | разное | 1 | разное |
| Gemini | MQA | разное | 1 | разное |

Тренд ясный. Мелкие модели оставляют MHA: KV cache и так небольшой.
Крупные переходят на GQA: на масштабе память уже важна. Совсем большие
иногда жмут до MQA ради максимума экономии.

## Когда ставить GQA в свою модель

Модель меньше примерно 13 миллиардов параметров — хватит MHA. KV cache
маленький. Экономия от GQA не стоит возни с кодом.

Модель от 13 до 70 миллиардов — GQA в самую точку. Бери соотношение
4:1 или 8:1. Экономия памяти заметная. Потеря качества почти не
измеряется.

Модель больше 70 миллиардов и много одновременных пользователей —
смотри на MQA. Жёсткая экономия памяти даёт больше пользователей на одну
GPU. Качество падает заметно, но по деньгам часто выгоднее.

## Полный пример кода GQA

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class GroupedQueryAttention(nn.Module):
    def __init__(self, d_model, num_heads, num_kv_heads, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0
        assert num_heads % num_kv_heads == 0

        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = d_model // num_heads
        self.repeat = num_heads // num_kv_heads

        self.q_proj = nn.Linear(d_model, num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, mask=None):
        batch, seq, _ = x.shape

        q = self.q_proj(x)
        q = q.reshape(batch, seq, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        k = self.k_proj(x)
        k = k.reshape(batch, seq, self.num_kv_heads, self.head_dim).permute(0, 2, 1, 3)
        k = k.repeat_interleave(self.repeat, dim=1)

        v = self.v_proj(x)
        v = v.reshape(batch, seq, self.num_kv_heads, self.head_dim).permute(0, 2, 1, 3)
        v = v.repeat_interleave(self.repeat, dim=1)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))

        weights = F.softmax(scores, dim=-1)
        output = weights @ v

        output = output.transpose(1, 2).contiguous()
        output = output.reshape(batch, seq, self.num_heads * self.head_dim)
        return self.out_proj(output)


# Сравнение по памяти
d_model = 4096
num_heads = 32
num_kv_heads = 8
seq_len = 2048
head_dim = d_model // num_heads

mha_kv_size = 2 * num_heads * seq_len * head_dim          # K + V
gqa_kv_size = 2 * num_kv_heads * seq_len * head_dim        # K + V

print(f"KV cache MHA на слой: {mha_kv_size * 2 / 1e6:.1f} МБ (bfloat16)")
print(f"KV cache GQA на слой: {gqa_kv_size * 2 / 1e6:.1f} МБ (bfloat16)")
print(f"Экономия памяти: в {mha_kv_size / gqa_kv_size:.1f} раза")

# На 80 слоёв:
print(f"\nДля модели на 80 слоёв:")
print(f"Весь KV cache MHA: {mha_kv_size * 80 * 2 / 1e9:.2f} ГБ")
print(f"Весь KV cache GQA: {gqa_kv_size * 80 * 2 / 1e9:.2f} ГБ")
```

## Что запомнить

GQA делит головы Key и Value на группы Query-голов. KV cache на
inference меньше во столько раз, сколько Query-голов на одну KV-голову.
Стандарт — 4:1 или 8:1. Качество почти не падает. На масштабе экономия
памяти огромная.

MQA — крайний случай: одна KV-голова на все Query-головы. Максимум
экономии, заметная потеря качества. Так делают PaLM и Gemini, где
модель достаточно большая, чтобы это перекрыть.

От обычного attention код почти не отличается. Отдельные проекции Q, K
и V разного размера. Одна операция repeat interleave. Остальной счёт
attention тот же.

Модель меньше 13 миллиардов — бери обычный MHA. Крупнее — переходи на
GQA. Экономия памяти решает, будет модель обслуживать людей или вылетит
из памяти GPU через несколько сотен токенов.
