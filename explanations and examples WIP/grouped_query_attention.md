# Группировка запросов в механизме внимания — GQA и MQA

## Коротко

При обычном многоголовом внимании (MHA, multi-head attention) у каждой головы свои
запросы, ключи и значения. В GQA (grouped-query attention) несколько голов запросов
используют одну общую голову ключей и значений. В MQA (multi-query attention) общая
голова всего одна. Так на инференсе можно заметно сократить KV-кэш (KV cache).

## Где это важно

При генерации модель сохраняет в KV-кэше ключи и значения обработанных токенов. При
обычном MHA на каждый токен в каждом слое приходится пара векторов K и V для каждой
головы.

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

При генерации тысяч токенов в большой модели кэш может занимать гигабайты.
Группировка позволяет освободить часть этой памяти.

## Почему это работает

Всегда ли нужны отдельные ключи и значения для каждой головы? Запросам полезно
разнообразие: разные головы могут выделять грамматические, смысловые или позиционные
связи.

Ключи и значения описывают информацию, которую позиция может передать. Несколько
голов вполне могут задавать разные вопросы к одному и тому же набору признаков. На
этом и основана группировка.

Обычно рассматривают несколько голов запросов на одну KV-голову. Например, отношения
4:1 и 8:1 сокращают кэш в четыре и восемь раз. Влияние на качество зависит от модели
и обучения.

## Чем код отличается от обычного MHA

В MHA суммарная ширина трёх проекций равна `3 × d_model`. В GQA ширина проекции
запросов остаётся равной `d_model`, а проекции ключей и значений имеют по
`num_kv_heads × head_dim` выходов.

```python
# Обычный Multi-Head Attention
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        # Проекции: Q (d_model) + K (d_model) + V (d_model)
        # У каждой головы свои Q, K, V

# Внимание с группировкой запросов (GQA)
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

Главное отличие: `k_proj` и `v_proj` проецируют в `num_kv_heads × head_dim`, а не в
`num_heads × head_dim`. Меньше KV-проекций. Меньше памяти. Быстрее инференс.

### Прямой проход

На прямом проходе один лишний шаг. KV-головы надо повторить, чтобы совпало число
Q-голов.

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

    # Повторяем KV-головы, чтобы совпало с Q-головами
    # Пример: 12 Q-голов, 4 KV-головы → каждую KV повторяем 3 раза
    repeat_factor = self.num_heads // self.num_kv_heads
    k = k.repeat_interleave(repeat_factor, dim=1)
    v = v.repeat_interleave(repeat_factor, dim=1)

    # Дальше обычное внимание
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))
    weights = F.softmax(scores, dim=-1)
    output = weights @ v

    output = output.transpose(1, 2).contiguous()
    output = output.reshape(batch, seq, d_model)
    return self.out_proj(output)
```

В учебной реализации `repeat_interleave` повторяет каждую из четырёх KV-голов три
раза, чтобы получить значения для двенадцати голов запросов.

При инференсе на каждый токен в каждом слое хранят только `num_kv_heads` пар ключей и
значений. Повторы в этом примере создаются перед вычислением внимания.

## MQA — одна общая голова ключей и значений

Если `num_kv_heads = 1`, все головы запросов используют одни и те же векторы ключа и
значения. В учебном коде коэффициент повтора тогда равен `num_heads`.

```python
# MQA: num_kv_heads = 1
# k_proj проецирует всего в 1 × head_dim измерений
# v_proj проецирует всего в 1 × head_dim измерений
# repeat_interleave(num_heads) размножает под Q-головы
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
| LLaMA 2 7B / 13B | MHA | 32 / 40 | 32 / 40 | 1:1 |
| LLaMA 2 70B | GQA | 64 | 8 | 8:1 |
| LLaMA 3 8B | GQA | 32 | 8 | 4:1 |
| LLaMA 3 70B | GQA | 64 | 8 | 8:1 |
| Mistral 7B | GQA | 32 | 8 | 4:1 |
| Gemma 7B | MHA | 16 | 16 | 1:1 |
| PaLM | MQA | разное | 1 | разное |
| Gemini | MQA | разное | 1 | разное |

В одних моделях используют обычное многоголовое внимание, в других — GQA или MQA.
Выбор зависит от длины контекста, числа одновременных запросов и доступной памяти.

## Когда ставить GQA в свою модель

Для небольшой учебной модели MHA проще реализовать. Если кэш занимает мало места,
выигрыш от группировки тоже мал.

Если кэш ограничивает доступную длину контекста или размер батча, можно сравнить GQA
с отношениями 4:1 и 8:1. Проверь память, скорость генерации и качество.

При особенно жёстких ограничениях памяти можно попробовать MQA. Одна KV-голова даёт
наибольшую экономию, но столь сильное объединение способно повлиять на качество.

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

print(f"KV-кэш MHA на слой: {mha_kv_size * 2 / 1e6:.1f} МБ (bfloat16)")
print(f"KV-кэш GQA на слой: {gqa_kv_size * 2 / 1e6:.1f} МБ (bfloat16)")
print(f"Экономия памяти: в {mha_kv_size / gqa_kv_size:.1f} раза")

# На 80 слоёв:
print(f"\nДля модели на 80 слоёв:")
print(f"Весь KV-кэш MHA: {mha_kv_size * 80 * 2 / 1e9:.2f} ГБ")
print(f"Весь KV-кэш GQA: {gqa_kv_size * 80 * 2 / 1e9:.2f} ГБ")
```

## Что запомнить

В GQA несколько голов запросов используют общие ключи и значения. При группировке 4:1
или 8:1 KV-кэш занимает соответственно в четыре или восемь раз меньше места, чем при
MHA с тем же количеством голов запросов.

MQA — крайний случай: одна KV-голова на все Q-головы. Максимум экономии, заметная
потеря качества. Так делают PaLM и Gemini, где модель достаточно большая, чтобы это
перекрыть.

У GQA и MHA одинаковая формула внимания. Изменяются размеры проекций K и V и
соответствие между головами запросов и KV-головами.

Выбирать архитектуру стоит по требованиям к памяти и качеству. Даже при равном числе
параметров нужный объём кэша зависит от длины последовательности и числа
одновременных запросов.
