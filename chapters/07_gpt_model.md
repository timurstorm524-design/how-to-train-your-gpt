# Глава 7 — Целая модель GPT

## Что собираем

После шести глав с деталями склеиваем их в **целую языковую модель**. По схеме это тот же класс, что LLaMA 3, Mistral и Qwen 2.5 — ужатый, чтобы влез на твою GPU.

`GPT` — языковая модель. `Decoder-only` — только декодер: смотрит на уже написанное и продолжает вправо, без encoder.

```mermaid
graph TD
    Input["Вход: ID токенов<br/>[batch, seq]"] --> Emb["Token Embedding<br/>[batch, seq, d_model]"]
    Emb --> Drop["Dropout"]
    Drop --> TB1["Блок Transformer 1"]
    TB1 --> TB2["Блок Transformer 2"]
    TB2 --> Dots["..."]
    Dots --> TBN["Блок Transformer N"]
    TBN --> FN["Финальный RMSNorm"]
    FN --> Head["LM Head<br/>[batch, seq, vocab_size]"]
    Head --> Loss["Cross-Entropy Loss<br/>(на обучении)"]
    Head --> Sample["Сэмпл следующего токена<br/>(на генерации)"]
```

`Token` — кусок текста после `tokenizer` (нарезка текста). `Embedding` — вектор токена. `Dropout` — на обучении случайно обнуляет часть сигналов. `Transformer` — блок: `attention` (внимание) + `FFN` (feed-forward) + `residual` (остаточная связь). `RMSNorm` — нормализация по RMS. `lm_head` — выходная голова: из `d_model` в словарь. `Logits` — сырые оценки до softmax. `Loss` — число «насколько ошиблись». `d_model` — размерность вектора.

## Конфиг — «рецепт» модели

```python
from dataclasses import dataclass


@dataclass
class GPTConfig:
    """
    ЧТО: Все гиперпараметры в одном месте.
    ЗАЧЕМ: Сменить размер модели — одна строка. Не искать по коду.
    """
    # ===== Архитектура =====
    vocab_size: int = 50257        # ЧТО: 50 257 уникальных токенов в словаре GPT-2
    d_model: int = 768             # ЧТО: Каждый токен становится вектором на 768
                                   # ЗАЧЕМ: Больше = тоньше оттенки смысла, больше счёта
    num_heads: int = 12            # ЧТО: 12 голов attention (12 × 64 = 768)
    num_layers: int = 12           # ЧТО: 12 блоков transformer друг на друге
                                   # ЗАЧЕМ: Глубже = лучше рассуждает, труднее учить
    max_seq_len: int = 1024        # ЧТО: Сколько токенов модель ест за раз

    # ===== Регуляризация (чтобы не переобучиться) =====
    dropout: float = 0.1           # ЧТО: На обучении случайно выключать 10% нейронов
    embd_dropout: float = 0.1      # ЧТО: Dropout сразу после lookup embedding

    # ===== Обучение =====
    learning_rate: float = 3e-4    # ЧТО: Размер шага обновления весов
    weight_decay: float = 0.1      # ЧТО: Штраф за большие веса (L2-регуляризация)
    warmup_steps: int = 2000       # ЧТО: Первые 2000 шагов плавно поднимаем LR
    max_steps: int = 100000        # ЧТО: Всего итераций обучения
    batch_size: int = 8            # ЧТО: Сколько последовательностей на шаг GPU
    grad_accum_steps: int = 4      # ЧТО: Накопить градиент (эффективный batch = 8×4 = 32)
    betas: tuple = (0.9, 0.95)    # ЧТО: Коэффициенты момента AdamW
    eps: float = 1e-8              # ЧТО: Маленькая константа, чтобы не делить на ноль

    def __post_init__(self):
        """Проверить, что конфиг согласован."""
        assert self.d_model % self.num_heads == 0, (
            f"d_model ({self.d_model}) must be divisible by "
            f"num_heads ({self.num_heads})"
        )
```

`num_heads` — число голов attention. `head_dim` здесь = `d_model / num_heads`.

## Целая модель GPT

`Weight tying` — общие веса у embedding и lm_head. `Softmax` в `generate` превращает logits в вероятности. `Causal mask` — маска «не подглядывай в будущее». `RoPE` живёт внутри блоков, не в этом классе.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class GPT(nn.Module):
    """
    ЧТО: Полная decoder-only языковая модель на Transformer.
    ЗАЧЕМ: Один класс склеивает всё, что мы собрали:
         embedding → N× блоков transformer → выходная проекция.

         Decoder-only значит: текст идёт слева направо
         (causal / авторегрессия), без encoder, который
         смотрел бы на всю последовательность сразу.

         Тот же класс архитектуры, что:
         GPT-2 (12 слоёв, 768 размерностей), GPT-3 (96 слоёв, 12288),
         LLaMA 3 (32–80 слоёв), Mistral (32 слоя)
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        # ===== 1. TOKEN EMBEDDING =====
        # ЧТО: Таблица: ID токена → плотный вектор
        # ЗАЧЕМ: Целые числа (ID) превратить в непрерывные векторы,
        #      с которыми умеет работать нейросеть.
        #      Форма: [50257, 768] — строка на каждый токен словаря
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)

        # ЧТО: Dropout на embedding
        # ЗАЧЕМ: Ранний dropout не даёт модели зазубрить
        #      конкретные значения embedding на обучении
        self.embd_dropout = nn.Dropout(config.embd_dropout)

        # ===== 2. БЛОКИ TRANSFORMER =====
        # ЧТО: Стопка из N одинаковых слоёв transformer
        # ЗАЧЕМ: nn.ModuleList регистрирует каждый блок, чтобы PyTorch
        #      вёл их параметры на обучении. Обычный список Python
        #      НЕ попадёт в граф!
        #
        #      Каждый блок: RMSNorm → Attention(+residual) → RMSNorm → FFN(+residual)
        self.layers = nn.ModuleList([
            TransformerBlock(
                d_model=config.d_model,
                num_heads=config.num_heads,
                dropout=config.dropout
            )
            for _ in range(config.num_layers)
        ])

        # ===== 3. ФИНАЛЬНАЯ НОРМАЛИЗАЦИЯ =====
        # ЧТО: Ещё один RMSNorm перед выходной головой
        # ЗАЧЕМ: Выход последнего блока сырой (без нормы).
        #      Нормализуем до проекции в словарь, чтобы
        #      lm_head получил чистый, хорошо масштабированный вход.
        self.final_norm = RMSNorm(config.d_model)

        # ===== 4. LM HEAD (выходная проекция) =====
        # ЧТО: Линейная проекция: d_model → vocab_size
        # ЗАЧЕМ: Из «понимания» токена на 768 чисел
        #      сделать вектор на 50257 оценок — по одной на
        #      каждый возможный следующий токен.
        #
        #      logits[b, t, v] = «оценка, что токен v — следующее
        #                         слово после позиции t в батче b»
        #      logits — сырые оценки до softmax.
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # ===== 5. WEIGHT TYING =====
        # ЧТО: Общие веса у embedding и lm_head
        # ЗАЧЕМ: Embedding: токен → вектор. lm_head: вектор → токен.
        #      Это ОБРАТНЫЕ операции!
        #
        #      Общие веса дают три плюса:
        #      1. Экономия параметров: экономим 50257×768 = 38.6M
        #         (30% всей GPT-2 small!)
        #      2. Лучшая регуляризация: общая матрица получает
        #         градиент с двух сторон, представления токенов чище
        #      3. Красивая теория: входные и выходные токены
        #         живут в одном смысловом пространстве
        #
        #      Как устроено: self.lm_head.weight указывает на
        #      ТОТ ЖЕ тензор, что self.token_embedding.weight —
        #      PyTorch держит одну память на двоих.
        self.token_embedding.weight = self.lm_head.weight

        # ===== 6. ИНИЦИАЛИЗАЦИЯ ВЕСОВ =====
        # ЧТО: Все веса из Normal(0, 0.02)
        # ЗАЧЕМ: Стартовое распределение критично.
        #      Слишком мелкое → градиенты затухают, модель не учится.
        #      Слишком крупное → активации насыщаются, градиенты взрываются.
        #      std 0.02 даёт значения в основном в [-0.04, 0.04] —
        #      золотая середина для Transformer.
        self.apply(self._init_weights)
        print(f"GPT initialized with {self.get_num_params():,} parameters")

    def _init_weights(self, module: nn.Module):
        """Инициализация весов по схеме GPT-2."""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def get_num_params(self) -> int:
        """Посчитать все учимые параметры (веса + смещения)."""
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor = None
    ) -> tuple:
        """
        ЧТО: Прогнать батч последовательностей токенов через GPT.

        Аргументы:
            input_ids: [batch_size, seq_len] — ID токенов каждой последовательности
            targets:   [batch_size, seq_len] — целевые токены со сдвигом на одну позицию
                       (модель предсказывает input_ids[t+1] по input_ids[t])

        Возвращает:
            logits: [batch, seq_len, vocab_size] — сырые оценки предсказания
            loss:   скаляр — cross-entropy (None, если targets нет)

        Трюк «сдвиг на один»:
            Вход:    [The,  cat,  sat,  on,   the,  mat]
                      ↓     ↓     ↓     ↓     ↓     ↓
            Цель:    [cat,  sat,  on,   the,  mat,  ?]
            Счёт:    P(cat|The) P(sat|The,cat) ... P(mat|The,cat,sat,on,the)

        Датасет уже отдаёт сдвинутые targets — потери считаем на всех позициях.
        """
        batch_size, seq_len = input_ids.shape

        # ===== 1. EMBED ТОКЕНОВ =====
        # Вход:  [batch, seq] ID токенов
        # Выход: [batch, seq, d_model] непрерывные векторы
        x = self.token_embedding(input_ids)
        x = self.embd_dropout(x)

        # ===== 2. СОБРАТЬ CAUSAL MASK =====
        # ЧТО: Нижнетреугольная маска: токен i видит только токены 0..i
        # ЗАЧЕМ: Без неё модель «списывает»: смотрит в будущие
        #      токены, когда угадывает следующий.
        #      Causal mask — маска «не подглядывай в будущее».
        mask = create_causal_mask(seq_len, input_ids.device)

        # ===== 3. СЛОИ TRANSFORMER =====
        # ЧТО: Прогнать через все N блоков подряд
        # ЗАЧЕМ: Каждый слой уточняет представления. Ранние слои
        #      ловят синтаксис. Поздние — смысл.
        for layer in self.layers:
            x = layer(x, mask)

        # ===== 4. ФИНАЛЬНАЯ НОРМАЛИЗАЦИЯ =====
        x = self.final_norm(x)

        # ===== 5. ПРОЕКЦИЯ В СЛОВАРЬ =====
        # ЧТО: Из «понимания» на d_model сделать оценки на vocab_size
        # ЗАЧЕМ: На каждой позиции — оценка для каждого возможного следующего токена.
        #
        # Пример: logits[0, 3, 2603] = 9.2 значит:
        #   «Батч 0, позиция 3, оценка токена 2603 ('mat') равна 9.2»
        #   Выше оценка = модель считает этот токен вероятнее.
        logits = self.lm_head(x)  # [batch, seq_len, vocab_size]

        # ===== 6. ПОСЧИТАТЬ LOSS (только обучение) =====
        loss = None
        if targets is not None:
            # ЧТО: Сопоставить предсказания с целями. В наборе данных цели уже сдвинуты на один токен.
            #
            # На каждой позиции t модель по входу[0..t] предсказывает цель[t],
            # а цель[t] — это следующий токен входа (вход[t+1] в исходном тексте).
            #
            #          Позиция:  0      1      2      3
            #          Вход:     The    cat    sat    on
            #          Цель:     cat    sat    on     the
            #          Logits:   P(cat) P(sat) P(on)  P(the)
            logits_flat = logits.contiguous().view(
                -1, self.config.vocab_size
            )
            targets_flat = targets.contiguous().view(-1)
            loss = F.cross_entropy(logits_flat, targets_flat)

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int = None,
        top_p: float = None,
    ) -> torch.Tensor:
        """
        ЧТО: Дописать последовательность токен за токеном.
        ЗАЧЕМ: На генерации будущих токенов ещё нет — цикл сам
             держит causal-ограничение. temperature / top_k / top_p
             крутят, насколько выбор следующего токена острый или широкий.
        """
        self.eval()
        for _ in range(max_new_tokens):
            if input_ids.shape[1] > self.config.max_seq_len:
                input_ids = input_ids[:, -self.config.max_seq_len:]

            logits, _ = self.forward(input_ids)
            logits = logits[:, -1, :] / temperature

            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, -1:]] = float("-inf")

            if top_p is not None:
                sorted_logits, sorted_indices = torch.sort(
                    logits, descending=True
                )
                cumulative_probs = torch.cumsum(
                    F.softmax(sorted_logits, dim=-1), dim=-1
                )
                # Убрать токены после того, как накопленная вероятность превысила top_p
                sorted_indices_to_remove = cumulative_probs > top_p
                # Сдвиг вправо: первый токен всегда оставляем
                sorted_indices_to_remove[:, 1:] = (
                    sorted_indices_to_remove[:, :-1].clone()
                )
                sorted_indices_to_remove[:, 0] = False
                # Вернуть маску в исходный порядок
                indices_to_remove = sorted_indices_to_remove.scatter(
                    1, sorted_indices, sorted_indices_to_remove
                )
                logits[indices_to_remove] = float("-inf")

            # ===== СЭМПЛ СЛЕДУЮЩЕГО ТОКЕНА =====
            # ЧТО: logits → вероятности → выбрать один токен
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            # ===== ДОПИСАТЬ В ПОСЛЕДОВАТЕЛЬНОСТЬ =====
            input_ids = torch.cat([input_ids, next_token], dim=1)

        return input_ids
```

## nn.Parameter vs register_buffer vs обычный атрибут

Частая путаница. Вот таблица без тумана:

| Тип | Как создаётся | Оптимизатор видит? | В state_dict? | Едет с `.to(device)`? |
|---|---|---|---|---|
| `nn.Parameter` | `nn.Parameter(tensor)` | Да | Да | Да |
| `register_buffer` | `self.register_buffer("name", t)` | Нет | Да | Да |
| Обычный атрибут | `self.x = tensor` | Нет | Нет | Нет |

В нашей модели:
- **nn.Parameter**: все веса (`nn.Linear`, `nn.Embedding` делают их сами)
- **register_buffer**: кэши cos/sin у RoPE (не учатся, но должны ехать на GPU)
- **Обычный**: объект config (не тензор, GPU не нужен)

`RoPE` — поворотное позиционное кодирование. `Softmax` — оценки → вероятности с суммой 1.

## Как на самом деле выглядят logits

```python
# После forward у logits форма [batch=1, seq=6, vocab=50257]:
logits[0, 5, :]  # Предсказания на позиции 5 (угадываем токен 6)
# = массив из 50257 чисел вроде:
# [0.1, -0.3, 0.7, ..., 9.2, ..., -2.1]
#  ^^^^  ^^^^  ^^^^       ^^^^       ^^^^
#  "the" "a"   "an"       "mat"      "xyzzy"

# После softmax: вероятности, сумма 1.0
probs = softmax(logits[0, 5, :])
# [0.0001, 0.0001, 0.0003, ..., 0.45, ..., 0.0000]
#                              ^^^^
#                          у "mat" вероятность 45%

# Топ предсказаний модели на позиции 5:
top5_indices = torch.topk(logits[0, 5, :], 5).indices
# → [2603, 4521, 1234, 8901, 345]  (ID токенов)
# → ["mat", "rug", "floor", "table", "chair"]
```

---

**Назад:** [Глава 6 — Блок Transformer](06_transformer_block.md)
**Дальше:** [Глава 8 — Конвейер обучения](08_training.md)
