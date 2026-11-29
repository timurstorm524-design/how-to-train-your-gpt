# Глава 7 — Собираем GPT

## Что собираем

Теперь объединим детали из предыдущих глав в языковую модель **GPT** (Generative Pre-trained Transformer). Она относится к тому же семейству архитектур из блоков декодера (decoder-only), что LLaMA и Mistral. На каждой позиции модель получает только предшествующий контекст и сам токен, а предсказывает следующий.

```mermaid
graph TD
    Input["Вход: ID токенов<br/>[batch, seq]"] --> Emb["Эмбеддинги токенов<br/>[batch, seq, d_model]"]
    Emb --> Drop["Dropout"]
    Drop --> TB1["Блок трансформера 1"]
    TB1 --> TB2["Блок трансформера 2"]
    TB2 --> Dots["..."]
    Dots --> TBN["Блок трансформера N"]
    TBN --> FN["Финальный RMSNorm"]
    FN --> Head["Выходная проекция<br/>[batch, seq, vocab_size]"]
    Head --> Loss["Кросс-энтропия<br/>(при обучении)"]
    Head --> Sample["Выбор следующего токена<br/>(при генерации)"]
```

На вход подаются ID токенов. Таблица эмбеддингов переводит их в векторы размерности `d_model`. После блоков трансформера и нормализации выходной слой `lm_head` даёт по оценке для каждого токена словаря. Эти оценки до softmax называются **логитами** (logits). Для обучения их сравнивают с правильными ответами с помощью функции потерь.

## Конфигурация модели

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
    num_heads: int = 12            # ЧТО: 12 голов внимания (12 × 64 = 768)
    num_layers: int = 12           # ЧТО: 12 последовательных блоков трансформера
                                   # ЗАЧЕМ: Больше слоёв — больше преобразований и вычислений
    max_seq_len: int = 1024        # ЧТО: Сколько токенов модель ест за раз

    # ===== Регуляризация (чтобы не переобучиться) =====
    dropout: float = 0.1           # ЧТО: На обучении случайно выключать 10% нейронов
    embd_dropout: float = 0.1      # ЧТО: Dropout сразу после выбора эмбеддингов

    # ===== Обучение =====
    learning_rate: float = 3e-4    # ЧТО: Размер шага обновления весов
    weight_decay: float = 0.1      # ЧТО: Затухание весов в AdamW, отдельно от градиентного шага
    warmup_steps: int = 2000       # ЧТО: Первые 2000 шагов плавно поднимаем LR
    max_steps: int = 100000        # ЧТО: Всего итераций обучения
    batch_size: int = 8            # ЧТО: Сколько последовательностей на шаг GPU
    grad_accum_steps: int = 4      # ЧТО: Накопить градиент (эффективный размер батча = 8×4 = 32)
    betas: tuple = (0.9, 0.95)    # ЧТО: Коэффициенты момента AdamW
    eps: float = 1e-8              # ЧТО: Маленькая константа, чтобы не делить на ноль

    def __post_init__(self):
        """Проверить, что конфиг согласован."""
        assert self.d_model % self.num_heads == 0, (
            f"d_model ({self.d_model}) must be divisible by "
            f"num_heads ({self.num_heads})"
        )
```

`num_heads` — число голов внимания. `head_dim` здесь = `d_model / num_heads`.

## Полная модель GPT

Входная таблица эмбеддингов и выходной слой `lm_head` используют одну матрицу весов (weight tying). Причинная маска ограничивает доступ к будущим токенам, а за кодирование позиции с помощью RoPE отвечают блоки внимания.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class GPT(nn.Module):
    """
    ЧТО: Языковая модель на основе декодера трансформера.
    ЗАЧЕМ: Один класс склеивает всё, что мы собрали:
         эмбеддинги → N блоков трансформера → выходная проекция.

         Decoder-only значит: текст идёт слева направо
         (авторегрессия), без энкодера, который
         смотрел бы на всю последовательность сразу.

         Тот же класс архитектуры, что:
         GPT-2 (12 слоёв, 768 размерностей), GPT-3 (96 слоёв, 12288),
         LLaMA 3 (32–80 слоёв), Mistral (32 слоя)
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        # ===== 1. ЭМБЕДДИНГИ ТОКЕНОВ =====
        # ЧТО: Таблица: ID токена → плотный вектор
        # ЗАЧЕМ: Целые числа (ID) превратить в непрерывные векторы,
        #      с которыми умеет работать нейросеть.
        #      Форма: [50257, 768] — строка на каждый токен словаря
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)

        # ЧТО: Dropout для эмбеддингов
        # ЗАЧЕМ: Ранний dropout не даёт модели зазубрить
        #      конкретные координаты эмбеддингов на обучении
        self.embd_dropout = nn.Dropout(config.embd_dropout)

        # ===== 2. БЛОКИ TRANSFORMER =====
        # ЧТО: Последовательность из N блоков одинаковой архитектуры
        # ЗАЧЕМ: nn.ModuleList регистрирует каждый блок, чтобы PyTorch
        #      включил их параметры в model.parameters() и state_dict().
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
        # ЧТО: Общие веса у таблицы эмбеддингов и lm_head
        # ЗАЧЕМ: Эмбеддинг выбирает строку матрицы по ID. Выходной слой
        #      сравнивает скрытый вектор со всеми строками этой матрицы.
        #
        #      Общие веса дают три плюса:
        #      1. Экономия параметров: экономим 50257×768 = 38,6 млн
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
        print(f"Модель GPT создана. Параметров: {self.get_num_params():,}")

    def _init_weights(self, module: nn.Module):
        """Инициализация весов по схеме GPT-2."""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def get_num_params(self) -> int:
        """Посчитать все обучаемые параметры (веса + смещения)."""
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
            loss:   скаляр — кросс-энтропия (None, если targets нет)

        Трюк «сдвиг на один»:
            Вход:    [The,  cat,  sat,  on,   the,  mat]
                      ↓     ↓     ↓     ↓     ↓     ↓
            Цель:    [cat,  sat,  on,   the,  mat,  ?]
            Прогноз: P(cat|The) P(sat|The,cat) ... P(mat|The,cat,sat,on,the)

        Датасет уже отдаёт сдвинутые targets — потери считаем на всех позициях.
        """
        batch_size, seq_len = input_ids.shape

        # ===== 1. ПОЛУЧИТЬ ЭМБЕДДИНГИ =====
        # Вход:  [batch, seq] ID токенов
        # Выход: [batch, seq, d_model] непрерывные векторы
        x = self.token_embedding(input_ids)
        x = self.embd_dropout(x)

        # ===== 2. СОЗДАТЬ ПРИЧИННУЮ МАСКУ =====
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
        # ЧТО: Преобразовать скрытый вектор в оценки всех токенов словаря
        # ЗАЧЕМ: На каждой позиции — оценка для каждого возможного следующего токена.
        #
        # Пример: logits[0, 3, 2603] = 9.2 значит:
        #   «Батч 0, позиция 3, оценка токена 2603 ('mat') равна 9.2»
        #   Выше оценка = модель считает этот токен вероятнее.
        logits = self.lm_head(x)  # [batch, seq_len, vocab_size]

        # ===== 6. ВЫЧИСЛИТЬ ПОТЕРИ, ЕСЛИ ПЕРЕДАНЫ ЦЕЛИ =====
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
        ЗАЧЕМ: при генерации вызываем forward для доступного контекста.
             Температура, top_k и top_p управляют выбором продолжения.

        """
        self.eval()
        for _ in range(max_new_tokens):
            context = input_ids[:, -self.config.max_seq_len:]
            logits, _ = self.forward(context)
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

            # ===== ВЫБРАТЬ СЛЕДУЮЩИЙ ТОКЕН =====
            # ЧТО: logits → вероятности → выбрать один токен
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            # ===== ДОПИСАТЬ В ПОСЛЕДОВАТЕЛЬНОСТЬ =====
            input_ids = torch.cat([input_ids, next_token], dim=1)

        return input_ids
```

## Параметр, буфер и обычный атрибут

Что произойдёт с тензором, если модель сохранить или перенести на GPU? Это зависит от того, как его зарегистрировали в модуле.

| Тип | Как создаётся | Есть в `model.parameters()`? | Есть в `state_dict()`? | Переносится с `.to(device)`? |
|---|---|---|---|---|
| Параметр | `self.w = nn.Parameter(tensor)` | Да | Да | Да |
| Буфер | `self.register_buffer("name", tensor)` | Нет | Да, по умолчанию | Да |
| Обычный атрибут | `self.x = tensor` | Нет | Нет | Нет |

Веса линейных слоёв и эмбеддингов — параметры. Таблицы синусов и косинусов для RoPE — буферы: модель использует их на GPU, но их значения заданы заранее. Конфигурация `config` — обычный объект Python.

## Как выглядят логиты

```python
# После forward у logits форма [batch=1, seq=6, vocab=50257]:
logits[0, 5, :]  # Предсказания на позиции 5 (угадываем токен 6)
# = массив из 50257 чисел вроде:
# [0.1, -0.3, 0.7, ..., 9.2, ..., -2.1]
#  ^^^^  ^^^^  ^^^^       ^^^^       ^^^^
#  "the" "a"   "an"       "mat"      "xyzzy"

# После softmax: вероятности, сумма 1.0
probs = F.softmax(logits[0, 5, :], dim=-1)
# [0.0001, 0.0001, 0.0003, ..., 0.45, ..., 0.0000]
#                              ^^^^
#                          у "mat" вероятность 45%

# Посмотрим пять самых вероятных продолжений и их вероятности:
top5 = torch.topk(probs, 5)
for token_id, probability in zip(top5.indices.tolist(), top5.values.tolist()):
    print(tokenizer.decode([token_id]), probability)
```

---

**Назад:** [Глава 6 — Блок трансформера](06_transformer_block.md)
**Дальше:** [Глава 8 — Конвейер обучения](08_training.md)
