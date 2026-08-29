# Шпаргалка: всё в одном месте

## Размеры моделей

| Модель | Слои | d_model | Головы | Head Dim | Параметры |
|---|---|---|---|---|---|
| Tiny (наш дефолт) | 4 | 256 | 4 | 64 | 17.1M |
| GPT-2 Small | 12 | 768 | 12 | 64 | 124M |
| GPT-2 Medium | 24 | 1024 | 16 | 64 | 350M |
| GPT-2 Large | 36 | 1280 | 20 | 64 | 774M |
| GPT-3 1.3B | 24 | 2048 | 32 | 64 | 1.3B |
| GPT-3 6.7B | 32 | 4096 | 32 | 128 | 6.7B |
| GPT-3 175B | 96 | 12288 | 96 | 128 | 175B |
| LLaMA 7B | 32 | 4096 | 32 | 128 | 7B |
| LLaMA 13B | 40 | 5120 | 40 | 128 | 13B |
| LLaMA 70B | 80 | 8192 | 64 | 128 | 70B |

## Формула числа параметров

Для нашей модели со SwiGLU и weight tying:

```
Эмбеддинг:        vocab_size × d_model
На блок QKV:      3 × d_model × d_model
На блок Output:   d_model × d_model
На блок SwiGLU:   3 × d_model × (4 × d_model)
На блок Norms:    2 × d_model
LM Head:          0 (веса общие с эмбеддингом)
```

Эквивалент GPT-2 Small (768 измерений, 12 слоёв, словарь 50257):
```
152M всего = 38.6M (эмбеддинг) + 113.3M (12 блоков) + 768 (norm)
```

## Гиперпараметры обучения

| Параметр | У нас | Диапазон | Заметки |
|---|---|---|---|
| Learning rate | 3e-4 | 1e-5–5e-4 | На fine-tuning ниже (1e-5–5e-5) |
| Weight decay | 0.1 | 0.01–0.3 | Только на параметрах 2D+. Не на norm/bias |
| Betas | (0.9, 0.95) | : | Дефолты LLaMA. Не трогай |
| Epsilon | 1e-8 | : | Крутить не надо |
| Шаги warmup | 2000 | 500–5000 | ~5% всех шагов |
| Max steps | 100K | Зависит от данных | Больше данных — больше шагов |
| Batch size | 8 (× 4 accum) | Сколько влезет | Эффективный batch = 32 |
| Grad clip | 1.0 | 0.5–2.0 | 1.0 — стандарт |
| Dropout | 0.1 | 0.0–0.3 | Выше — сильнее регуляризация |

## Параметры sampling

| Параметр | Дефолт | Когда |
|---|---|---|
| temperature | 0.8 | Общий случай. Ниже — собраннее (0.3–0.5), выше — живее (1.2–1.5) |
| top_k | 50 | Режет бессмысленные токены. 0 = выкл |
| top_p | 0.9 | Адаптивный порог. 1.0 = выкл |
| max_new_tokens | 100 | Зависит от задачи. Длиннее для рассказов, короче для ответов |

## Главные формулы

### Embedding
```
output = self.embed(token_ids)
С RoPE без масштабирования (соглашение LLaMA)
```

### Углы поворота RoPE
```
θ_i = p / (10000^(2i / d_head))
cos_cached = cos(θ_i)  для всех p и i
sin_cached = sin(θ_i)  для всех p и i
x_rotated = x * cos + rotate_half(x) * sin
```

### Attention
```
Q = input @ W_q   [batch, heads, seq, head_dim]
K = input @ W_k   [batch, heads, seq, head_dim]
V = input @ W_v   [batch, heads, seq, head_dim]

Q_rot = RoPE(Q, seq_len)
K_rot = RoPE(K, seq_len)

scores = Q_rot @ K_rot^T / sqrt(head_dim)   [batch, heads, seq, seq]
scores = masks(scores)                        (causal: верхний треугольник = -inf)
weights = softmax(scores, dim=-1)              (сумма по строке = 1.0)
output = weights @ V                          [batch, heads, seq, head_dim]

склеить головы → [batch, seq, d_model]
output = concat @ W_o
```

### RMSNorm
```
rms = sqrt(mean(x^2) + eps)
output = x / rms * weight
```

### SwiGLU FFN
```
h = SiLU(input @ W1)     [batch, seq, 4×d_model]
g = input @ W2           [batch, seq, 4×d_model]
output = (h * g) @ W3     [batch, seq, d_model]
```

### Cross-entropy loss
```
loss = -log(P_model(true_token))
Для случайной модели: loss ≈ ln(vocab_size) = ln(50257) ≈ 10.82
```

### Шаг AdamW
```
momentum = β1 × momentum + (1 - β1) × gradient
velocity = β2 × velocity + (1 - β2) × gradient^2

m_hat = momentum / (1 - β1^step)
v_hat = velocity / (1 - β2^step)

weight = weight * (1 - lr * weight_decay)     (отдельно)
weight = weight - lr * m_hat / (sqrt(v_hat) + ε)
```

### Расписание cosine warmup
```
if step < warmup:
    lr = max_lr * step / warmup
else:
    progress = (step - warmup) / (total - warmup)
    lr = min_lr + (max_lr - min_lr) * 0.5 * (1 + cos(π * progress))
```

### Обрезка градиента
```
total_norm = sqrt(Σ grad_i^2)
if total_norm > max_norm:
    scale = max_norm / total_norm
    grad_i *= scale для всех i
```

## Память (примерно)

| Размер модели | Веса bfloat16 | Оптимизатор (AdamW) | Всего (без batch) |
|---|---|---|---|
| 17M (tiny) | 34 МБ | 136 МБ | 170 МБ |
| 152M (GPT-2 small) | 304 МБ | 1.2 ГБ | 1.5 ГБ |
| 7B (LLaMA) | 14 ГБ | 56 ГБ | 70 ГБ |
| 70B (LLaMA) | 140 ГБ | 560 ГБ | 700 ГБ |

Состояния оптимизатора = 2 × params × 4 байта (float32). Градиенты =
params × 4 байта. Память обучения ≈ 2×веса + 2×оптимизатор + градиенты
+ активации. С весами bfloat16: ~8 байт на параметр на полное обучение.

## Соглашения по формам

| Часть | Форма входа | Форма выхода |
|---|---|---|
| Tokenizer | текст | [batch, seq] |
| Embedding | [batch, seq] | [batch, seq, d_model] |
| RoPE | [batch, heads, seq, head_dim] | Та же |
| Attention (внутренние Q/K/V) | [batch, heads, seq, head_dim] | Та же |
| Attention (снаружи) | [batch, seq, d_model] | [batch, seq, d_model] |
| RMSNorm | [batch, seq, d_model] | Та же |
| SwiGLU | [batch, seq, d_model] | Та же |
| TransformerBlock | [batch, seq, d_model] | Та же |
| LM Head | [batch, seq, d_model] | [batch, seq, vocab_size] |
| Loss | logits + targets | скаляр |

## Как выглядит хороший loss

```
10.8: Случайно. Модель ничего не знает
9.0:  Начинает учить частоты слов
7.0:  Учит базовую грамматику
5.0:  Проклёвываются связные фразы
3.0:  Вменяемые предложения. Ещё ошибается
2.0:  Хорошая модель. Правдоподобный текст
1.5:  Очень хорошо. Почти продакшен
<1.0: Overfitting или зубрёжка (на мелких датасетах)
```

## Размеры датасетов

| Датасет | Документы | Токены | Размер |
|---|---|---|---|
| WikiText-103 | 28 475 | 103M | 516 МБ |
| BookCorpus | ~11 000 | 985M | 5 ГБ |
| C4 | 364M | 156B | 305 ГБ |
| The Pile | : | 825B | 825 ГБ |

## Частые ошибки

| Ошибка | Что значит |
|---|---|
| `CUDA out of memory` | Batch слишком большой или модель слишком большая. Уменьши batch или поставь gradient accumulation |
| `nan in loss` | Learning rate слишком высокий или градиенты взорвались. Снизь LR или поставь обрезку градиента |
| `loss = 10.82` | Модель случайная. На шаге 0 нормально. Если так и осталось — смотри оптимизатор и функцию loss |
| `size mismatch` | Ошибка формы. Смотри измерения batch/seq/head. Частый баг в reshape/permute |
| `weights_only load failed` | PyTorch 2.6+ для чекпоинтов с своими классами просит `weights_only=False` |

## Главные файлы в репозитории

```
📦 how-to-train-your-gpt/
├── main.py                         ← Обучение в одном файле. Запускай это.
├── requirements.txt                ← Зависимости
├── chapters/                       ← Учебник на 12 глав
├── notebooks/                      ← 8 тетрадей по главам + viz attention + colab
├── fine-tuning/                    ← 7 файлов про fine-tuning + тетрадь LoRA
├── explanations and examples WIP/  ← 18 разборов тем
│   ├── attention.md                ← Самый читаемый. 363 строки, разбор на числах
│   ├── the_complete_story.md       ← 1166 строк. Всё связано
│   ├── a_tokens_journey.md         ← 301 строка. Одно предложение насквозь
│   └── ... (ещё 15 тем)
└── README.md
```
