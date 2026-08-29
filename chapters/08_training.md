# Глава 8 — Обучение

## Что такое training — если по-честному?

`training` — обучение: модель снова и снова угадывает следующее слово и чуть-чуть правит веса. Это как учить ребёнка читать:

1. Показываешь фразу: «The cat sat on the ___»
2. Просишь угадать пропущенное слово
3. Угадал — молодец, ничего крутить не надо
4. Ошибся — поправляешь, он чуть сдвигает понимание
5. Повторяешь миллионы раз на миллионах фраз

Математически это **gradient descent** — спуск по градиенту: модель делает предсказание, меряет, насколько промахнулась (`loss` — лосс, мера ошибки), и чуть крутит свои 124 миллиона параметров, чтобы в следующий раз промахнуться меньше.

## Цикл обучения — картинка

```mermaid
flowchart TD
    A["📥 Берём batch текста<br/>'The cat sat on the mat'"] --> B["🔢 Токенизируем<br/>[464, 3797, 3332, 319, 262, 2603]"]
    B --> C["➡️ Прямой проход<br/>Модель предсказывает: P(mat|The cat sat on the)"]
    C --> D["📉 Считаем лосс<br/>Насколько промахнулись?"]
    D --> E["⬅️ Обратный проход (backprop)<br/>Считаем: как крутить<br/>каждый вес, чтобы лосс упал?"]
    E --> F["📈 Обновляем веса (AdamW)<br/>Чуть сдвигаем каждый вес<br/>в сторону меньшего лосса"]
    style A fill:#1565c0,stroke:#0d47a1,color:#ffffff
    style D fill:#c62828,stroke:#b71c1c,color:#ffffff
    style F fill:#2e7d32,stroke:#1b5e20,color:#ffffff
```

`batch` — пачка примеров за один проход. `backprop` (backpropagation) — обратный проход: от лосса назад по слоям считаем, кто виноват в ошибке. `AdamW` — оптимизатор Adam с отдельным weight decay; им и крутим веса.

## Cross-entropy — математика лосса

### Что лосс вообще меряет

Модель предсказала следующее слово:

```
Настоящее следующее слово: "mat" (ID токена 2603)

Вероятности, которые выдала модель:
  "mat":   0.45  ← модель думает, что «mat» с шансом 45%
  "rug":   0.30  ← 30% на «rug»
  "floor": 0.15  ← 15%
  "table": 0.07  ← 7%
  "dog":   0.03  ← 3% на что-то случайное
```

`cross-entropy` — лосс, который штрафует за то, что модель не уверена в правильном токене. Для этого предсказания:

```
loss = -log(P("mat")) = -log(0.45) = 0.799
```

Если модель увереннее:

```
P("mat") = 0.95  →  loss = -log(0.95) = 0.051  ← гораздо лучше!
```

Если ошиблась и при этом уверена:

```
P("mat") = 0.01  →  loss = -log(0.01) = 4.605  ← плохо!
```

### Полная формула cross-entropy

Одно предсказание, правильный класс `y`, предсказанные вероятности `p`:

```
Loss = -log(p_y)
```

Пачка из `N` предсказаний:

```
Loss = -(1/N) Σ log(p_y_true)
```

Ровно это считает `F.cross_entropy(logits, targets)`. По шагам:

1. Через `softmax` превращает `logits` — сырые оценки модели — в вероятности
2. Берёт минус логарифм вероятности правильного класса
3. Усредняет по всем токенам в batch

### Зачем −log? Почему не просто доля ошибок?

| Подход | Формула | Сигнал градиента |
|---|---|---|
| Доля ошибок | 1 если ошибся, 0 если угадал | Градиент ноль — крутить нечего |
| −log(p) | −log(0.45) = 0.80 | Гладкий градиент — удобно оптимизировать |
| −(1−p) | −(1−0.45) = −0.55 | Слабый сигнал, когда модель уверена и неправа |

У `−log(p)` особое свойство: `gradient` — направление, куда крутить вес, чтобы лосс упал — становится СИЛЬНЕЕ, чем сильнее промах. При `p=0.01` градиент в 100 раз больше, чем при `p=0.99`. Модель быстрее всего учится на самых жирных ошибках.

## Backprop — простыми словами

«Модель — большая математическая функция со 124 миллионами ручек. Надо понять, в какую сторону крутить каждую, чтобы лосс стал меньше.»

### Аналогия с цепным правилом

Представь: пёк торт, вышел слишком сладкий. Надо убавить сахар. Но ты не знаешь, как 1 грамм сахара меняет сладость. И не знаешь, как 1 единица сладости меняет «оценку торта».

```
∂(оценка)      ∂(оценка)      ∂(сладость)
──────────  =  ──────────  ×  ───────────
  ∂(сахар)      ∂(сладость)     ∂(сахар)

  «Насколько         «Насколько      «Насколько
   сахар              сладость        сахар
   влияет             влияет          влияет
   на оценку?»        на оценку?»     на сладость?»
```

Backprop гоняет это цепное правило **назад через всю модель** — от лосса, через каждый слой, до эмбеддингов — и считает, какой вклад в ошибку внёс каждый параметр.

### Без матана: на пальцах

```python
# Представь, что это внутри цикла обучения:
loss = F.cross_entropy(predictions, targets)  # «Насколько промахнулись?»
loss.backward()                                 # «Разберись, ПОЧЕМУ промахнулись»

# После backward() у каждого параметра появляется .grad:
print(model.token_embedding.weight.grad[9246, 42])
# → 0.000342  «Если поднять эмбеддинг cat[42] на 0.001,
#              лосс упадёт на 0.000342»
```

## Gradient descent и AdamW

### Простой спуск по градиенту

```
weight = weight - learning_rate × gradient
```

`learning rate` — размер шага. Читай так: «градиент говорит “налево” — делаешь маленький шаг налево».

### AdamW — три улучшения

1. **Momentum (β₁ = 0.9):** помнит НАПРАВЛЕНИЕ. Как шар с горки — набирает скорость. Шумные градиенты сглаживаются.

2. **Свой learning rate у каждого веса (β₂ = 0.95):** параметр, который редко двигается, получает шаг побольше. Параметр, который дёргается туда-сюда, — шаг поменьше.

3. **Отдельный weight decay:** веса напрямую чуть сжимаются к нулю (чтобы не раздувались). В обычном Adam это смешано с масштабом градиента, тут — отдельно. Отсюда «W» в AdamW.

```
Шаг AdamW:
  momentum       = β₁ × old_momentum + (1-β₁) × gradient
  velocity       = β₂ × old_velocity + (1-β₂) × gradient²
  corrected_m    = momentum / (1 - β₁^t)     (поправка на смещение)
  corrected_v    = velocity / (1 - β₂^t)     (поправка на смещение)
  weight         = weight (1 - lr × weight_decay)  (отдельно!)
  weight         = weight - lr × corrected_m / (√corrected_v + ε)
```

## Mixed precision

`mixed precision` — считаем в 16 битах, мастер-веса держим в 32. Быстрее и меньше памяти.

### Float32 vs bfloat16 vs float16

| Формат | Биты | Порядок | Мантисса | Диапазон | Точность |
|---|---|---|---|---|---|
| Float32 | 32 | 8 | 23 | ±3.4 × 10³⁸ | 7 знаков |
| Float16 | 16 | 5 | 10 | ±65 504 | 3 знака |
| **BFloat16** | 16 | 8 | 7 | ±3.4 × 10³⁸ | 2 знака |

`float16` — обычные 16 бит, узкий диапазон: легко вылететь за край. `bfloat16` — 16 бит с широким диапазоном, как у float32: не переполняется, памяти вдвое меньше, умножение матриц примерно в 2 раза быстрее. Точности меньше, чем у float16, но нейросети к округлению спокойны.

**Как у нас:** прямой проход в bfloat16 (быстро), мастер-веса в float32 (точные обновления).

```python
# autocast — сам выбирает, где можно 16 бит
with torch.amp.autocast(device.type, enabled=use_amp):
    _, loss = model(input_ids, targets=target_ids)

# GradScaler — масштабирует лосс для float16, чтобы градиент не умер в нуле.
# Для bfloat16 на современных GPU обычно не нужен, оставляем ради совместимости
scaler.scale(loss).backward()
scaler.step(optimizer)
```

## Gradient accumulation

`gradient accumulation` — копим градиенты с нескольких маленьких batch и только потом делаем один шаг оптимизатора.

**Беда:** хочешь эффективный batch 32, а в GPU влезает только 4.

**Выход:** 4 прямых прохода с batch=4, градиенты складываются, потом ОДИН шаг оптимизатора. По математике это то же самое, что batch=32.

```python
# Вместо:
for batch_32 in data:  # В память GPU не влезает!
    loss = model(batch_32)
    loss.backward()
    optimizer.step()

# Делаем так:
for i in range(4):
    loss = model(batch_4)           # batch_4 в память влезает
    (loss / 4).backward()           # Масштаб: каждый batch даёт 1/4
                                    # Градиент КОПИТСЯ в .grad
optimizer.step()                    # Одно обновление на все 4 мини-batch
optimizer.zero_grad()              # Сброс перед следующим циклом накопления
```

## Overfitting — модель «зазубрила»

`overfitting` — переобучение: модель запомнила датасет вместо языка.

**Как выглядит:** лосс на обучении всё падает, а сгенерированный текст хуже — повторы, бред, или копипаста из обучающих данных слово в слово.

**Почему:** модель зубрила примеры, а не общие закономерности языка.

**Как не допустить:**

| Приём | Чем помогает |
|---|---|
| **Dropout (0.1)** | На обучении случайно выключает 10% нейронов — заставляет держать запасные пути |
| **Weight decay (0.1)** | Держит веса маленькими — большие веса → зубрёжка |
| **Большой разный датасет** | Больше данных → всё не зазубришь |
| **Early stopping** | Останавливаемся, когда лосс на проверке перестал падать |
| **Gradient clipping** | Обрезка градиента: один бешеный пример не должен рулить обновлением |

## Полный код обучения

### Датасет

```python
import torch
from torch.utils.data import Dataset


class TextDataset(Dataset):
    """
    ЧТО: готовит текст: режет на куски для обучения.
    ЗАЧЕМ: модель учится предсказывать следующий токен. Каждый кусок
         даёт пары вход–цель для этой задачи.

         В каждом примере: input[t] и target[t+1] на всех позициях t.
         Это teacher forcing — на обучении подсовываем правильный
         ответ на каждой позиции, а не то, что модель только что сказала.
    """

    def __init__(self, texts: list[str], tokenizer, max_seq_len: int = 1024):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len

        # ===== Склеить все тексты, между ними EOS =====
        # ЗАЧЕМ: EOS не даёт модели выдумать связь
        #      между несвязанными документами.
        all_tokens = []
        for text in texts:
            tokens = tokenizer.encode(text)
            all_tokens.extend(tokens)
            all_tokens.append(tokenizer.eos_token_id)  # Метка границы документа

        self.tokens = torch.tensor(all_tokens, dtype=torch.long)
        print(f"Всего токенов в датасете: {len(self.tokens):,}")

    def __len__(self) -> int:
        """Число кусков. Каждый берёт max_seq_len+1 токенов."""
        return (len(self.tokens) - 1) // self.max_seq_len

    def __getitem__(self, idx: int) -> tuple:
        """
        Возвращает (input_ids, target_ids) для одного куска.
        Цель сдвинута на 1 позицию:

        tokens:    [The,  cat,  sat,  on,   the,  mat,  EOS,  The,  dog,  ...]
        idx=0:     [The,  cat,  sat,  on,   the]     ← input_ids
                   [cat,  sat,  on,   the,  mat]     ← target_ids (сдвиг)
        """
        start = idx * self.max_seq_len
        end = start + self.max_seq_len
        input_ids = self.tokens[start:end]
        target_ids = self.tokens[start + 1 : end + 1]
        return input_ids, target_ids
```

### Загрузка данных

`DataLoader` — конвейер: режет на batch, мешает, подгружает заранее.

```python
from datasets import load_dataset


def load_training_data(max_samples: int = None):
    """Скачать WikiText-103 — чистый текст Wikipedia."""
    print("Загружаю датасет: wikitext-103-raw-v1...")
    dataset = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
    texts = [item["text"] for item in dataset if item["text"].strip()]
    if max_samples:
        texts = texts[:max_samples]
    print(f"Загружено документов: {len(texts):,}")
    return texts
```

### Расписание learning rate

`warmup` — разгон learning rate с нуля, чтобы старт не разнёс веса. `cosine schedule` — косинусное затухание learning rate: плавно спускаемся с максимума к полу.

```python
import math


class CosineWarmupScheduler:
    """
    ЧТО: learning rate в три фазы.
    ЗАЧЕМ: warmup не даёт обучению развалиться в начале. Косинус
         плавно сводит к концу. Пол не даёт шагу стать нулём.

    Фаза 1 (warmup):     LR: 0 → max_lr  (линейный рост за warmup_steps)
    Фаза 2 (затухание):  LR: max_lr → min_lr (косинус)
    Фаза 3 (пол):        LR: min_lr (константа)
    """
    def __init__(self, optimizer, warmup_steps, max_steps, max_lr=3e-4, min_lr=1e-5):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps
        self.max_lr = max_lr
        self.min_lr = min_lr
        self.current_step = 0

    def get_lr(self) -> float:
        step = self.current_step
        if step < self.warmup_steps:
            return self.max_lr * step / self.warmup_steps
        if step < self.max_steps:
            progress = (step - self.warmup_steps) / (self.max_steps - self.warmup_steps)
            cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
            return self.min_lr + (self.max_lr - self.min_lr) * cosine_decay
        return self.min_lr

    def step(self):
        lr = self.get_lr()
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr
        self.current_step += 1

    def state_dict(self):
        return {"current_step": self.current_step}

    def load_state_dict(self, state_dict):
        self.current_step = state_dict["current_step"]
```

`step` — один шаг оптимизатора: посчитали градиент, обновили веса.

### Оптимизатор

```python
def create_optimizer(model, config):
    """
    ЧТО: AdamW с двумя группами параметров (с weight decay и без).
    ЗАЧЕМ: слои нормализации и bias НЕ должны получать weight decay —
         он тянет их к нулю и ломает нормализацию.

    Группа 1 (weight_decay > 0): линейные веса, эмбеддинги
    Группа 2 (weight_decay = 0): bias, RMSNorm, LayerNorm
    """
    decay_params = []
    no_decay_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.dim() <= 1 or "norm" in name.lower() or "bias" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": config.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=config.learning_rate,
        betas=config.betas,
        eps=config.eps,
    )
```

### Цикл обучения

`checkpoint` — чекпоинт, снимок весов. Кладём на диск, чтобы не потерять прогресс.

```python
import torch
import time
import os


def train(model, train_dataset, config, device, save_dir="checkpoints"):
    """
    ЧТО: главный цикл обучения.
    ЗАЧЕМ: крутим: прямой проход → обратный → обновление,
         периодически пишем лог и сохраняем чекпоинт.
    """
    os.makedirs(save_dir, exist_ok=True)
    model = model.to(device)
    model.train()

    dataloader = torch.utils.data.DataLoader(
        train_dataset, batch_size=config.batch_size,
        shuffle=True, drop_last=True, num_workers=4, pin_memory=True,
    )

    optimizer = create_optimizer(model, config)
    scheduler = CosineWarmupScheduler(
        optimizer, warmup_steps=config.warmup_steps,
        max_steps=config.max_steps, max_lr=config.learning_rate,
    )

    use_amp = device.type != "cpu"
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp) if use_amp else None

    step = 0
    total_loss = 0.0
    loss_history = []
    best_loss = float("inf")
    start_time = time.time()

    print(f"\n{'='*60}")
    print(f"Учимся! Параметров: {model.get_num_params():,} | Устройство: {device}")
    print(f"Эффективный batch: {config.batch_size * config.grad_accum_steps}")
    print(f"{'='*60}\n")

    while step < config.max_steps:
        for batch_idx, (input_ids, target_ids) in enumerate(dataloader):
            if step >= config.max_steps:
                break

            input_ids = input_ids.to(device, non_blocking=True)
            target_ids = target_ids.to(device, non_blocking=True)

            # ===== ПРЯМОЙ ПРОХОД: предсказать следующие токены, померить ошибку =====
            with torch.amp.autocast(device.type, enabled=use_amp):
                _, loss = model(input_ids, targets=target_ids)
            loss = loss / config.grad_accum_steps

            # ===== ОБРАТНЫЙ ПРОХОД: понять, как стать лучше =====
            if scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            total_loss += loss.item() * config.grad_accum_steps

            # ===== ОБНОВЛЕНИЕ: каждые grad_accum_steps шагаем оптимизатором =====
            if (batch_idx + 1) % config.grad_accum_steps == 0:
                if scaler:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

                if scaler:
                    scaler.step(optimizer); scaler.update()
                else:
                    optimizer.step()

                optimizer.zero_grad()
                scheduler.step()
                step += 1

                # Лог каждые 100 шагов
                if step % 100 == 0 or step == 1:
                    avg_loss = total_loss / (100 if step > 0 else 1)
                    elapsed = time.time() - start_time
                    tps = (step * config.batch_size * config.grad_accum_steps
                           * config.max_seq_len) / elapsed
                    print(f"Шаг {step:>6,}/{config.max_steps:,} | "
                          f"Лосс: {avg_loss:.4f} | LR: {scheduler.get_lr():.2e} | "
                          f"Токенов/с: {tps:,.0f}")
                    loss_history.append((step, avg_loss))
                    total_loss = 0.0

                # Чекпоинт каждые 5000 шагов
                if step % 5000 == 0:
                    checkpoint = {
                        "step": step, "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "loss": avg_loss, "config": config,
                    }
                    torch.save(checkpoint, f"{save_dir}/checkpoint_step_{step}.pt")
                    print(f"   Сохранил чекпоинт на шаге {step}")
                    if avg_loss < best_loss:
                        best_loss = avg_loss
                        torch.save(checkpoint, f"{save_dir}/best_model.pt")

    total_time = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"Готово! {total_time/60:.1f} мин | Лучший лосс: {best_loss:.4f}")
    print(f"{'='*60}\n")
    return loss_history


def plot_loss(loss_history, save_path="loss_curve.png"):
    """
    ЧТО: нарисовать, как шло обучение.
    ЗАЧЕМ: кривая лосса диагностирует беду:
         ↘ Ровно падает: обучение живое
         → Плоская линия: застряли (подними LR, проверь данные)
         ↗ Растёт: overfitting (больше dropout, weight decay)
         ⚡ Скачки: нестабильно (ниже LR, длиннее warmup)
    """
    import matplotlib.pyplot as plt
    steps, losses = zip(*loss_history)
    plt.figure(figsize=(10, 5))
    plt.plot(steps, losses)
    plt.xlabel("Шаг обучения"); plt.ylabel("Лосс")
    plt.title("Лосс обучения GPT")
    plt.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(save_path, dpi=150); plt.close()
    print(f"Кривая лосса сохранена в {save_path}")
```

---

**Назад:** [Глава 7 — Вся модель GPT](07_gpt_model.md)
**Дальше:** [Глава 9 — Inference](09_inference.md)
