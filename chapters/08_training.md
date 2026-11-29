# Глава 8 — Обучение

## Как модель учится

Представь игру «продолжи фразу». Ты показываешь модели «The cat sat on the», а в исходном тексте дальше идёт « mat». Модель присваивает вероятность каждому токену словаря. Чем меньше вероятность правильного продолжения, тем больше значение **функции потерь (loss)**.

При обучении модель повторяет четыре действия:

1. Предсказывает следующий токен для каждой позиции в примере.
2. Сравнивает предсказания с токенами, которые действительно встретились в тексте.
3. Вычисляет градиенты: как изменение каждого параметра повлияло бы на потери.
4. Обновляет веса с помощью оптимизатора.

Даже если правильный токен оказался первым по вероятности, обучение продолжается: модель может присвоить ему 20% или 95%, и это разные результаты.

## Цикл обучения

```mermaid
flowchart TD
    A["📥 Берём батч текста<br/>'The cat sat on the mat'"] --> B["🔢 Токенизируем<br/>[464, 3797, 3332, 319, 262, 2603]"]
    B --> C["➡️ Прямой проход<br/>Модель предсказывает: P(mat|The cat sat on the)"]
    C --> D["📉 Вычисляем потери<br/>Насколько промахнулись?"]
    D --> E["⬅️ Обратный проход (backprop)<br/>Считаем: как крутить<br/>каждый вес, чтобы потери снизились?"]
    E --> F["📈 Обновляем веса (AdamW)<br/>Чуть сдвигаем каждый вес<br/>в сторону меньших потерь"]
    style A fill:#1565c0,stroke:#0d47a1,color:#ffffff
    style D fill:#c62828,stroke:#b71c1c,color:#ffffff
    style F fill:#2e7d32,stroke:#1b5e20,color:#ffffff
```

**Батч (batch)** — группа примеров, которые модель обрабатывает вместе. Во время **обратного распространения ошибки (backpropagation)** градиенты вычисляются от выхода к входу. Оптимизатор **AdamW** использует их для обновления весов.

## Кросс-энтропия (cross-entropy)

### Что измеряет функция потерь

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

Кросс-энтропия растёт, когда уменьшается вероятность правильного токена. Для этого предсказания:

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

### Формула кросс-энтропии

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
3. Усредняет по всем токенам в батче

### Зачем −log? Почему не просто доля ошибок?

| Подход | Формула | Сигнал градиента |
|---|---|---|
| Доля ошибок | 1 если ошибся, 0 если угадал | Градиент ноль — крутить нечего |
| −log(p) | −log(0.45) = 0.80 | Гладкий градиент — удобно оптимизировать |
| 1−p | 1−0.45 = 0.55 | Слабый сигнал, когда модель уверена и неправа |

Чем меньше вероятность правильного ответа `p`, тем сильнее меняются потери при небольшом изменении **самой вероятности**: производная `−log(p)` по `p` равна `−1/p`. По логиту правильного токена производная уже другая: `p − 1`. Производные по весам сети зависят также от всех промежуточных вычислений.

## Обратное распространение ошибки

Представь, что у модели миллионы ручек настройки. Как узнать, в какую сторону и насколько повернуть каждую, чтобы потери уменьшились?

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

Обратное распространение ошибки применяет правило цепочки по всем слоям: от функции потерь до таблицы эмбеддингов. Результат для каждого параметра — производная потерь по этому параметру.

### Как прочитать градиент

```python
# Представь, что это внутри цикла обучения:
loss = F.cross_entropy(predictions, targets)  # «Насколько промахнулись?»
loss.backward()                                 # «Разберись, ПОЧЕМУ промахнулись»

# После backward() у каждого параметра появляется .grad:
print(model.token_embedding.weight.grad[9246, 42])
# → 0.000342  «Если увеличить эту координату на 0.001,
#              потери возрастут примерно на 0.000000342»
```

## Градиентный спуск и AdamW

### Градиентный спуск

```
weight = weight - learning_rate × gradient
```

**Скорость обучения (learning rate, LR)** задаёт масштаб шага. Градиент направлен в сторону роста функции потерь, поэтому в формуле его вычитают.

### AdamW — три улучшения

1. **Сглаживание градиента (momentum, β₁ = 0.9):** помнит НАПРАВЛЕНИЕ. Как шар с горки — набирает скорость. Шумные градиенты сглаживаются.

2. **Адаптивный масштаб обновления (β₂ = 0.95).** AdamW ведёт скользящее среднее квадратов градиентов каждого параметра. Оно входит в знаменатель шага.

3. **Отдельное затухание весов (weight decay).** AdamW на каждом шаге немного уменьшает веса, к которым применяется регуляризация. Это изменение вычисляется отдельно от адаптивного шага по градиенту.

```
Шаг AdamW:
  momentum       = β₁ × old_momentum + (1-β₁) × gradient
  velocity       = β₂ × old_velocity + (1-β₂) × gradient²
  corrected_m    = momentum / (1 - β₁^t)     (поправка на смещение)
  corrected_v    = velocity / (1 - β₂^t)     (поправка на смещение)
  weight         = weight (1 - lr × weight_decay)  (отдельно!)
  weight         = weight - lr × corrected_m / (√corrected_v + ε)
```

## Обучение со смешанной точностью (mixed precision)

Часть операций, например умножение матриц, можно выполнять в 16-битном формате. При этом веса и численно чувствительные операции можно оставить в float32. Это сокращает расход памяти и на подходящем оборудовании ускоряет обучение.

### Чем различаются float32, bfloat16 и float16

| Формат | Биты | Порядок | Мантисса | Диапазон | Точность |
|---|---|---|---|---|---|
| Float32 | 32 | 8 | 23 | ±3.4 × 10³⁸ | 7 знаков |
| Float16 | 16 | 5 | 10 | ±65 504 | 3 знака |
| **BFloat16** | 16 | 8 | 7 | ±3.4 × 10³⁸ | 2 знака |

У float16 больше битов для дробной части, чем у bfloat16, зато меньше диапазон значений. Очень маленькие градиенты в float16 могут округлиться до нуля. Масштабирование функции потерь с помощью `GradScaler` помогает этого избежать.

В учебном цикле ниже `autocast` выбирает точность для каждой операции. На CUDA без явного `dtype` он использует float16 для подходящих операций. Для bfloat16 на совместимом GPU формат можно указать явно.

```python
with torch.amp.autocast("cuda", dtype=torch.bfloat16):
    _, loss = model(input_ids, targets=target_ids)
loss.backward()  # Для bfloat16 масштабирование обычно не требуется
```

## Накопление градиентов (gradient accumulation)

Допустим, нужен эффективный батч из 32 последовательностей, а в память GPU помещаются только 4. Разделим 32 примера на **8 разных микробатчей по 4**. Для каждого выполним прямой и обратный проходы, затем один раз обновим веса.

```python
# data_iter выдаёт микробатчи одинакового размера, в каждом по 4 примера.
optimizer.zero_grad()
for _ in range(8):
    input_ids, targets = next(data_iter)
    _, loss = model(input_ids, targets=targets)
    (loss / 8).backward()  # Каждому микробатчу соответствует 1/8 среднего
optimizer.step()          # Одно обновление по 32 примерам
```

Так получается средний градиент по 32 примерам. Значение `grad_accum_steps` задаёт число микробатчей между обновлениями.

## Переобучение (overfitting)

Модель всё точнее подстраивается под обучающие примеры, но хуже предсказывает токены в новых текстах.

**Как выглядит:** потери на обучающей выборке продолжают снижаться, а на отдельной проверочной выборке начинают расти. В сгенерированном тексте иногда появляются дословные фрагменты обучающих примеров.

**Почему:** модель зубрила примеры, а не общие закономерности языка.

**Что помогает снизить риск переобучения**

| Приём | Чем помогает |
|---|---|
| **Dropout (0.1)** | На обучении случайно обнуляет 10 % активаций, поэтому модель меньше полагается на отдельные признаки |
| **Weight decay (0.1)** | Слегка уменьшает веса на каждом шаге и действует как регуляризация |
| **Больше разнообразных данных** | Модель чаще встречает новые примеры тех же закономерностей |
| **Ранняя остановка (early stopping)** | Останавливаемся, когда значение функции потерь на проверочных данных перестаёт снижаться |

Для устойчивости обучения также используют ограничение нормы градиента (gradient clipping). Оно помогает при резких скачках градиента. Чтобы заметить переобучение, сравнивай потери на обучающей и проверочной выборках.

## Полный код обучения

### Набор данных

```python
import torch
from torch.utils.data import Dataset


class TextDataset(Dataset):
    """
    ЧТО: готовит текст: режет на куски для обучения.
    ЗАЧЕМ: модель учится предсказывать следующий токен. Каждый кусок
         даёт пары вход–цель для этой задачи.

         В каждой паре target[t] равен следующему токену исходного текста.
         Это teacher forcing: на входе лежит реальный префикс из корпуса,
         и по нему модель предсказывает следующий токен.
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

`Dataset` задаёт отдельный обучающий пример. `DataLoader` собирает примеры в батчи и при необходимости перемешивает их.

```python
from datasets import load_dataset


def load_training_data(max_samples: int = None):
    """Скачать WikiText-103 — чистый текст из англоязычной Википедии."""
    print("Загружаю датасет: wikitext-103-raw-v1...")
    dataset = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
    texts = [item["text"] for item in dataset if item["text"].strip()]
    if max_samples:
        texts = texts[:max_samples]
    print(f"Загружено непустых фрагментов: {len(texts):,}")
    return texts
```

### Расписание скорости обучения

Во время разогрева (**warmup**) скорость обучения постепенно увеличивается до максимума. Затем по косинусному расписанию (**cosine schedule**) она плавно снижается до заданного минимума.

```python
import math


class CosineWarmupScheduler:
    """
    ЧТО: скорость обучения меняется в три фазы.
    ЗАЧЕМ: warmup не даёт обучению развалиться в начале. Косинус
         плавно сводит к концу. Нижняя граница сохраняет ненулевой размер шага.

    Фаза 1 (warmup):     LR: 0 → max_lr  (линейный рост за warmup_steps)
    Фаза 2 (затухание):  LR: max_lr → min_lr (косинус)
    Фаза 3 (минимум):        LR: min_lr (константа)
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
    ЧТО: AdamW с двумя группами параметров.
    ЗАЧЕМ: в нашей модели затухание весов применяем к матрицам.
         Коэффициенты нормализации и смещения оставляем без этого штрафа.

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
        shuffle=True, drop_last=True, num_workers=0, pin_memory=(device.type == "cuda"),
    )

    optimizer = create_optimizer(model, config)
    scheduler = CosineWarmupScheduler(
        optimizer, warmup_steps=config.warmup_steps,
        max_steps=config.max_steps, max_lr=config.learning_rate,
    )

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp) if use_amp else None

    if len(dataloader) == 0:
        raise ValueError("Для одного батча нужно больше примеров или меньший batch_size")
    optimizer.zero_grad()
    microsteps = 0
    logged_microsteps = 0
    step = 0
    total_loss = 0.0
    loss_history = []
    best_loss = float("inf")
    start_time = time.time()

    print(f"\n{'='*60}")
    print(f"Учимся! Параметров: {model.get_num_params():,} | Устройство: {device}")
    print(f"Эффективный размер батча: {config.batch_size * config.grad_accum_steps}")
    print(f"{'='*60}\n")

    while step < config.max_steps:
        for input_ids, target_ids in dataloader:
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
            microsteps += 1
            logged_microsteps += 1
            if microsteps % config.grad_accum_steps == 0:
                if scaler:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

                scheduler.step()
                if scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()

                optimizer.zero_grad()
                step += 1

                # Лог каждые 100 шагов
                if step % 100 == 0 or step in (1, config.max_steps):
                    avg_loss = total_loss / logged_microsteps
                    elapsed = time.time() - start_time
                    tps = (step * config.batch_size * config.grad_accum_steps
                           * config.max_seq_len) / elapsed
                    print(f"Шаг {step:>6,}/{config.max_steps:,} | "
                          f"Потери: {avg_loss:.4f} | LR: {optimizer.param_groups[0]['lr']:.2e} | "
                          f"Токенов/с: {tps:,.0f}")
                    loss_history.append((step, avg_loss))
                    total_loss = 0.0
                    logged_microsteps = 0

                # Чекпоинт каждые 5000 шагов и в конце обучения
                if step % 5000 == 0 or step == config.max_steps:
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
    print(f"Готово! {total_time/60:.1f} мин | Лучшие потери в контрольных точках: {best_loss:.4f}")
    print(f"{'='*60}\n")
    return loss_history


def plot_loss(loss_history, save_path="loss_curve.png"):
    """
    ЧТО: нарисовать, как шло обучение.
    ЗАЧЕМ: график функции потерь помогает следить за обучением:
         ↘ Ровно падает: обучение живое
         → Плоская линия: застряли (подними LR, проверь данные)
         ↗ Растёт: проверь скорость обучения и данные. Для диагностики
           переобучения сравни с потерями на проверочной выборке.
         ⚡ Скачки: нестабильно (ниже LR, длиннее warmup)
    """
    import matplotlib.pyplot as plt
    steps, losses = zip(*loss_history)
    plt.figure(figsize=(10, 5))
    plt.plot(steps, losses)
    plt.xlabel("Шаг обучения")
    plt.ylabel("Кросс-энтропия")
    plt.title("Функция потерь при обучении GPT")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"График функции потерь сохранён в {save_path}")
```

---

**Назад:** [Глава 7 — Собираем GPT](07_gpt_model.md)
**Дальше:** [Глава 9 — Инференс и генерация](09_inference.md)
