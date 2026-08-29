# 🧠 How to Train Your GPT

> *Гайд: собираем современную языковую модель с нуля. Объясняю как пятилетке. Собираем как инженеры.*
>
> *Я делал это, чтобы разобрать то, что сам до конца не понимал. В первую очередь — attention. ИИ я часто использую, чтобы въехать в идеи и потом их проверить.*

<p align="center">
  <img src="https://img.shields.io/badge/chapters-12-blue" alt="12 глав">
  <img src="https://img.shields.io/badge/lines-7%2C500%2B-green" alt="7,500+ строк">
  <img src="https://img.shields.io/badge/topics_explained-28-teal" alt="28 разборов тем">
  <img src="https://img.shields.io/badge/code%20commented-100%25-brightgreen" alt="весь код с комментариями">
  <img src="https://img.shields.io/badge/prerequisite-python%20basics-orange" alt="нужен только базовый Python">
  <img src="https://img.shields.io/badge/architecture-LLaMA%203%20style-purple" alt="архитектура в стиле LLaMA 3">
  <img src="https://img.shields.io/badge/purpose-learning%20only-lightgrey" alt="только для учёбы">
  <a href="https://colab.research.google.com/github/timurstorm524-design/how-to-train-your-gpt/blob/master/notebooks/colab_train.ipynb">
    <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab" height="25">
  </a>
</p>

---

## 📖 Что это

Это **учебник на 12 глав, больше 7500 строк**: как собрать, обучить и запустить современную языковую модель с абсолютного нуля. То же семейство архитектуры, что стоит за ChatGPT, Claude, LLaMA и Mistral.

Рядом с главами — **28 отдельных разборов**. Каждый приём по полочкам: RoPE, attention, RMSNorm, SwiGLU, KV cache, AdamW, mixed precision и остальное. Плюс два рассказа, где одно предложение проходит через всю модель шаг за шагом. Стиль везде один: простой язык, без воды, и кусок кода, который можно запустить.

Ты не просто читаешь про Transformer. Ты **пишешь каждую строку сам**: tokenizer, embeddings, attention, цикл обучения, генерацию. У каждой строки в комментарии **что она делает** и **зачем она здесь**.

---

## 🤔 Зачем это существует

Большинство туториалов по ML проваливаются в одну из двух ям:

| ❌ Слишком мелко | ❌ Слишком академично | ✅ Этот гайд |
|---|---|---|
| `model = GPT().fit(data)` | Статья на 40 страниц, сплошные формулы | Аналогия для пятилетки → рабочий код |
| Учишься вызывать API | Нужен диплом по ML | Опыта в ML не нужно |
| Внутри ничего не понятно | Нет примеров на числах | Каждая строка: ЧТО и ЗАЧЕМ |

**Цель:** после курса ты не просто знаешь, что attention «работает». Ты понимаешь, зачем делят на `1/√d_k`. Как RoPE кодирует относительную позицию через поворот. Почему pre-norm лучше post-norm, когда слоёв много. И куда течёт каждый градиент на обратном проходе.

---

## 👥 Для кого

| 🧑‍💻 Ты... | 📚 Тебе нужно... |
|---|---|
| Пишешь на Python и хочешь понять, как на самом деле устроен ChatGPT | Базовый Python (функции, классы, списки). ML не обязателен |
| Студент и хочешь разобрать Transformer до винтиков | Готовность прочитать ~3500 строк кода с комментариями |
| Инженер и сравниваешь архитектуры LLM | Понять компромиссы: RoPE vs выученные позиции, RMSNorm vs LayerNorm |
| Застрял на слове «attention» в других туториалах | Аналогия с вечеринкой + пример на настоящих числах |

**🔧 Что нужно заранее:** базовый Python (переменные, функции, классы, `pip install`). Всё. Ни матана, ни линейной алгебры, ни PyTorch. Это подтянем по ходу.

---

## 🗺️ Главы

| Глава | О чём |
|---|---|
| **[0: Обзор](chapters/00_overview.md)** | Что такое GPT. Картина целиком |
| **[1: Сетап](chapters/01_setup.md)** | Поставить инструменты, GPU vs CPU, venv, азы PyTorch |
| **[2: Tokenization](chapters/02_tokenization.md)** | BPE на пальцах: как `unbelievably` режется на токены |
| **[3: Embeddings](chapters/03_embeddings.md)** | Как числа становятся смыслом. king − man + woman = queen |
| **[4: Позиции](chapters/04_positional_encoding.md)** | RoPE: почему LLaMA крутит векторы, а не прибавляет числа |
| **[5: Attention](chapters/05_attention.md)** | ⭐ ЯДРО. Q, K, V, scaling, causal mask, разбор в 8 шагов |
| **[6: Блок Transformer](chapters/06_transformer_block.md)** | RMSNorm, SwiGLU, residual, pre-norm vs post-norm |
| **[7: Вся модель GPT](chapters/07_gpt_model.md)** | Модель на 151M параметров (со SwiGLU), weight tying, что такое logits |
| **[8: Обучение](chapters/08_training.md)** | Cross-entropy, backprop, AdamW, cosine warmup, mixed precision |
| **[9: Inference](chapters/09_inference.md)** | KV cache, temperature, top-k/p, beam search, штраф за повторы |
| **[10: Целый скрипт](chapters/10_full_script.md)** | Рабочий `main.py`: всё в одном файле |
| **[11: Словарь](chapters/11_glossary.md)** | Откуда какая деталь архитектуры, разбор параметров |

> ⭐ **Начни с [главы 0](chapters/00_overview.md) и иди по порядку.** Каждая опирается на предыдущую.

---

## 🏗️ Что ты соберёшь

| 🧩 Кусок | 📝 Строк | 💡 Что станет понятно |
|---|---|---|
| **BPE tokenizer** | ~60 | Как GPT-4 режет `unbelievably` → `un` + `believ` + `ably` |
| **Embeddings** | ~30 | Почему `cat` и `dog` оказываются рядом в пространстве на 768 чисел |
| **RoPE** | ~70 | Почему LLaMA крутит векторы, а не прибавляет номер позиции |
| **Multi-head attention** | ~120 | Ровно 8 шагов счёта, который стоит в каждом современном LLM |
| **Блок Transformer** | ~50 | Почему residual — это «трасса для градиента» |
| **Вся модель GPT** | ~200 | 151M параметров, SwiGLU, weight tying, pre-norm |
| **Цикл обучения** | ~250 | AdamW, cosine warmup, mixed precision, накопление градиента |
| **Генерация** | ~80 | KV cache, temperature, top-k/p, beam search |

> 💎 **~860 строк ядра модели, ~2600 строк объяснений и схем**

---

## 🏛️ Архитектура

Здесь собрана **самая свежая публично описанная** decoder-only Transformer — трансформер, который генерирует текст только слева направо:

| 🧬 Приём | 📦 Откуда | ⚡ Зачем |
|---|---|---|
| **RoPE** — поворотные позиционные эмбеддинги | LLaMA, Mistral, Qwen | Относительная позиция без выученных параметров |
| **RMSNorm** | LLaMA, Mistral, Gemma | На ~15% быстрее LayerNorm, качество то же |
| **SwiGLU** | PaLM, LLaMA, Gemini | Учится, какую информацию пропустить, какую зажать |
| **Pre-norm** | GPT-3 и все современные | Обучение не разваливается на 100+ слоях |
| **AdamW** | GPT-3+ | Обобщается лучше обычного Adam |
| **BPE** | GPT-2/3/4 | Ест любой текст. Даже незнакомые слова и эмодзи |
| **Weight tying** | GPT-2/3 | Минус ~30% параметров, сигнал обучения сильнее |
| **Mixed precision** | Все боевые LLM | В 2 раза быстрее, вдвое меньше памяти, качество то же |

> ℹ️ Архитектуры GPT-4 и Claude закрытые. Этот курс учит лучшей **публично подтверждённой** схеме: как у LLaMA 3, Mistral и Qwen 2.5.

---

## 🚀 Быстрый старт

```bash
# 1. Клонируй
git clone https://github.com/timurstorm524-design/how-to-train-your-gpt.git
cd how-to-train-your-gpt

# 2. Окружение
python -m venv gpt_env
source gpt_env/bin/activate          # Mac/Linux
# gpt_env\Scripts\activate           # Windows

# 3. Зависимости (CPU. Для GPU — см. главу 1)
pip install torch tiktoken datasets numpy matplotlib --index-url https://download.pytorch.org/whl/cpu

# Или через файл
pip install -r requirements.txt

# 4. Проверь GPU (не обязательно, но приятно)
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"

# 5. Читай
open chapters/00_overview.md
```

Запусти обучение:

```bash
python main.py
```

По умолчанию стоит крошечный конфиг (`d_model=256`, 4 слоя). На CPU это минуты. Конфиг масштаба GPT-2 (151M параметров, 768 размерностей, 12 слоёв) лежит в `main.py` закомментированным — раскомментируй, если есть GPU.

> 💻 Дефолт — крошечная модель (`d_model=256`, 4 слоя, 17M параметров), на CPU укладывается в минуты. Полный масштаб GPT-2 (151M, 768, 12 слоёв) — правь конфиг в `main.py`. Без GPU туда лучше не лезть.

---

## 📓 Jupyter-ноутбуки

К главам есть живые ноутбуки. Там почти нет текста — чистый код сверху вниз. Учебник объясняет зачем. Ноутбук показывает, как это происходит.

Весь проект гоняем на маленьком датасете, чтобы обучение было видно за минуты, а не за недели. Каждый ноутбук самодостаточный. Открыл, Run All — смотришь, как модель учится.

```bash
# Поставь всё нужное
pip install jupyter tiktoken torch numpy datasets matplotlib --index-url https://download.pytorch.org/whl/cpu

# Начни с главы 2 (tokenization)
jupyter notebook notebooks/02_tokenization.ipynb
```

Ноутбуки лежат в `notebooks/`, по одному на главу. Открой любой и жми **Cell → Run All**.

---

## 📚 Разборы тем

У каждой идеи в курсе есть отдельный файл в `explanations and examples WIP/`. Максимально простой язык. Сначала аналогия, формулы потом. В каждом файле: что это, где стоит, зачем, когда включать, и как — с кодом, который запускается.

Последние два файла — рассказы. «Путь токена» ведёт одно предложение через всю модель. «Полная история» собирает все куски в 22 частях. Читай их после глав, когда захочешь увидеть, как всё сходится.

| Тема | Файл | О чём |
|---|---|---|
| RoPE | [rope.md](explanations%20and%20examples%20WIP/rope.md) | Как порядок слов кодируется поворотом |
| Attention | [attention.md](explanations%20and%20examples%20WIP/attention.md) | По шагам, на примере из 3 токенов |
| BPE | [bpe_tokenization.md](explanations%20and%20examples%20WIP/bpe_tokenization.md) | Как текст становится токенами |
| Embeddings | [embeddings.md](explanations%20and%20examples%20WIP/embeddings.md) | Как числа становятся смыслом |
| RMSNorm | [rmsnorm.md](explanations%20and%20examples%20WIP/rmsnorm.md) | Нормализация проще и быстрее |
| SwiGLU | [swiglu.md](explanations%20and%20examples%20WIP/swiglu.md) | Активация с вентилем, которая обошла ReLU |
| Causal mask | [causal_masking.md](explanations%20and%20examples%20WIP/causal_masking.md) | Нельзя подглядывать в будущее |
| Residual | [residual_connections.md](explanations%20and%20examples%20WIP/residual_connections.md) | Трасса для градиента |
| KV cache | [kv_cache.md](explanations%20and%20examples%20WIP/kv_cache.md) | Чтобы генерация не тормозила |
| Sampling | [sampling.md](explanations%20and%20examples%20WIP/sampling.md) | Temperature, top-k, top-p |
| Mixed precision | [mixed_precision.md](explanations%20and%20examples%20WIP/mixed_precision.md) | Быстрее без потери качества |
| AdamW | [adamw.md](explanations%20and%20examples%20WIP/adamw.md) | Оптимизатор, которым учат LLM |
| Weight tying | [weight_tying.md](explanations%20and%20examples%20WIP/weight_tying.md) | Две роли, одна матрица |
| Gradient clipping | [gradient_clipping.md](explanations%20and%20examples%20WIP/gradient_clipping.md) | Чтобы обучение не взрывалось |
| Cosine warmup | [cosine_warmup.md](explanations%20and%20examples%20WIP/cosine_warmup.md) | Как крутят learning rate |
| Pre-norm | [pre_norm.md](explanations%20and%20examples%20WIP/pre_norm.md) | Где ставить нормализацию |
| Grouped Query Attention | [grouped_query_attention.md](explanations%20and%20examples%20WIP/grouped_query_attention.md) | MHA vs GQA vs MQA |
| Flash Attention | [flash_attention.md](explanations%20and%20examples%20WIP/flash_attention.md) | Почему обучение ускоряется в ~4 раза |
| Кривые лосса | [how_to_read_loss.md](explanations%20and%20examples%20WIP/how_to_read_loss.md) | Как по лоссу понять, что сломалось |
| Mixture of Experts | [mixture_of_experts.md](explanations%20and%20examples%20WIP/mixture_of_experts.md) | Как MoE растит модель через редкую маршрутизацию |
| Speculative decoding | [speculative_decoding.md](explanations%20and%20examples%20WIP/speculative_decoding.md) | Генерация в 2–3 раза быстрее с черновой моделью |
| Perplexity | [perplexity.md](explanations%20and%20examples%20WIP/perplexity.md) | Одно число, которым меряют модель |
| Beam search | [beam_search.md](explanations%20and%20examples%20WIP/beam_search.md) | Несколько кандидатов вместо одного |
| Шпаргалка | [cheatsheet.md](explanations%20and%20examples%20WIP/cheatsheet.md) | Формулы и гиперпараметры в одном месте |
| FAQ | [faq.md](explanations%20and%20examples%20WIP/faq.md) | Типичные поломки |
| Encoder vs decoder | [encoder_decoder_architectures.md](explanations%20and%20examples%20WIP/encoder_decoder_architectures.md) | GPT vs BERT vs T5 |
| 📖 **Путь токена** | [a_tokens_journey.md](explanations%20and%20examples%20WIP/a_tokens_journey.md) | Одно предложение через каждый слой |
| 📖 **Полная история** | [the_complete_story.md](explanations%20and%20examples%20WIP/the_complete_story.md) | Весь рассказ: 22 части, ~7800 слов |

---

## 📖 Как читать

У каждой главы одна и та же схема из **четырёх шагов**:

| Шаг | Формат | Зачем |
|---|---|---|
| 1️⃣ **Аналогия** | Простой язык, уровень пятилетки | Сначала чуйка, потом формулы |
| 2️⃣ **Пример на числах** | Конкретные цифры гоняются через кусок модели | Видно, что происходит |
| 3️⃣ **Код с комментариями** | У каждой строки: `ЧТО` + `ЗАЧЕМ` | Понятно каждое решение |
| 4️⃣ **Схема** | Mermaid или ASCII | Поток данных на картинке |

> 💡 **Совет:** потерялся в коде — вернись к аналогии. Запутался в формуле — прыгни в пример на числах.

---

## ✨ Чем это не обычный туториал

| Что сравниваем | 😴 Обычный туториал | 🔥 Этот гайд |
|---|---|---|
| **Глубина** | «Attention помогает модели фокусироваться» | 8 шагов на числах + зачем `1/√d_k` + картинка маски |
| **Комментарии** | Почти нет | Каждая строка: ЧТО и ЗАЧЕМ |
| **Техника** | Как GPT-2 (2019) | Как LLaMA 3 (2024): RoPE, RMSNorm, SwiGLU |
| **Обучение** | HuggingFace Trainer | Свой цикл: AdamW, cosine warmup, mixed precision, накопление градиента |
| **Генерация** | `model.generate()` | Temperature, top-k, top-p, beam search, KV cache — с разбором |
| **Для кого** | Люди из ML | Питонисты без опыта в ML |
| **Схемы** | Нет | Mermaid, ASCII-матрицы, примеры на числах |

---

## 🎯 Чему научишься

- ✅ Объяснить, как GPT-4 режет текст через BPE
- ✅ Понять, почему RoPE, RMSNorm и SwiGLU вытеснили старые приёмы
- ✅ Посчитать attention руками на предложении из 3 токенов
- ✅ Отладить цикл обучения Transformer (скачки лосса, плоская линия, переобучение)
- ✅ Выбрать temperature, `top_k`, `top_p` под задачу
- ✅ Понять, зачем KV cache в боевой генерации
- ✅ Читать современные статьи по ML спокойно: все детали уже знакомы

---

## 🔮 Что делать после курса

| Эксперимент | Что менять | Чему учит |
|---|---|---|
| **Больше модель** | `num_layers` 12 → 24 | Как глубина помогает рассуждать |
| **Больше данных** | BookCorpus, C4, The Pile | Как качество и разнообразие данных бьют в результат |
| **Flash Attention** | Поставить `flash-attn`, подменить attention | Обучение в 2–5 раз быстрее, длиннее контекст |
| **Grouped Query Attention** | `num_kv_heads` меньше, чем `num_heads` | Как Mistral делает дешёвую генерацию |
| **LoRA** | Низкоранговые адаптеры | Подстроить модель, не уча заново целиком |
| **RLHF / DPO** | Модель награды / предпочтения | Как ChatGPT учится слушаться инструкций |
| **KV cache** | Держать ключи и значения между шагами | Генерация на порядки быстрее |
| **Mixture of Experts** | Гнать токены в разные FFN-эксперты | Как GPT-4 масштабируется до триллионов параметров |

---

## 📁 Файлы

```
📦 how-to-train-your-gpt/
├── 📄 README.md              ← ты здесь
├── 🐍 main.py                ← скрипт обучения (клонировал — запустил)
├── 📋 requirements.txt       ← зависимости одной командой
├── 📂 chapters/
│   ├── 🏠 00_overview.md     ← что такое GPT и зачем его собирать
│   ├── 🔧 01_setup.md        ← инструменты, GPU vs CPU, venv
│   ├── 🔪 02_tokenization.md ← BPE, EOS, эмодзи
│   ├── 🧊 03_embeddings.md   ← как числа становятся смыслом
│   ├── 📍 04_positional_encoding.md ← RoPE, пример, theta
│   ├── 🧠 05_attention.md    ← ⭐ ЯДРО (~713 строк). Q, K, V, scaling, маска
│   ├── 🧱 06_transformer_block.md ← RMSNorm, SwiGLU, residual, pre vs post
│   ├── 🏗️ 07_gpt_model.md    ← модель 151M, weight tying, logits
│   ├── 🏋️ 08_training.md     ← cross-entropy, backprop, AdamW, cosine warmup
│   ├── 🎤 09_inference.md    ← KV cache, temperature, top-k/p, beam search
│   ├── 📜 10_full_script.md  ← про main.py
│   └── 📊 11_glossary.md     ← откуда детали, разбор параметров
├── 📓 notebooks/             ← Jupyter, по главе
│   ├── 🎨 attention_visualized.ipynb ← веса attention на картинке
│   └── ☁️ colab_train.ipynb  ← обучение в облаке в один клик
├── 🎯 fine-tuning/           ← дообучение: LoRA, QLoRA, данные
│   ├── 📄 README.md
│   ├── 01_what_is_finetuning.md
│   ├── 02_lora_explained.md
│   ├── 03_qlora_explained.md
│   ├── 04_data_preparation.md
│   ├── 05_full_finetune.md
│   └── 📓 notebooks/lora_finetune.ipynb
├── 📚 explanations and examples WIP/ ← отдельные разборы (28 тем)
└── 📄 CONTRIBUTING.md
```

---

<p align="center">
  <i>«Любая достаточно хорошо объяснённая техника неотличима от магии. Пока не соберёшь её сам.»</i>
</p>

<p align="center">
  <sub>⭐ Звезда, если зашло | 🐛 Баги и PR к месту | 📖 Удачи в разборе</sub>
</p>
