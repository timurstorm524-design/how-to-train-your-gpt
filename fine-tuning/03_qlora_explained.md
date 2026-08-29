# QLoRA: квантизованная LoRA

## Коротко

QLoRA — это LoRA плюс quantization, квантизация. Базовую модель сжимают
до четырёх bit на вес, потом ставят адаптеры LoRA (Low-Rank
Adaptation) — низкоранговые адаптеры. Память падает в четыре–восемь раз
по сравнению с полной точностью. Модель на семь миллиардов параметров,
которой обычно нужно четырнадцать гигабайт, живёт меньше чем в четырёх.
Fine-tuning — дообучение под задачу — становится возможным на ноутбуке.

## Где происходит quantization

Quantization трогает только замороженную базу. Матрицы adapter —
адаптера LoRA — остаются в полной точности. На обучении веса в 4 bit
временно поднимают обратно в 16 bit на прямой и обратный проход.
Деквантизация сидит внутри вычисления. Ты её не видишь. Модель живёт в
четырёх bit, считает в шестнадцати.

```
Веса базовой модели (frozen — замороженные):
  Хранятся как 4-bit целые
  Для счёта поднимаются в bfloat16
  После счёта снова квантизуются (градиенты через них не идут)

Адаптеры LoRA (обучаемые):
  Хранятся и считаются в bfloat16
  Градиенты идут как обычно
```

## Зачем четыре bit

Обычный float32 тратит 32 bit на вес. Bfloat16 — 16 bit. Квантизация в
4 bit — 4 bit. Каждый шаг делит пополам и память, и время чтения весов
из памяти.

```
Модель float32 (7B параметров):     28 ГБ  (7B × 4 байта)
Модель bfloat16 (7B параметров):    14 ГБ  (7B × 2 байта)
4-bit quantized (7B параметров):     3.5 ГБ (7B × 0.5 байта)
Плюс адаптеры LoRA:                 ~0.1 ГБ (мелочь)
```

Экономия памяти резкая. Модель, которая в bfloat16 не влезает в 24
гигабайта RTX 3090, в 4 bit садится легко — и ещё остаётся место под
батчи обучения.

## Как устроена quantization

Quantization раскладывает числа с плавающей точкой по небольшому набору
целых. Самый простой вариант — округлить до ближайшего целого. Но веса
нейросети распределены неравномерно. В одних слоях они кучкуются у нуля.
В других размазаны широко.

QLoRA берёт приём NormalFloat4, NF4. Он считает, что веса похожи на
нормальное распределение, и ставит больше уровней квантизации около
нуля — там живёт большинство весов — и меньше по краям, где весов мало.

```
Обычная равномерная quantization (пример на 2 bit):
  0.00 ... 0.25 ... 0.50 ... 0.75 ... 1.00
  У каждого кармана одинаковая ширина.

Quantization NormalFloat (пример на 2 bit):
  0.00 ......... 0.10 . 0.40 ......... 1.00
  Больше карманов у нуля. Меньше по краям.
```

Ошибка квантизации при том же числе bit меньше. Большинство весов около
нуля и получают высокую точность. Редкие выбросы по краям — более
грубую. Так и устроены веса после pretraining — предобучения, которое
учит язык.

## Крошечный пример кода

Ниже упрощённая картина: как QLoRA квантизует и деквантизует веса на
обучении.

```python
import torch

def quantize_4bit(weights, block_size=64):
    """
    Квантизовать матрицу весов в 4 bit.
    Работает блоками — так точнее.
    """
    out_features, in_features = weights.shape
    quantized = torch.zeros(out_features, in_features // 2, dtype=torch.uint8)

    for i in range(0, out_features):
        for j_start in range(0, in_features, block_size):
            j_end = min(j_start + block_size, in_features)
            block = weights[i, j_start:j_end]

            # Минимум и максимум этого блока
            w_min = block.min()
            w_max = block.max()

            # Квантизация в 4 bit (16 уровней)
            scale = (w_max - w_min) / 15.0
            zero_point = -w_min / scale

            quantized_block = torch.clamp(
                torch.round(block / scale + zero_point), 0, 15
            ).to(torch.uint8)

            # Два значения по 4 bit — в один байт
            for j in range(0, len(quantized_block), 2):
                byte_idx = j_start // 2 + j // 2
                high = quantized_block[j] << 4
                low = quantized_block[j + 1] if j + 1 < len(quantized_block) else 0
                quantized[i, byte_idx] = high | low

    return quantized


def dequantize_4bit(quantized, original_shape, block_size=64):
    """
    Собрать приблизительные float из весов в 4 bit.
    В этой упрощённой версии scale по блокам не хранится.
    В настоящем QLoRA scale и zero point лежат рядом.
    """
    out_features, packed_in_features = quantized.shape
    in_features = packed_in_features * 2
    reconstructed = torch.zeros(out_features, min(in_features, original_shape[1]))

    for i in range(out_features):
        for j in range(0, min(in_features, original_shape[1]), 2):
            byte_idx = j // 2
            packed = quantized[i, byte_idx].item()
            high = (packed >> 4) & 0xF
            low = packed & 0xF
            if j < original_shape[1]:
                reconstructed[i, j] = float(high)
            if j + 1 < original_shape[1]:
                reconstructed[i, j + 1] = float(low)

    return reconstructed


# Пример: квантизовать и восстановить маленькую матрицу
weights = torch.randn(4, 16) * 0.5
quantized = quantize_4bit(weights, block_size=8)
reconstructed = dequantize_4bit(quantized, weights.shape, block_size=8)

# В настоящем QLoRA scale и сдвиг блока хранятся —
# восстановленные значения гораздо ближе к исходным
print(f"Original shape: {weights.shape}")
print(f"Quantized shape: {quantized.shape}")
print(f"Compression ratio: {weights.numel() * 4 / quantized.numel():.1f}x")
```

В настоящей реализации QLoRA scale и zero point хранятся рядом с
квантизованными значениями каждого блока. На деквантизации целые
переводят обратно своим блоковым масштабом и нулевой точкой. Точность
гораздо выше, чем в упрощённой версии выше: там блоковые метаданные
просто теряются.

## Двойная quantization

QLoRA второй раз квантизует уже сами константы квантизации. У каждого
блока весов есть масштаб: он переводит целые в числа с плавающей точкой
и обратно. По умолчанию эти масштабы лежат как float32. Двойная
quantization сжимает их до восьми bit.

Экономия небольшая. В среднем около 0.13 bit на параметр. Но на модели
в семь миллиардов это около 120 мегабайт. Когда модель едва влезает в
GPU, этого хватает, чтобы заметить.

## Paged-оптимизаторы

Обучение с QLoRA берёт оптимизатор, который ведёт память GPU как ОС
ведёт оперативку. Кончилась память на видеокарте — часть состояний
оптимизатора уезжает в CPU RAM. Когда они снова нужны — возвращаются
на GPU.

Так обучение не падает по out-of-memory. Без paging скачок памяти от
большого градиента может оборвать прогон. С paging оптимизатор гоняет
данные между GPU и CPU и переживает скачок.

Приём из операционных систем: виртуальная память даёт процессу больше,
чем есть физически, и сбрасывает страницы на диск. Та же идея, только
для памяти GPU на обучении.

## Обмен

QLoRA чуть медленнее LoRA из-за деквантизации. Каждый прямой и обратный
проход должен поднять базовые веса из четырёх bit в шестнадцать и
обратно. Это стоит времени. Обычно экономия памяти важнее штрафа по
скорости. Модель, которую в bfloat16 вообще не обучить, с QLoRA
обучается нормально.

Качество чуть ниже, чем у LoRA. Quantization вносит шум. Часть
информации теряется при переходе в четыре bit. Потеря небольшая. На
большинстве задач разница между QLoRA и LoRA — несколько процентов на
обычных бенчмарках.

## Что куда влезает

```
GPU 16 ГБ (ноутбук RTX 4080):
  LoRA: fine-tune до моделей ~7B
  QLoRA: fine-tune до моделей ~13B

GPU 24 ГБ (RTX 3090/4090):
  LoRA: fine-tune до моделей ~13B
  QLoRA: fine-tune до моделей ~34B

GPU 12 ГБ (RTX 3060/4060):
  LoRA: fine-tune до моделей ~3B
  QLoRA: fine-tune до моделей ~7B

GPU 8 ГБ (RTX 2070):
  LoRA: fine-tune до моделей ~1B
  QLoRA: fine-tune до моделей ~3B
```

## Живой кусок обучения QLoRA

Библиотека bitsandbytes, в ней как раз реализована QLoRA.

```python
import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

# Настроить квантизацию в 4 bit
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",            # NormalFloat4
    bnb_4bit_compute_dtype=torch.bfloat16, # Счёт в bfloat16
    bnb_4bit_use_double_quant=True,        # Двойная quantization
)

# Загрузить модель 7B в 4 bit (~4 ГБ вместо ~14 ГБ)
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-7b-hf",
    quantization_config=bnb_config,
    device_map="auto",
)

# Поверх — LoRA (библиотека peft). r — это rank, ранг адаптера.
from peft import LoraConfig, get_peft_model

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
# Output: trainable params: 8,388,608 || all params: 6,746,726,400 || trainable%: 0.12%

# Дальше учи как обычно. Обновляются только параметры LoRA.
# База в 4 bit остаётся замороженной.
```

## Что запомнить

QLoRA сжимает замороженную базу до четырёх bit. Адаптеры LoRA остаются
в полной точности. Вместе это даёт fine-tune моделей, которые иначе не
влезли бы в память GPU. Quantization NormalFloat4 при том же бюджете
bit точнее равномерной. Двойная quantization ещё чуть поджимает
константы квантизации. Paged-оптимизаторы не дают упасть по памяти.
QLoRA — обычный путь fine-tuning на бытовом железе.
