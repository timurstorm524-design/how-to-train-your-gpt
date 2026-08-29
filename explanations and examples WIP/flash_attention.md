# Flash Attention: как ускорить attention

## Коротко

`Flash Attention` — не новый вид attention. Та же математика, только
быстрее. Обычный attention считает полную матрицу Q умножить на K
транспонированное, потом softmax, потом умножение на V. Для этого надо
читать и писать огромную промежуточную матрицу из памяти GPU. Flash
Attention эту матрицу вообще не хранит. Считает attention маленькими
блоками и держит всё в быстрой памяти на чипе GPU. На длинных
последовательностях обучение и генерация быстрее в два–четыре раза.

Каждый серьёзный прогон LLM с 2022 идёт с Flash Attention. Это не
опциональная оптимизация. Это разница между обучением на 2048 токенах
и на 32768 токенах на той же GPU.

## Где узкое место

У GPU два вида памяти. Большая память — HBM, она же VRAM — хранит всё.
Веса модели. KV cache. Данные обучения. Она большая, но медленная.
Чтение оттуда — сотни циклов. Маленькая память — SRAM — живёт на самом
чипе GPU. Крошечная, но очень быстрая. Несколько мегабайт. Чтение —
несколько циклов.

Обычная реализация attention пишет полную матрицу attention в HBM.
Потом читает её обратно для softmax. Потом пишет веса обратно в HBM.
Потом читает их снова для умножения на V. Каждое такое чтение и запись
— узкое место.

```
Поток памяти в обычном attention:

  Q, K, V в HBM
    → Загрузить Q, K, посчитать scores
    → Записать матрицу scores в HBM  (seq_len × seq_len)
    → Прочитать scores из HBM для softmax
    → Записать матрицу weights в HBM (seq_len × seq_len)
    → Прочитать weights и V из HBM, посчитать выход
    → Записать выход в HBM

  Беда: матрица seq_len × seq_len огромная.
  На 8192 токена: 8192 × 8192 × 2 байта = 134 МБ только на scores.
  Каждый слой Transformer это читает и пишет.
  96 слоёв × 134 МБ ≈ 13 ГБ трафика HBM только на attention.
```

Flash Attention полную матрицу не пишет. Считает attention плитками,
которые целиком влезают в SRAM. Счёт идёт на чипе. В HBM пишут только
выход.

```
Поток памяти в Flash Attention:

  Q, K, V в HBM
    → Загрузить плитку Q в SRAM
    → Загрузить плитку K в SRAM
    → Посчитать scores для этой пары плиток
    → Softmax онлайн (нарастающим итогом)
    → Загрузить соответствующую плитку V
    → Накопить взвешенные values в SRAM
    → В HBM записать только финальную плитку выхода

  Итог: матрицы seq_len × seq_len в HBM нет.
  Трафик памяти растёт как seq_len, а не как квадрат seq_len.
```

## Две главные идеи

### Tiling — нарезка на плитки

Вместо того чтобы сразу гонять целые матрицы Q и K, режем их на мелкие
плитки. Плитка Q — 128 токенов на 64 измерения. Плитка K — 128 токенов
на 64 измерения. Scores между этими плитками — 128 на 128. Это влезает
в SRAM. Обрабатываем по одной паре плиток. Копим результат.

Как читать книгу по странице, а не раскладывать все страницы на полу.
В руках одна страница, а книгу прочитаешь и без большего стола.

### Online softmax — softmax на лету

Обычный softmax считают в два прохода. Сначала ищут максимум — чтобы
числа не взорвались. Потом считают экспоненты и делят на сумму. Для
этого нужны все scores сразу.

Online softmax считает softmax нарастающим итогом, по мере прихода
каждой плитки scores. Держит текущий максимум и текущую сумму. Пришла
плитка с большим максимумом — перемасштабирует прошлый результат.
Последняя плитка обработана — выход готов. Второй проход не нужен.

```
Online softmax для плитки i:

  m_new = max(m_old, max(scores_i))
  sum_new = sum_old × exp(m_old - m_new) + sum(exp(scores_i - m_new))
  output = (output_old × sum_old × exp(m_old - m_new)
           + V_i × sum(exp(scores_i - m_new))) / sum_new
  m_old = m_new
  sum_old = sum_new
```

Перемасштабирование через `exp(m_old - m_new)` чинит старый выход,
когда максимум вырос. Математически это то же самое, что softmax по
всем scores сразу. Просто кусками.

## Зачем это важно для causal mask

Flash Attention с causal mask ещё быстрее. Плитки в верхней треугольной
части матрицы attention — нули. Считать их не надо. Пропускаем целиком.
Для последовательности длины N считать нужно примерно половину плиток.
Вторая половина ноль уже из маски.

```
Плитки causal attention (N=6 плиток по 128 токенов):

            K0  K1  K2  K3  K4  K5
         Q0 ██  ░░  ░░  ░░  ░░  ░░
         Q1 ██  ██  ░░  ░░  ░░  ░░
         Q2 ██  ██  ██  ░░  ░░  ░░
         Q3 ██  ██  ██  ██  ░░  ░░
         Q4 ██  ██  ██  ██  ██  ░░
         Q5 ██  ██  ██  ██  ██  ██

  ██ = эту плитку считаем
  ░░ = пропускаем (нули из causal mask)

  Считаем плиток: 21 из 36 = 58 процентов полной матрицы
```

Обычный attention всё равно пишет нули в верхний треугольник. Flash
Attention их не трогает. Считает только нижний треугольник. На длинных
последовательностях это примерно вдвое режет уже уменьшенную работу.

## Разница в скорости

Обучение, длина последовательности 2048, GPU A100.

```
Обычный attention:      85 мс на прямой проход
Flash Attention V1:     24 мс на прямой проход  (в 3.5 раза быстрее)
Flash Attention V2:     19 мс на прямой проход  (в 4.5 раза быстрее)

Память под scores attention:
Обычный attention:      64 МБ на слой
Flash Attention:         0 МБ на слой (матрицу не материализуют)

Максимальная длина на A100 40 ГБ:
Обычный attention:      ~4096 токенов
Flash Attention:        ~16384 токена (в 4 раза длиннее)
```

Разница растёт с длиной последовательности. На 8192 токенах Flash
Attention может быть в 8 раз быстрее обычного. Экономия памяти значит:
на той же GPU можно учить последовательности в четыре раза длиннее или
взять batch в четыре раза больше.

## Упрощённый набросок кода

Это не продакшен-код. Это структура. Настоящий Flash Attention пишут
на CUDA C++ и жёстко заточивают под конкретные архитектуры GPU.

```python
def flash_attention_forward(Q, K, V, causal=True, block_size=128):
    """
    Упрощённый flash attention. Считает attention блоками,
    чтобы не материализовать полную матрицу N×N.
    """
    batch, heads, seq_len, head_dim = Q.shape
    scale = 1.0 / math.sqrt(head_dim)

    output = torch.zeros_like(Q)

    for i in range(0, seq_len, block_size):
        q_block = Q[:, :, i:i + block_size]
        q_max = torch.full((batch, heads, block_size, 1),
                           float('-inf'), device=Q.device)
        q_sum = torch.zeros(batch, heads, block_size, 1, device=Q.device)
        out_block = torch.zeros_like(q_block)

        j_end = (i + block_size) if causal else seq_len
        for j in range(0, j_end, block_size):
            k_block = K[:, :, j:j + block_size]
            v_block = V[:, :, j:j + block_size]

            scores = (q_block @ k_block.transpose(-2, -1)) * scale

            new_max = torch.maximum(q_max, scores.max(dim=-1, keepdim=True).values)
            correction = torch.exp(q_max - new_max)

            exp_scores = torch.exp(scores - new_max)
            new_sum = correction * q_sum + exp_scores.sum(dim=-1, keepdim=True)

            out_block = (correction * q_sum / new_sum) * out_block
            out_block = out_block + (exp_scores / new_sum) @ v_block

            q_max = new_max
            q_sum = new_sum

        output[:, :, i:i + block_size] = out_block

    return output
```

Главное: `out_block` копится на месте во внутреннем цикле, полную
матрицу scores нигде не хранят. Текущие max и sum держат состояние
softmax. Максимум вырос — член correction перемасштабирует прошлый
выход. Все плитки K обработаны — у блока плиток Q полный выход
attention.

## Можно ли Flash Attention в этом проекте

Да. Пакет на pip называется `flash-attn`. Поставь и замени прямой
проход attention на `flash_attn_func`. Но есть два крючка.

Первый: работает только на NVIDIA GPU с compute capability 8.0 и выше.
Это A100, H100, RTX 3090, RTX 4090. На CPU, Apple MPS и старых GPU —
нет.

Второй: API ждёт слегка другую раскладку тензора. Вход должен быть
формы batch, seq_len, num_heads, head_dim — измерение последовательности
раньше измерения голов. У нас batch, num_heads, seq_len, head_dim.
Надо транспонировать.

```python
# Flash Attention в нашей модели
from flash_attn import flash_attn_func

# Наш attention (упрощённо):
qkv = self.qkv_proj(x)
qkv = qkv.reshape(batch, seq, 3, num_heads, head_dim)
qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, batch, heads, seq, head_dim]
q, k, v = qkv[0], qkv[1], qkv[2]

# Flash Attention ждёт [batch, seq, heads, head_dim]:
q = q.permute(0, 2, 1, 3)  # [batch, seq, heads, head_dim]
k = k.permute(0, 2, 1, 3)
v = v.permute(0, 2, 1, 3)

output = flash_attn_func(q, k, v, causal=True)

output = output.permute(0, 2, 1, 3)  # Обратно в [batch, heads, seq, head_dim]

# Дальше как обычно
output = output.transpose(1, 2).contiguous()
output = output.reshape(batch, seq, d_model)
output = self.out_proj(output)
```

## Что запомнить

Flash Attention — та же математика attention, только быстрее. Полную
матрицу N на N в память GPU не пишет. Считает плитками в быстрой памяти
на чипе. Online softmax считает softmax нарастающим итогом, без второго
прохода.

На последовательностях короче 512 токенов разница небольшая. Дольше
2048 токенов Flash Attention быстрее в 3–8 раз. Памяти меньше, потому
что матрицу attention не хранят: на той же GPU длиннее контекст или
больше batch.

Каждый продакшен-прогон LLM с 2022 идёт с Flash Attention. Для серьёзной
работы это не опция. Это требование.
