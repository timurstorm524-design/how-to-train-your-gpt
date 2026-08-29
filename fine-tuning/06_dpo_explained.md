# DPO: Direct Preference Optimization

## Коротко

DPO (Direct Preference Optimization) учит модель предпочитать хорошие
ответы плохим. Отдельный reward model — модель награды — как в RLHF
не нужен. DPO работает сразу с парами ответов. Каждый учебный пример
показывает выбранный ответ и отвергнутый на один и тот же prompt —
запрос. Модель учится поднимать вероятность выбранного и опускать
вероятность отвергнутого. Ни reward model, ни reinforcement learning.
Только набор предпочтений и небольшая правка loss.

## Где это в конвейере

DPO — метод fine-tuning, дообучения под задачу. Он берёт базовую
чат-модель, которая уже умеет следовать инструкциям, и поднимает
качество ответов. Сначала появился RLHF. DPO пришёл позже и проще. Цель
одна: выход модели ближе к тому, чего хотят люди.

```
Базовая модель (знает язык)
  → Instruction tuning (умеет следовать инструкциям)
    → DPO или RLHF (умеет отличать лучший ответ)
      → Выровненная модель (полезная, безопасная, честная)
```

Instruction tuning — обучение на инструкциях. После него модель уже
понимает, что её просят что-то сделать.

## Почему большинство команд ушло с RLHF на DPO

У RLHF три шага. Обучить reward model на человеческих предпочтениях.
Оценить им выходы языковой модели. Обновить языковую модель
reinforcement learning так, чтобы награда росла. Каждый шаг сложный и
легко ломается. Reward model можно обмануть. RL-обучение может плясать.
Весь процесс надо постоянно сторожить.

У DPO один шаг. Учить языковую модель прямо на данных предпочтений
изменённым loss. Loss толкает модель поднимать вероятность выбранных
ответов относительно отвергнутых. Отдельного reward model нет. Алгоритма
RL нет. Нестабильности нет. Цикл тот же, что у обычного fine-tuning.
Меняется только loss.

## Как работает DPO

DPO сравнивает два ответа на один prompt. Один человек предпочёл.
Другой отверг. Модель видит оба и двигает веса: выбранный становится
вероятнее, отвергнутый — менее.

Loss DPO — изменённая кросс-энтропия.

```
Дано:
  prompt: "Explain gravity to a child"
  chosen: "Gravity is the force that pulls things toward each other."
  rejected: "Gravity is a fundamental interaction."

Loss DPO:
  log_ratio = log(P(chosen | prompt)) - log(P(rejected | prompt))
  loss = -log(sigmoid(beta * log_ratio))
```

Параметр beta задаёт, насколько сильно модель толкают к выбранным
ответам. Больше beta — жёстче сигнал предпочтения. Меньше beta —
осторожнее. Обычно beta от 0.1 до 0.5.

Reference-модель — это модель до обучения DPO. DPO сравнивает вероятности
текущей модели с вероятностями reference-модели. Так модель не уезжает
слишком далеко от исходного поведения. Без reference-модели она могла
бы выучить выбранные ответы дословно. С reference-моделью она ловит
общий рисунок хорошего ответа.

```
Полный loss DPO с reference-моделью:

log_ratio_current = log(P_current(chosen | prompt)) - log(P_current(rejected | prompt))
log_ratio_ref = log(P_ref(chosen | prompt)) - log(P_ref(rejected | prompt))
loss = -log(sigmoid(beta * (log_ratio_current - log_ratio_ref)))
```

Вычитание log-отношения reference-модели и делает DPO рабочим. Вопрос:
предпочитает ли текущая модель выбранный ответ СИЛЬНЕЕ, чем это делала
reference-модель. Да — loss маленький. Нет — loss большой, модель
обновляют.

## Формат данных

Данные DPO простые. В каждом примере — prompt, выбранный ответ и
отвергнутый.

```json
{
  "prompt": "Explain gravity to a child.",
  "chosen": "Gravity is what keeps your feet on the ground. It pulls everything toward the Earth.",
  "rejected": "Gravity is a fundamental interaction. Newton described it mathematically."
}
```

Выбранный ответ лучше. Проще язык. Или полнее. Или без фактических
ошибок. Отвергнутый хуже. Жаргон. Или слишком короткий. Или с ошибкой.
Модель учится на разнице.

Качество обучения DPO целиком сидит в качестве пар предпочтений.
Отвергнутый на самом деле лучше выбранного — модель учит не тот урок.
Каждую пару надо собирать аккуратно. Хорошие данные дороги, без них
толку мало.

## Крошечный пример кода

```python
import torch
import torch.nn.functional as F

def dpo_loss(policy_model, reference_model, prompt_ids,
             chosen_ids, rejected_ids, beta=0.1):
    """
    Loss DPO для одной пары предпочтений.
    policy_model — модель, которую учим.
    reference_model заморожена и держит поведение до DPO.
    """
    with torch.no_grad():
        ref_chosen_logp = reference_model(chosen_ids)[0].log_softmax(-1).sum()
        ref_rejected_logp = reference_model(rejected_ids)[0].log_softmax(-1).sum()
    ref_log_ratio = ref_chosen_logp - ref_rejected_logp

    policy_chosen_logp = policy_model(chosen_ids)[0].log_softmax(-1).sum()
    policy_rejected_logp = policy_model(rejected_ids)[0].log_softmax(-1).sum()
    policy_log_ratio = policy_chosen_logp - policy_rejected_logp

    logits = policy_log_ratio - ref_log_ratio
    loss = -F.logsigmoid(beta * logits)

    return loss


# Пример вызова (схема)
preference_pairs = [
    {
        "prompt": "Explain gravity to a child.",
        "chosen": "Gravity is what keeps your feet on the ground.",
        "rejected": "Gravity is a fundamental physical interaction.",
    },
    {
        "prompt": "What is the capital of France?",
        "chosen": "The capital of France is Paris. It is known for the Eiffel Tower.",
        "rejected": "Paris.",
    },
]

policy_model = ...  # Твоя чат-модель
reference_model = ...  # Замороженная копия той же модели

for pair in preference_pairs:
    prompt_ids = tokenize(pair["prompt"])
    chosen_ids = tokenize(pair["chosen"])
    rejected_ids = tokenize(pair["rejected"])

    loss = dpo_loss(policy_model, reference_model, prompt_ids,
                    chosen_ids, rejected_ids, beta=0.1)
    loss.backward()
    optimizer.step()
```

## DPO против RLHF

| Сторона | RLHF | DPO |
|---|---|---|
| Шаги | 3 (reward model + PPO + штраф KL) | 1 (прямой loss) |
| Стабильность | Может плясать. Нужна тонкая настройка | Стабильно. Обычное обучение с учителем |
| Счёт | Дороже. Надо гонять reward model | Дешевле. Только policy-модель |
| Сложность кода | Высокая. PPO писать неприятно | Низкая. Правка loss |
| Данные | Те же пары предпочтений | Те же пары предпочтений |
| Качество | Проверено. Так собран ChatGPT | На многих бенчмарках сопоставимо |

В открытом сообществе DPO по большей части вытеснил RLHF. Проще
собрать, на большинстве бенчмарков результаты близкие. Главный плюс
RLHF — можно учиться с живой обратной связи: модель генерирует ответы,
люди оценивают их сразу. DPO просит заранее собранные пары. На офлайн-
наборах методы ведут себя похоже.

## Когда брать DPO

Бери DPO, если есть человеческие предпочтения и хочешь поднять качество
ответов выше того, что даёт один instruction tuning. Модель уже должна
следовать инструкциям. DPO не научит базовую модель чатиться. Он только
улучшает ту, которая уже чатится.

Бери DPO, когда хочешь меньше вредных выходов, или больше фактической
точности, или более сжатые ответы, или стиль под конкретные правила.
Любое измерение качества, которое можно выразить как предпочтение между
двумя ответами, можно крутить DPO.

## Что запомнить

DPO учит модель прямо на парах предпочтений, без отдельного reward
model. Loss толкает модель предпочитать выбранные ответы отвергнутым.
Reference-модель не даёт уехать слишком далеко от исходного поведения.
DPO проще и стабильнее RLHF и даёт сопоставимые результаты. В открытом
сообществе это обычный способ оптимизации предпочтений.
