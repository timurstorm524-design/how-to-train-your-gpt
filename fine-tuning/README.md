# Fine-tuning: чтобы модель стала полезной

Эта папка — про то, как взять уже обученную языковую модель и подстроить её под задачу. Pretraining учит язык. Fine-tuning — дообучение — учит быть полезной.

## Что внутри

| Файл | Тема |
|---|---|
| [01_what_is_finetuning.md](01_what_is_finetuning.md) | Зачем дообучать. Виды: full, LoRA, QLoRA. |
| [02_lora_explained.md](02_lora_explained.md) | LoRA целиком. Низкоранговое разложение. Математика простыми словами. |
| [03_qlora_explained.md](03_qlora_explained.md) | QLoRA. Квантизация плюс LoRA. Чтобы влезло в ноутбук. |
| [04_data_preparation.md](04_data_preparation.md) | Как готовить данные для instruction tuning. Шаблоны чата. |
| [05_full_finetune.md](05_full_finetune.md) | Полное дообучение. Когда стоит, когда нет. |
| [06_dpo_explained.md](06_dpo_explained.md) | DPO. Учим предпочтения без RL. |
| [07_prompt_vs_finetune.md](07_prompt_vs_finetune.md) | Когда хватит промпта, а когда надо дообучать. |

## Ноутбук

[`notebooks/lora_finetune.ipynb`](notebooks/lora_finetune.ipynb). Рабочий ноутбук: маленькую модель дообучаем LoRA на игрушечном наборе инструкций. Хватает одной бытовой видеокарты.

## Порядок чтения

Начни с 01 — общая картина. Потом 02: LoRA, этим пользуются почти все. 03 добавляет квантизацию для ещё более слабых GPU. 04 — как готовить данные. 05 — полный проход по весам. 06 — DPO, более простой родственник RLHF. 07 — помочь решить, промпт это или fine-tuning.
