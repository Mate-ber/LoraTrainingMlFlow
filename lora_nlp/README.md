# Session 10 Homework — LoRA NLP fine-tuning tracked with MLflow

Fine-tuned an NLP model with **LoRA** and tracked several experiments in **MLflow**
so the runs can be compared in the MLflow UI.

- **Base model:** `distilbert-base-uncased` (sequence classification)
- **Method:** LoRA via [`peft`](https://github.com/huggingface/peft)
- **Dataset:** [AG News](https://huggingface.co/datasets/fancyzhx/ag_news) — 4-class topic classification (3000 train / 1000 validation)
- **Tracking:** MLflow server at `http://127.0.0.1:5000`, experiment `session-10-lora-agnews`

Each run logs: model name, LoRA config (`r`, `alpha`, `dropout`, target modules),
training params (lr, batch size, epochs), validation metrics (accuracy, F1,
precision, recall, loss), the trained LoRA adapter + the `mlflow.transformers`
model, and a `notes` tag describing what changed.

## The four runs

| Run | LoRA r | alpha | dropout | lr | batch | epochs | What changed |
|---|---|---|---|---|---|---|---|
| `baseline-r8`   | 8  | 16 | 0.05 | 2e-4 | 16 | 2 | Baseline LoRA config |
| `low-rank-r4`   | 4  | 8  | 0.05 | 2e-4 | 16 | 2 | Smaller rank → fewer trainable params |
| `high-rank-r16` | 16 | 32 | 0.10 | 2e-4 | 16 | 2 | Larger rank + more dropout |
| `high-lr-3ep`   | 8  | 16 | 0.05 | 5e-4 | 32 | 3 | Higher LR, bigger batch, more epochs |

## Results (ranked by macro F1 on 1000 validation examples)

| Run | val acc | val F1 | val loss | trainable params |
|---|---|---|---|---|
| **`high-lr-3ep`** 🏆 | **0.8990** | **0.8935** | **0.3046** | 1.09% |
| `high-rank-r16` | 0.8970 | 0.8927 | 0.3292 | 1.31% |
| `baseline-r8` | 0.8920 | 0.8876 | 0.3342 | 1.09% |
| `low-rank-r4` | 0.8900 | 0.8855 | 0.3365 | 0.99% |

**Best run: `high-lr-3ep`** — highest F1 and accuracy *and* lowest loss. It uses the
same LoRA size as the baseline (r=8), so the gain came from the training schedule
(higher LR, bigger batch, extra epoch), not from more parameters. `high-rank-r16`
used 20% more trainable params yet scored lower — so the schedule mattered more than
LoRA rank here.


`http://127.0.0.1:5000`
