# Self-pretraining on SQuAD text (Colab)

**Question.** Krishna et al. (ACL 2023), *Downstream Datasets Make Surprisingly Good Pretraining Corpora*,
pretrain a randomly initialized model only on the text of the downstream dataset and then fine-tune it on the
same labelled data. On SQuAD (extractive QA, ELECTRA/RoBERTa) this recovers 40–80% of the benefit of standard
pretraining. This experiment asks whether the same holds for **generative** QA with SmolLM2-135M.

Notebook: [`self_pretraining_colab.ipynb`](self_pretraining_colab.ipynb). It reuses the cells of
[`../no_pretraining/no_pretraining_colab.ipynb`](../no_pretraining/no_pretraining_colab.ipynb) unchanged
(constants, scorer, QA data, model, full SFT, LoRA) and adds one pretraining stage in front.
No existing file in the repository is modified.

## Design

| Stage | Data | Objective |
|---|---|---|
| 1. Self-pretraining | SQuAD 1.1 **training split** paragraphs, each followed by its questions; **no answers**; every article that contains a validation question is removed; 8 further articles are held out to measure LM loss | Next-token prediction on all tokens |
| 2. Post-training | The same 2,048 QA training examples as the zero-pretraining run | Answer + EOS cross-entropy only |

- Pretraining recipe = the recorded budget trajectory (`training/configs/token_budget_plan.json`) with a different
  corpus: init seed 101 with residual scaling, 2,048-token sequences, 512 sequences per update, AdamW LR 3e-3,
  betas (0.9, 0.95), weight decay 0.01, clip 1.0, 32 warmup steps then constant, BF16 autocast.
- One evaluated checkpoint: 128 updates = **134M processed tokens** (many passes over a few-million-token corpus).
  The 67M-token checkpoint is saved but not evaluated.
- Post-training: full SFT at LR 5e-5 (identical to Question 4) and one LoRA seed (identical to Questions 2–3).

| Compared with | Validation F1 |
|---|---|
| Random init, same SFT (zero-pretraining notebook) | about 0.2–0.5 |
| FineWeb-Edu self-pretraining, 2.6B tokens (recorded) | 34.97 |
| Official SmolLM2-135M (recorded) | 67.03 |
| FineWeb-Edu budget curve at 134M tokens, LoRA (recorded) | 0.0 |

## Run

Open the notebook in Colab, pick the fastest available GPU (H100, G4, A100, L4), run all with `SMOKE = True`,
then with `SMOKE = False`. Outputs go to `MyDrive/tiny_no_pretraining/<mode>/self_pretrain/`,
`full_sft/squadpre134M_lr5e-05/` and `lora_squadpre134M/`, next to the zero-pretraining results.

## Limits

One checkpoint, one SFT seed, one LoRA seed. Weight decay is applied to all parameters. The 128 validation
questions have been examined repeatedly and are not a sealed test.
