# Zero-pretraining baseline (Colab)

**Question.** How much does the same QA post-training achieve when there is **no pretraining at all**?
The recorded token-budget curve starts at 67.1M processed tokens, and Question 4 compares a
2.6B-token self-pretrained base with the official base. This experiment adds the 0-token end.

Everything runs in one Colab notebook: [`no_pretraining_colab.ipynb`](no_pretraining_colab.ipynb).
It only reads recorded files in this repository and writes its outputs to Google Drive.
No existing code, configuration or result in the repository is modified.

## Design

The model, tokenizer, data, prompt and scoring follow the recorded Tiny Transformer protocol;
only the starting weights change.

| Arm | Base | Post-training | Relation to recorded work |
|---|---|---|---|
| Full SFT, LR 5e-5 and 1e-5 | SmolLM2-135M architecture, **random weights**: HF init, init seed 101, `o_proj`/`down_proj` divided by √60 (step 0 of the recorded budget trajectory) | Same as Question 4: batch 16, seed 17, 1,024 steps (8 epochs), 26-step warmup then constant LR, AdamW wd 0.01, clip 1.0 | Third line in the Question-4 figure |
| Full SFT, LR 3e-4 and 1e-3 | Same | Same, with learning rates typical for training from scratch | Gives random init a fair chance; all LRs are reported |
| LoRA, seeds 17/123/2026 (optional) | Same | Same as Questions 2–3: r 8, α 16, dropout 0.05, 7 projections, LR 2e-4, 2 epochs | 0-token point of the budget curve |
| Official base, full SFT LR 5e-5 (automatic in rebuild mode) | Official SmolLM2-135M | Same as Question 4 | Calibration against the recorded 67.03 validation F1 |

Recorded metrics per snapshot (steps 0/128/256/512/1,024): answer cross-entropy on all training and
validation questions, F1 on the first 128 training questions and all 128 validation questions,
and F1 on all 2,048 training questions at the final step. The output CSV uses the same columns as
[`../results/full_sft_snapshots.csv`](../results/full_sft_snapshots.csv).

## Data modes

The historical `qa_data.json` (2,048 train / 128 validation, SHA-256 `e0bf6d8c…`) is not in the repository.

- **original**: put that file at `ORIGINAL_QA_PATH`. The notebook checks its hash and that the current
  tokenizer reproduces the stored token IDs, then uses it unchanged. Results are directly comparable.
- **rebuild** (default when the file is absent):
  - The 128 validation questions are restored exactly from the IDs recorded in
    `repro/raw/smol135_nersc_20261126/qa/official_cuda/before_lora_dev.json`, in the recorded order.
    Titles, reference answers and token counts (764 target / 636 answer tokens) are checked against the record.
  - The 2,048 training questions cannot be recovered. They are resampled under the same rules:
    SQuAD 1.1 training articles disjoint from validation, no longer than the longest validation question,
    seed 261126.
  - The official-base full-SFT control runs automatically, so the zero-pretraining result can be read
    against a calibrated reference from the same run.
  - The original study's sealed-test articles are unknown, so the rebuilt sample may include them.
    Do not reuse it for a later sealed-test evaluation.

Before any training, a **protocol check** generates answers with the untrained official base on the 128
validation questions and compares them with the record (F1 7.32, per-question predictions). The notebook
stops if the check fails, unless `ALLOW_PROTOCOL_MISMATCH = True` is set deliberately.

## Run

1. Open the notebook in Colab:
   [Syndr0/tiny-zero-pretraining, branch `tiny-no-pretraining-baseline`](https://colab.research.google.com/github/Syndr0/tiny-zero-pretraining/blob/tiny-no-pretraining-baseline/tiny_transformer/no_pretraining/no_pretraining_colab.ipynb),
   or upload it (File → Upload notebook).
2. Select a GPU runtime with BF16 (A100, L4, or the Blackwell G4), matching the recorded precision;
   T4 falls back to FP32 and is slower.
3. Set `SMOKE = True` and Run all (a few minutes). Then set `SMOKE = False` and Run all again.
4. Completed arms are skipped after a disconnect; rerun all cells to continue.

Library versions are pinned to the original runs (Transformers 4.57.3, PEFT 0.18.0); Colab's CUDA PyTorch
is kept. Each full-SFT arm takes roughly 10–20 minutes on an A100, most of it in generation-based evaluation.

## Outputs

Written to `MyDrive/tiny_no_pretraining/<mode>/` and downloaded as one ZIP:

| File | Content |
|---|---|
| `protocol_check.json`, `official_before_dev.json` | Untrained official base against the recorded predictions |
| `full_sft/<arm>/` | `protocol.json`, `snapshots.json`, `history.json`, `result.json`, per-question predictions |
| `lora_zero/seed*/` | LoRA results and predictions |
| `no_pretraining_full_sft_snapshots.csv` | Same columns as `results/full_sft_snapshots.csv`, plus `data_mode` |
| `lora_zero_point.csv` | Per-seed 0-token LoRA scores |
| `full_sft_zero_pretraining.png`, `budget_with_zero_point.png` | New runs plotted with the recorded curves |
| `data_meta.json`, `environment.json` | Data mode, hashes, selection rules, versions, GPU |

To add the results to the repository later, copy the ZIP contents into a new
`tiny_transformer/no_pretraining/results/` folder in a separate commit.

## Differences from the recorded implementation

- The code is a self-contained reimplementation of `qa_smol135_control.py` (`build`, `batch`, `sum_loss`,
  `evaluate`, `lora`) and `qa_smol135_fullsft_diagnostic.py` (`run`, `ce`). The answer scorer is copied from
  the shared `genqa.engine.score_answer`; it reproduces the EM/F1 of all 1,024 recorded validation predictions.
- The full-gradient descent probes of Question 4 are not repeated.
- LoRA adapters are evaluated unmerged; the original merged them into the base and checked the error (≤ 0.002).
- One training seed per full-SFT arm; the 128 validation questions were examined repeatedly and are not a sealed test.
