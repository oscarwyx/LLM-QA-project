# QA post-training without pretraining, and with SQuAD-only self-pretraining

**Question.** How much of SmolLM2-135M's question-answering ability after post-training comes from pretraining?
We train the same architecture on the same 2,048 SQuAD questions from three starting points:

1. **Random init**: no pretraining at all.
2. **SQuAD self-pretraining**: random init, then language-model pretraining on the text of SQuAD itself.
   This follows Krishna et al. (ACL 2023), *Downstream Datasets Make Surprisingly Good Pretraining Corpora*.
3. **Official SmolLM2-135M**: the released checkpoint, used as the reference.

We compare them with the team's earlier FineWeb-Edu self-pretrained base (2.6B tokens).

**Answer: negative result.**

- Without pretraining, QA post-training produces no generalization at any of the four learning rates we tried.
  Validation F1 is between 0.20 and 0.50, and no validation answer is ever exactly right.
  The same post-training on the official base reaches **69.06**.
- Self-pretraining on SQuAD text (3.8M tokens, 35 passes, 134M processed tokens) does not change this.
  Validation F1 is **0.28** with full SFT at LR 5e-5, **0.63** at LR 3e-4, and **1.03** with LoRA.
  It closes **0%** of the gap between random init and the official base; Krishna et al. report about 78% on SQuAD.
- Self-pretraining changes how fast the model fits the training set and lowers validation cross-entropy,
  but no learning rate turns that into correct answers on new questions.

![Full SFT from every base](report_figure.png)

*Figure 1. Full SFT from every base: validation F1, training F1 and validation answer cross-entropy at the five
snapshots. Random-init arms are grey, SQuAD self-pretrained arms orange, the official base blue, and the
recorded FineWeb-Edu 2.6B base green. The green line is the team's recorded run on the original QA training
questions. Its validation numbers are on the same 128 questions with the same cross-entropy definition: the
recorded and the new official run have the same step-0 validation CE, 2.7237242.*

## Setup

| | |
|---|---|
| Model | SmolLM2-135M architecture, tokenizer pinned to revision `93efa2f0`. Random init is HF default init with `o_proj`/`down_proj` divided by √60, seed 101 (step 0 of the team's budget trajectory). |
| QA data | 2,048 training and 128 validation SQuAD 1.1 questions. The 128 validation questions are the team's recorded IDs, restored exactly. The original 2,048 training questions are not in the repository, so they were resampled under the recorded rules: training split, articles disjoint from validation, length ≤ the longest validation question. |
| Prompt and target | `BOS + "Context: …\nQuestion: …\nAnswer:"`; target `" " + first reference answer + EOS`. |
| Evaluation | Greedy generation, at most 64 new tokens. Official SQuAD EM/F1 against all references. |
| Full SFT | Identical to the team's Question 4: AdamW (weight decay 0.01), batch 16, 1,024 steps (8 epochs), 26 warmup steps then constant LR, clip 1.0, loss on answer + EOS only, seed 17. Snapshots at steps 0/128/256/512/1,024. |
| LoRA | Identical to the team's Questions 2–3: rank 8, α 16, dropout 0.05, 7 projection types, LR 2e-4, 10% warmup + cosine, 2 epochs (256 steps). |
| Precision and hardware | FP32 master weights with BF16 autocast. The random-init and official arms, the zero-pretraining LoRA seeds and the self-pretrained LR 3e-4 arm ran on a Colab L4. Self-pretraining, the self-pretrained LR 5e-5 arm and the self-pretrained LoRA ran on a Colab G4 (RTX PRO 6000 Blackwell). |

**Calibration of the rebuilt data.** The untrained official base scores 7.34 validation F1 against the recorded 7.32.
After full SFT at LR 5e-5 it reaches 69.06 against the recorded 67.03. So the rebuilt training sample gives the
official base the same result as the original data, within 2 F1.

**SQuAD self-pretraining corpus.**

- Source: SQuAD 1.1 training split.
- Each document is one article: every paragraph followed by its questions, one per line. Answers are **not** included.
- The 40 articles that contain a validation question are removed.
- 8 further articles are held out to measure LM loss.
- Size: 394 articles, 16,880 paragraphs, **3,836,142 tokens**. The 384 articles used for the SFT questions are all in the corpus.

**Self-pretraining recipe.** This is the team's FineWeb-Edu budget recipe (`training/configs/token_budget_plan.json`)
with the corpus swapped:

- Init seed 101 as above.
- 2,048-token sequences, 512 per update (1,048,576 tokens).
- AdamW LR 3e-3, betas (0.9, 0.95), eps 1e-8, weight decay 0.01, clip 1.0.
- 32 warmup steps, then constant LR.
- **128 updates = 134,217,728 processed tokens = 35.0 passes** over the corpus.
- Runtime: 33.2 minutes (67k tokens/s).

## Results

### 1. Final results of every arm

| Base | Post-training | Train F1 (2,048) | Train EM (2,048) | **Validation F1** | Validation EM | Validation CE |
|---|---|---|---|---|---|---|
| Random init | Full SFT, LR 1e-5 | 92.88 | 90.53 | **0.20** | 0 | 9.01 |
| Random init | Full SFT, LR 5e-5 | 86.57 | 82.28 | **0.50** | 0 | 8.02 |
| Random init | Full SFT, LR 3e-4 | 25.15 | 18.21 | **0.42** | 0 | 7.58 |
| Random init | Full SFT, LR 1e-3 | 0.72 | 0.15 | **0.35** | 0 | 7.81 |
| Random init | LoRA, seeds 17 / 123 / 2026 | – | – | **0.00 / 0.54 / 0.00** | 0 | – |
| SQuAD self-pretrained, 134M | Full SFT, LR 5e-5 | 4.97 | 2.64 | **0.28** | 0 | 6.15 |
| SQuAD self-pretrained, 134M | Full SFT, LR 3e-4 | 71.17 | 61.62 | **0.63** | 0 | 7.22 |
| SQuAD self-pretrained, 134M | LoRA, seed 17 | 0.97 (first 128) | 0 | **1.03** | 0 | – |
| FineWeb-Edu self-pretrained, 2.6B (recorded) | Full SFT, LR 5e-5 | 99.87 | – | **34.97** | – | 1.36 |
| Official SmolLM2-135M | Full SFT, LR 5e-5 | 100.00 | 100.00 | **69.06** | 55.47 | 0.84 |

- All values are at the final step (1,024 for full SFT, 256 for LoRA).
- CE is the token-mean cross-entropy over answer + EOS, in nats.
- The FineWeb-Edu row is the team's recorded run on the original QA data (`results/full_sft_snapshots.csv`).
- Per-snapshot values for every new arm are in [`report_snapshots.csv`](report_snapshots.csv).

**Share of the pretraining gap that each base closes,** measured as in Krishna et al.: (base − random init) / (official − random init).
Random init and official are both taken at LR 5e-5 (0.50 and 69.06).

| Base | Validation F1 | Share of the gap closed |
|---|---|---|
| SQuAD self-pretrained, full SFT LR 5e-5 | 0.28 | −0.3% |
| SQuAD self-pretrained, full SFT LR 3e-4 (its best) | 0.63 | 0.2% |
| FineWeb-Edu self-pretrained, 2.6B tokens | 34.97 | 50% (52% against the recorded official 67.03) |
| Krishna et al., ELECTRA-small, SQuAD | 15.82 → 63.01 (off-the-shelf 75.96) | 78.5% |
| Krishna et al., RoBERTa-base, SQuAD | 14.93 → 67.23 (off-the-shelf 81.89) | 78.1% |

### 2. Without pretraining: the model memorizes or fails to fit, and never generalizes

The four learning rates give the full range of training behaviour. Validation F1 is the same at all of them:

| LR | What happens on the training set | Validation F1 |
|---|---|---|
| 1e-5 | Memorizes: train F1 92.9 | 0.20 |
| 5e-5 | Memorizes: train F1 86.6 | 0.50 |
| 3e-4 | Partly fits: train F1 25.1 | 0.42 |
| 1e-3 | Does not fit: train CE 4.20, train F1 0.7 | 0.35 |

- The best snapshot of any random-init arm is 1.62 (LR 5e-5, step 512).
- Validation cross-entropy is lowest at step 128 in every random-init arm (6.69–7.53) and rises afterwards.
  Fitting the training set makes validation worse from that point on.
- The official base reaches 63.7 validation F1 within the first epoch (step 128) and 71.97 at step 256.
- So the QA recipe works, and what random init lacks is not a better learning rate.

### 3. SQuAD self-pretraining: the LM learns, but QA does not

![Self-pretraining LM loss](report_selfpretrain_lm.png)

*Figure 2. LM loss during self-pretraining, on the corpus and on the 8 held-out articles.*

| Processed tokens | 0 | 17M | 34M | 67M | 101M | 134M |
|---|---|---|---|---|---|---|
| Corpus LM loss | 11.25 | 7.06 | 6.82 | 6.32 | 5.73 | **5.25** |
| Held-out-article LM loss | 11.26 | 7.27 | 7.04 | 6.64 | 6.21 | **6.07** |

- Held-out loss falls throughout, so the model learns SQuAD-style text that it has not seen.
- The gap between corpus and held-out loss grows from 0.32 (67M tokens) to 0.82 (134M tokens).

After QA post-training, the self-pretrained base behaves differently from random init in fitting, but not in generalization:

- **Lower validation cross-entropy.**
  - At step 0, before any QA training, validation CE is already 8.37, against 11.25 for random init.
  - At its minimum (step 128–256) it is 5.51, against 6.69–7.53 for every random-init arm, and it stays lowest
    at the end (6.15 at LR 5e-5).
  - The self-pretrained model assigns more probability to the right answers than random init does, but greedy
    decoding never produces them.
  - The gain is small on the scale that matters: the FineWeb-Edu 2.6B base reaches 0.98 at its minimum and the
    official base 0.48 (Figure 1, right).
- **Fitting speed depends on LR.**
  - At LR 5e-5 the self-pretrained base fits the training set much more slowly than random init: train F1 5.0 against 86.6, train CE 3.21 against 0.28.
  - At LR 3e-4 it fits faster than random init: train F1 71.2 against 25.1.
  - Pretraining on SQuAD text changes optimization, in both directions depending on LR.
- **Validation F1 does not move.**
  - Final values: 0.28 and 0.63; best snapshot: 1.10 (LR 3e-4, step 512).
  - The highest validation F1 of the self-pretrained base is 1.32, at step 0, before any QA training. That model
    does not stop, and its long outputs share an occasional word with a reference.
- **LoRA** on the self-pretrained base gives 1.03.
  - That is about the zero-pretraining seed range (0.00–0.54) and the recorded FineWeb-Edu budget curve at the
    same 134M tokens (0.0, three seeds).
  - The FineWeb-Edu curve reaches 0.26 at 268M, 5.32 at 537M, 12.31 at 805M and 15.69 at 1,074M tokens.

### 4. What the models output

Statistics of the final validation predictions (128 questions). "Span of context" means the prediction appears
verbatim in its context; short fragments such as `19` count when they occur.

| Base, post-training | Exact matches | Questions with any overlap | Distinct predictions | Span of context | Contains a digit | Most frequent prediction |
|---|---|---|---|---|---|---|
| Official, full SFT 5e-5 | 71 | 101 | 125 | 118 | 24 | `three` (2) |
| Random init, full SFT 1e-5 | 0 | 1 | 107 | 17 | 70 | `19` (6) |
| Random init, full SFT 5e-5 | 0 | 4 | 122 | 0 | 57 | `1919` (2) |
| Random init, full SFT 3e-4 | 0 | 8 | 113 | 1 | 41 | `2000` (8) |
| Random init, full SFT 1e-3 | 0 | 5 | 79 | 3 | 53 | `199` (11), `The NationalIt` (11) |
| Random init, LoRA (3 seeds) | 0 | 0–2 | 42–74 | 6–15 | 122–127 | `19` (36–52) |
| SQuAD self-pretrained, full SFT 5e-5 | 0 | 2 | 100 | 6 | 74 | `1988` (8) |
| SQuAD self-pretrained, full SFT 3e-4 | 0 | 4 | 125 | 2 | 31 | `seven` (2) |
| SQuAD self-pretrained, LoRA | 0 | 4 | 41 | 7 | 112 | `10` (13) |

For reference, 24 of the 128 reference answers contain a digit.

- **The official base answers by copying from the context:** 118 of 128 predictions are spans of it.
- **No random-init or self-pretrained model learned to copy.**
  - Their predictions are short strings produced without reading the context: years, numbers and phrases such
    as `the 1th century` or `The United States`.
  - The LoRA runs mostly collapse to one string: `19` or repetitions of it.
- **Their F1 scores come from 0–8 questions with partial word overlap.**
  - One question is worth up to 0.78 F1, so every difference between these arms is within one or two questions.
  - Their ranking (for example 0.63 against 0.50) carries no information.

## Comparison with Krishna et al. (ACL 2023)

| | Krishna et al., SQuAD | This study |
|---|---|---|
| Model | ELECTRA-small (14M), RoBERTa-base (110M), encoders | SmolLM2-135M, decoder |
| Pretraining objective | Replaced-token detection / masked LM | Next-token prediction |
| Pretraining length | 1M updates × 128 × 128 tokens (ELECTRA), 100K updates × 512 × 512 tokens (RoBERTa) | 128 updates × 512 × 2,048 tokens |
| Answer format | Span extraction head | Free generation |
| Labelled training data | Full SQuAD training set (87,599 questions) | 2,048 questions |
| Fine-tuning | 20 epochs, early stopping, LR {1e-4, 1e-5} | 1,024 steps (8 epochs), LR 5e-5 and 3e-4, no early stopping |
| Evaluation | SQuAD dev (10,570 questions) | 128 recorded validation questions |
| Random init F1 | 15.82 / 14.93 | 0.20–0.50 |
| Self-pretrained F1 | 63.01 / 67.23 | 0.28 / 0.63 (LoRA 1.03) |
| Off-the-shelf F1 | 75.96 / 81.89 | 69.06 |
| Share of the gap closed | 78.5% / 78.1% | −0.3% / 0.2% |

The paper's headline effect does not appear in this setting. Here, pretraining on the downstream text gave nothing
measurable for generative QA. General-domain pretraining at scale gave about half of the official model's result:
FineWeb-Edu, 2.6B tokens, 34.97 F1.

## Conclusions

1. **QA post-training on 2,048 examples does not create QA ability from scratch.**
   - A randomly initialized SmolLM2-135M memorizes the training answers (up to 92.9 train F1) or fails to fit
     them (LR 1e-3).
   - In every case it scores 0 exact matches on new questions.
   - All of the 69 F1 that the official model reaches after the same recipe comes from pretraining.
2. **Pretraining on SQuAD's own text, at the team's budget recipe, does not supply that ability.**
   - The self-pretrained model learns the language of SQuAD paragraphs: held-out LM loss falls from 11.26 to 6.07,
     and answer cross-entropy is lower.
   - Its learning dynamics change with LR.
   - But it does not learn to read a context and copy an answer from it. Its QA results are the same as random
     init at two learning rates and with LoRA.
3. **Generalization in this study comes from general-domain pretraining at billions of tokens.**
   - The FineWeb-Edu 2.6B base reaches 34.97 and the official base 69.06.
   - Along the recorded FineWeb-Edu budget curve, LoRA F1 first rises above zero at 268M processed tokens.
   - None of the 134M-token bases, from either corpus, reach that point.

## Scope

- One seed for each full-SFT arm, one pretraining run, one LoRA seed on the self-pretrained base, three on random init.
- The 128 validation questions were examined repeatedly while the study was designed.
- The 2,048 training questions are a resample (see Setup). All new arms use that same sample, and the official
  control is on it too.

## Files and reproduction

- [`report_snapshots.csv`](report_snapshots.csv): every snapshot of the seven new full-SFT arms.
- `report_figure.png`, `report_selfpretrain_lm.png`: figures 1 and 2.
- [`../self_pretraining/results/v1_squadpre134M/`](../self_pretraining/results/v1_squadpre134M/): files of the
  self-pretraining run.
  - Corpus metadata, pretraining history and LM evaluations.
  - LR 5e-5 full-SFT snapshots and per-question predictions.
  - LoRA predictions.
- **Google Drive:** all run outputs, including per-question predictions for every arm, are in
  `MyDrive/tiny_no_pretraining/rebuild/` under `full_sft/<arm>/`, `lora_zero/`, `lora_squadpre134M/` and
  `self_pretrain/squadpre134M/`.
- **Random-init arms, official control and zero-pretraining LoRA:**
  [`../no_pretraining/no_pretraining_colab.ipynb`](../no_pretraining/no_pretraining_colab.ipynb).
- **Self-pretraining, the LR 5e-5 arm and the self-pretrained LoRA:**
  [`../self_pretraining/self_pretraining_colab.ipynb`](../self_pretraining/self_pretraining_colab.ipynb).
- **The LR 3e-4 self-pretrained arm** was run with the same `run_full_sft` and checkpoint
  (`self_pretrain/squadpre134M/step128.pt`). To reproduce it, set `SFT_LR = 3e-4` in the self-pretraining
  notebook; pretraining and LoRA are skipped because their outputs exist.
