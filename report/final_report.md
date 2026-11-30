# Small Language Models for Extractive Question Answering Under a Compute Budget

## Abstract

We studied a compact generative question-answering (QA) system through training, context stress testing, and inference efficiency, and separately trained a tiny Transformer to examine the role of pretraining. On a fixed 900-question public SQuAD 1.1 development subset, a validation-selected Qwen3-0.6B LoRA adapter reached **78.44% exact match (EM)**, compared with **22.11%** for zero-shot Base and **24.44%** for a combined three-shot prompting condition. The adapter remained more accurate after irrelevant context was prepended and on exploratory DuoRC/DROP samples; a *smaller decline*, however, was not consistent across datasets. With the same adapter, KV caching increased throughput **26.6%** at a roughly **350 MiB** peak-memory cost. A separate 135M study showed that matched QA fine-tuning did not erase the effect of different pretrained starting points. Without pretraining, or with pretraining only on SQuAD text, the same fine-tuning produced no QA generalization (validation F1 ≤ 1.03). Our results support the usefulness of LoRA for this QA setting while keeping accuracy, robustness, and efficiency as distinct outcomes.

## Task, data, and evaluation

We generated short answers from passages and questions using the answerable SQuAD 1.1 portion of MRQA 2019. After article-level separation and duplicate filtering, we used 2,048 training, 256 validation, and 900 test questions. The test subset came from public development data, not the hidden SQuAD test set. All methods used Qwen3-0.6B with thinking disabled and greedy decoding. Normalized exact match (EM) measures exact reference agreement; token F1 gives partial credit for word overlap.

![A SQuAD example and the article-separated data split](figures/p1-data-card.png)

*Figure 1. Passage, question, reference answer, and the fixed data split.*

## Training: can a small model be adapted effectively?

### Baseline

Baseline used the unchanged model with a short-answer instruction and no demonstrations. Its predictions provide the reference for both adaptation methods.

### Prompting

Prompting explicitly requested the minimal answer span copied from the passage, prohibited explanations and prefixes, and required immediate stopping. It also added three fixed training examples. We supplied their answers, but withheld the target answer. Weights remained unchanged; this comparison measures the combined effect of instructions and examples.

### LoRA training

LoRA froze the base model and trained low-rank updates in attention and feed-forward projections: 5.05 million parameters, approximately 0.85% of the base parameter count. Rank 8 kept adaptation compact, alpha 16 scaled updates by alpha/rank = 2, and dropout 0.05 provided regularization; these settings were fixed, not searched. Loss covered reference-answer and end tokens only. Inference retained the Baseline prompt.

We jointly searched training exposure, update scale, and update frequency through the following grid:

| Search axis | Values |
|---|---|
| Budget (million tokens) | 0.12, 0.24, 0.47, 0.94 |
| Learning rate | 5e-5, 1e-4, 2e-4, 4e-4 |
| Batch size | 8, 16, 32 |

Budgets are checkpoint limits rounded up to 0.01 million tokens; 0.94 million corresponds to two epochs of non-padding input tokens, including prompts and answers. Four learning rates × three effective batch sizes produced 12 training trajectories, each evaluated at four budgets: **48 candidates**. The full search used **11.28 million training tokens**. At seed 17, validation F1 selected the checkpoint before final test evaluation.

![Answer loss and validation scores along the selected training trajectory](figures/p1-loss-figure.png)

*Figure 2. Answer negative log-likelihood and validation scores along the selected learning-rate/batch-size trajectory.*

![Validation F1 across budgets, learning rates, and batch sizes](figures/p1-budget-curves.png)

*Figure 3. Eight of twelve trajectories lost validation F1 from 0.47 to 0.94 million tokens: more training was not consistently better.*

![Validation F1 for all 48 search candidates](figures/p1-tensor-heatmap.png)

*Figure 4. The selected configuration used 0.94 million tokens, learning rate 4e-4, and batch size 8, reaching validation F1 86.22. A half-budget candidate reached 85.16, only 1.06 points lower.*

![Test EM and F1 for Baseline, Prompting, and LoRA](figures/p1-final-results.png)

*Figure 5. Final test results using the fixed 900-question subset.*

Prompting increased test F1 from **44.53 to 49.17**; LoRA reached **87.08 F1 and 78.44 EM**. LoRA's large gain is relative to the fixed model, not the isolated benefit of search. Compared with Baseline, mean generated length fell from 16.85 to 6.07 tokens, and zero-overlap predictions fell from 24.00% to 7.67%, showing shorter outputs and greater lexical agreement with the references. One seed and a finite grid do not establish a global optimum.

The selected checkpoint was published as `search_winner` for subsequent generalization and inference experiments. [Training records](../training/README.md) contain the reproducible workflow and predictions; subsequent sections report their own reruns.

## Generalization: does the gain survive changed context and datasets?

We compared original answer passages with the **same passages preceded by approximately 1,024 irrelevant tokens**. The same 900 SQuAD questions received two fixed distractor variants. Exploratory out-of-domain (OOD) pilots used 200 questions from distinct passages in each of DuoRC and DROP. We paired model changes on each question and bootstrapped SQuAD articles or OOD passages for 95% intervals. The new-adapter SQuAD run is retrospective; the OOD datasets were chosen after inspecting SQuAD, so these are exploratory results.

| Dataset | Base EM, original → stressed | LoRA EM, original → stressed | LoRA minus Base EM change, 95% interval |
|---|---:|---:|---:|
| SQuAD (900) | 22.67 → 13.78% | 78.44 → 72.67% | **+3.11 pp [−0.33, +6.33]** |
| DuoRC (200) | 7.00 → 0.75% | 47.50 → 40.50% | **−0.75 pp [−6.75, +5.25]** |
| DROP (200) | 10.00 → 7.50% | 38.00 → 27.75% | **−7.75 pp [−14.25, −1.25]** |

![Exact match before and after irrelevant preceding context on three QA datasets](../generalization/repro/figures/search_winner_absolute_em.png)

*Figure 6. Original and stressed EM. LoRA retains higher absolute accuracy in every dataset and condition; Base starts near the EM floor on DuoRC and DROP.*

Stressed scores average the two distractor seeds. To compare robustness rather than final accuracy, we subtract each model's original EM from its stressed EM and then compare those paired changes.

![Paired LoRA-minus-Base EM change with 95% cluster bootstrap intervals](../generalization/repro/figures/search_winner_paired_em_effects.png)

*Figure 7. Difference in EM changes, with 95% article- or passage-cluster bootstrap intervals. Positive values favor LoRA. The SQuAD and DuoRC intervals cross zero; the exploratory DROP interval is below zero.*

The SQuAD point estimate suggests a smaller LoRA EM drop, but its interval crosses zero; DuoRC is also inconclusive, and exploratory DROP points toward a larger LoRA drop. Base's low starting EM on the OOD samples limits how much it can decline. A fixed SQuAD example shows Base retaining the correct “1,000” within an overlong answer that fails strict EM, while another shows LoRA changing from the correct “3.55 inches” to “9.54 inches.” In a lexical audit of original-correct → stressed-wrong records, 129/218 Base and 36/160 LoRA losses retained a complete accepted-answer span; these are not manually verified semantic error categories. [Prediction-level data and analysis](../generalization/repro/README.md) support these results.

## Inference: can generation become faster without losing answer quality?

We benchmarked the validation-selected Qwen3-0.6B LoRA adapter (`search_winner`) on the same 900 SQuAD 1.1 test questions using an NVIDIA T4 in FP16. We timed three passes per cache or batch-size setting and one pass per decoding strategy.

### KV caching

With greedy decoding and batch size 4, KV caching raised throughput from **2.08 to 2.64 questions/s (+26.6%)**. Peak extra GPU memory increased from **160.57 to 510.73 MiB**, a rise of **350.17 MiB**. Both settings achieved **78.44% EM**, and **899 of 900** first-pass answers matched.

For four inputs padded to 800 tokens each, the FP16 KV cache estimate is

$$
M_{\mathrm{KV}} =
\frac{2 \times 4 \times 800 \times 28 \times 8 \times 128 \times 2}{2^{20}}
= 350\,\mathrm{MiB}.
$$

The factors count keys and values, batch size, padded tokens per input, layers, KV heads, head dimension, and bytes per FP16 value, respectively. The estimate is close to the measured increase.

![KV cache benchmark](../inference/results-KV%20cache/benchmark.png)

*Figure 8. Generation time, throughput, and memory with and without KV caching.*

### Batch size

With caching and greedy decoding, increasing batch size from 1 to 16 raised throughput from **1.22 to 5.45 questions/s (4.46×)**. Peak allocated GPU memory rose from **1,315 to 2,510 MiB**, and 95th-percentile batch latency rose from **1.88 to 4.90 s**. EM stayed at **78.44%** across all four batch sizes.

![Batch-size benchmark](../inference/results-batch%20size/batch_size_benchmark.png)

*Figure 9. Throughput and peak allocated GPU memory at batch sizes 1, 4, 8, and 16.*

### Decoding strategy

With caching and batch size 4, greedy decoding reached **78.44% EM / 87.19% F1**. Beam widths 2 and 4 took **2.44×** and **5.77×** as long and scored **75.11% EM / 85.70% F1** and **74.22% EM / 84.85% F1**, respectively. Beam search ranks candidates by length-adjusted model likelihood, which can favor longer answers that lose credit under EM and F1. Mean answer length rose from **5.03 tokens** with greedy decoding to **6.49** and **7.84** with beam widths 2 and 4, suggesting that extra text may partly explain the score drop.

![Decoding strategy benchmark](../inference/results-decoding%20strategy/decoding_strategy_benchmark.png)

*Figure 10. Total generation time, EM, and F1 for greedy decoding and beam search.*

[Benchmark CSVs and run settings](../inference/README.md) document the results.

## Tiny Transformer: what does pretraining contribute?

As a separate learning exercise, the team trained a 13.68M-parameter TinyStories Transformer and recorded a readable continuation. The controlled QA comparison then used self-pretrained and official SmolLM2-135M bases with matched architecture/tokenizer and the same downstream QA protocol. Across three paired LoRA seeds, mean validation F1 after LoRA was **30.25** for the self-pretrained base versus **64.49** for the official base. On one fixed pretraining trajectory, lower held-out language cross-entropy (**7.09 → 4.27**) coincided with higher post-LoRA validation F1 (**0.00 → 15.69**) as processed tokens rose from 67.1M to 1,073.7M. Matched full fine-tuning brought both bases near perfect training F1 (**99.87 / 99.95**) but left a large validation gap (**34.97 / 67.03**). The 128-question validation set was repeatedly examined and is not a sealed test. This component uses a different model and evaluation protocol; its absolute F1 values should not be pooled with Qwen3 scores. [Tiny-Transformer report and reproduction](../tiny_transformer/README.md) give the full settings.

**Zero-pretraining and self-pretraining.** Krishna et al. (ACL 2023) recover about 78% of the benefit of standard pretraining on SQuAD by pretraining a randomly initialized encoder only on the downstream text. We tested whether this holds for generative QA, with the same full fine-tuning (one seed per arm). From random initialization, the model memorized the 2,048 training questions (training F1 up to **92.88**) but reached only **0.20–0.50** validation F1 at four learning rates (1e-5 to 1e-3), with no exact match; LoRA gave 0.00–0.54. Pretraining only on SQuAD training text (3.84M tokens, 134M processed tokens) lowered held-out language loss (**11.26 → 6.07**) but left validation F1 at **0.28 / 0.63** (LR 5e-5 / 3e-4) and **1.03** after LoRA. That closes **0%** of the gap to the official base, which reaches **69.06** on the same rebuilt training sample. In this setting, QA generalization came only from general-domain pretraining at scale. [Zero- and self-pretraining report](../tiny_transformer/report/zero_and_self-pretraining_report.md).

## Limits, reproducibility, and conclusion

The Qwen3 training search has one LoRA seed; generalization tests two fixed distractor seeds and does not separate extra length from distractor content. OOD selection was exploratory. Inference timings depend on the T4, precision, and workload. The tiny-model pretraining trajectory has one base seed, and its QA validation set was not untouched. We therefore conclude that the selected LoRA checkpoint substantially improves *answer accuracy* in this tested QA setting and that caching/batching improve *measured throughput*; we do not claim universal robustness or cross-domain transfer of a smaller score decline. The updated generalization experiment was not a preregistered confirmation.

The [unified demo](../project_demo.ipynb) runs on CPU to display saved results; the [short GPU demo](../generalization/notebooks/generalization_presentation_demo.ipynb) generates a few new answers without retraining. Frozen manifests, adapter hashes, per-question predictions, result CSVs, and CPU verification commands are linked from the [repository README](../README.md). See the separate [contribution statement](contribution_statement.md) for the team roles and names.
