# Generalization with the search-winner adapter

**Question.** Does SQuAD LoRA fine-tuning increase answer accuracy under irrelevant preceding context, and does a smaller score decline extend to other QA datasets?

The [900-question SQuAD run](repro/notebooks/search_winner_900_prepend.ipynb) and exploratory [MRQA OOD pilot](repro/notebooks/search_winner_ood_mrqa_pilot.ipynb) use the validation-selected `search_winner` adapter and the same frozen Qwen3-0.6B base model and zero-shot prompt. Each question is evaluated with its original answer-bearing passage and with about 1,024 irrelevant tokens placed before that same passage, using two fixed distractor seeds. No input was truncated. The OOD datasets were chosen after seeing SQuAD results.

| Dataset | Original Base / LoRA EM | +1,024 Base / LoRA EM, two-seed mean | LoRA-minus-Base EM change (95% paired CI) |
|---|---:|---:|---:|
| SQuAD (900; 45 articles) | 22.67 / 78.44 | 13.78 / 72.67 | +3.11 pp [−0.33, +6.33] |
| DuoRC (200 passages) | 7.00 / 47.50 | 0.75 / 40.50 | −0.75 pp [−6.75, +5.25] |
| DROP (200 passages) | 10.00 / 38.00 | 7.50 / 27.75 | −7.75 pp [−14.25, −1.25] |

LoRA has higher **absolute** EM in every displayed condition. The smaller-drop contrast is uncertain on SQuAD and DuoRC and points the other way on exploratory DROP. Base's low OOD starting scores limit how far it can fall. The study uses one LoRA training seed and two fixed distractor seeds; it does not establish general robustness to all irrelevant text.

- [Short report section](report/search_winner_generalization_section.md) ([LaTeX](report/search_winner_generalization_section.tex)) and [final team report](../report/final_report.md).
- [Absolute EM plot](repro/figures/search_winner_absolute_em.svg), [paired-change plot](repro/figures/search_winner_paired_em_effects.svg), and [CPU reproduction package](repro/README.md).
- [Presentation notebook](notebooks/generalization_presentation_demo.ipynb), [runbook](presentation/demo_runbook.md), and [three-slide source](presentation/overleaf/main.tex).
- Completed [SQuAD Drive run](https://drive.google.com/drive/folders/1x2IqczE5hp2xPJZBVXmxQ1gsSxN-bG9S) and [OOD Drive run](https://drive.google.com/drive/folders/1E0ulL86XZHjcve-cRv6vXSaSnXrS9DY4).

The earlier-adapter study is stored outside the current repository tree in the [Drive legacy archive](https://drive.google.com/file/d/11nGLj3ImM4Mi6KlsUEunW8AyoYBLN60g/view?usp=drivesdk).
