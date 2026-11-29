# Generalization demo runbook — search-winner checkpoint

Open [the Colab notebook](https://colab.research.google.com/github/oscarwyx/LLM-generalization/blob/main/generalization/notebooks/generalization_presentation_demo.ipynb), choose **Runtime → Change runtime type → GPU**, and run cells 1–3 before the presentation. The first setup may download the pinned Qwen3-0.6B base model (~1.5 GB). The validation-selected `search_winner` LoRA adapter is already in GitHub. Keep the runtime connected after loading.

During the talk, use the two figures in cell 2:

1. **Absolute EM:** LoRA is more accurate on the 900-question SQuAD rerun and the exploratory 200-passage DuoRC and DROP samples, before and after irrelevant context is prepended.
2. **Paired EM decline:** the new SQuAD checkpoint's LoRA-minus-Base change is +3.11 pp (95% article-cluster CI −0.33 to +6.33), so the interval includes zero. DuoRC is −0.75 pp (−6.75 to +5.25) and DROP is −7.75 pp (−14.25 to −1.25), both exploratory. Base starts at only 7%/10% EM on the OOD samples, which limits drop comparisons.

Run cell 4 for a fixed SQuAD example: four short answers (Base/LoRA × original/+1,024 preceding tokens). Cell 5 is an optional LoRA counterexample and is disabled by default. A single example illustrates behavior; it is not the aggregate estimate. Live answers may vary slightly across GPUs or dependency builds. Cell 2 and the archived figures work without a GPU.

The demo does not train, mount Drive, or rerun the 7,800 archived generations. It pins repository commit `a1fec1bb55d855f4b74240b332bb33ae33d9060c`, verifies the `search_winner` adapter, and reads the archived aggregates and fixed live inputs. The original seed-17 epoch-2 adapter, its 90/810 study, and inference teammate's historical benchmarks remain separately identified in the repository.
