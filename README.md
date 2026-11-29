# LLM course project: Qwen3 QA and pretraining experiments

This repository brings together four project parts. All four contain completed work, including the separate tiny-Transformer and SmolLM2 pretraining study. The training source history and the inference teammate's source history are preserved in Git.

| Part | Contents | Start here |
|---|---|---|
| **Training** | Qwen3-0.6B baseline, prompting, LoRA training, fixed 900-question test set, and the published search-winner adapter (with the original epoch-2 release retained) | [training/README.md](training/README.md) |
| **Generalization** | New search-winner SQuAD/OOD experiments, archived original 90/810 results, analysis code, figures, and live demo | [generalization/README.md](generalization/README.md) |
| **Inference** | Teammate's KV-cache, batch-size, and decoding benchmarks with saved results | [inference/README.md](inference/README.md) and [integration notes](inference/INTEGRATION.md) |
| **Tiny Transformer** | Story pretraining, matched LoRA, token-budget and full-SFT diagnostics | [tiny_transformer/README.md](tiny_transformer/README.md) |

## Checkpoint and quick demo

Open the [unified Colab project demo](https://colab.research.google.com/github/oscarwyx/LLM-generalization/blob/main/project_demo.ipynb) for training, generalization, inference, and the four-question pretraining section in one notebook. It reads saved results and runs on a CPU runtime. The separate generalization notebook below provides optional live GPU inference.

The current [search-winner LoRA adapter](training/published/search_winner/adapter/) is included as ordinary Git files; the [original epoch-2 adapter](training/published/seed17_epoch2/adapter/) remains archived. The fixed Qwen3-0.6B base model (about 1.5 GB) downloads on first GPU inference. Its revision and the current adapter are pinned in the [search-winner manifest](training/published/search_winner/manifest.json).

To verify the checkpoint without a GPU or download:

```bash
cd training
PYTHONPATH=src python -m genqa pretrained --verify-only
```

To verify the new-checkpoint generalization statistics without inference:

```bash
python generalization/repro/scripts/verify_search_winner_results.py
python generalization/repro/scripts/plot_search_winner_combined.py
```

The original checkpoint's 90/810 statistics remain reproducible with `python generalization/repro/reproduce.py`.

For a short live presentation, use the [Colab generalization demo](https://colab.research.google.com/github/oscarwyx/LLM-generalization/blob/main/generalization/notebooks/generalization_presentation_demo.ipynb) and its [runbook](generalization/presentation/demo_runbook.md). Run setup and model loading before the talk; the live cell generates only four example answers. The saved inference benchmark figures can be displayed without rerunning the full benchmark.

## Key findings

The validation-selected `search_winner` LoRA adapter reached **78.44% EM** and **87.08% F1** in the published training test run on the fixed 900 SQuAD questions. In the new 900-question generalization rerun, its EM decline under 1,024 prepended irrelevant tokens was **3.11 points smaller** than the Base model's, but the 95% paired article-cluster interval **−0.33 to +6.33** includes zero. Exploratory MRQA OOD pilots on 200 distinct passages each found higher absolute LoRA EM on DuoRC and DROP before and after the perturbation, but no consistent smaller decline. Base starts at 7% and 10% EM on those OOD samples, creating a floor effect. [Full prediction records and verification](generalization/repro/README.md) are archived. The older epoch-2 adapter's 90/810 results remain separate.

The inference teammate's historical benchmarks used the original epoch-2 adapter. They measured a KV-cache throughput increase from **2.06 to 2.51 questions/s** (about 22%), a batch-size 1-to-16 increase from **1.27 to 5.70 questions/s**, and lower EM/F1 with beam widths 2 and 4 than with greedy decoding in that run. See the saved CSVs and provenance notes in [`inference/`](inference/).

The pretraining component compares self-pretrained and official SmolLM2-135M bases: matched LoRA yields **30.25 vs 64.49 validation F1**, while eight epochs of matched full SFT yield **99.87 vs 99.95 training F1** but **34.97 vs 67.03 validation F1**. Its six-checkpoint trajectory also shows improving downstream QA with more processed pretraining tokens. This uses a separate 128-question historical validation set; do not compare these absolute scores directly with the Qwen3 900-question results. See the [four-cell presentation](tiny_transformer/notebooks/pretraining_qa_4cells.ipynb) and [report](tiny_transformer/report/pretraining_final_section.md).

To reproduce its saved figures on CPU without training:

```bash
python -m pip install -r tiny_transformer/repro/requirements-analysis.txt
python tiny_transformer/repro/reproduce.py
```

The Tiny Transformer original training implementations and configurations are organized in [tiny_transformer/training/](tiny_transformer/training/README.md), with a code map for the four presentation questions.

## Sources and reproducibility

- [Training source](https://github.com/sunweiyi2026-ship-it/LLM-project) at commit `2359fd5d9ea34bb9d1845fe1a6732d657343361f`.
- [Inference source](https://github.com/ZZZeet/qwen3-inference-experiments) at commit `6560a4ef24d00c240d69754dc333c8b4f1745ce2`.
- [New and original generalization prediction bundles](generalization/repro/README.md), including frozen manifests and CPU verification.
- [New-checkpoint generalization report section](generalization/report/search_winner_generalization_section.md); [original checkpoint report](generalization/report/generalization_final_section.md).

Run each component from its own directory as described in its README. The component result sets retain their original configurations and raw measurements.
