# Tiny Transformer: original training code

The team uses **one repository with separate component directories**. `project_demo.ipynb`
is the common presentation. This folder collects our original training implementations
and configurations; it is separate from the team's Qwen3 implementation in `../../training/`.

## Where to read the implementation

| Presentation question | Original implementation | Configuration |
|---|---|---|
| **4.1 Basic language ability** | [Story training](story/qa_story_language_iteration.py), [final depth-16 run](story/recorded_depth16_experiment.py); original model in [initial pipeline](story/initial_pipeline.py) | [Story configuration](configs/story_final.json) |
| **4.2 Identical LoRA, different bases** | [`lora`, `batch`, `sum_loss`, `evaluate` in the shared control](smol135/qa_smol135_control.py); [merge verification](smol135/qa_smol135_eval_recovery.py) | [Self LoRA](configs/self_lora_protocol.json), [official LoRA](configs/official_lora_protocol.json), [model architecture](configs/smol135_model.json) |
| **4.3 Pretraining factors** | [Initial pretraining](smol135/qa_smol135_nersc_train.py), [budget trajectory](smol135/qa_smol135_budget_run.py), [continuations](smol135/qa_smol135_night_train.py), [early factor screens](factor_screens/) | [Budget plan](configs/token_budget_plan.json), [extended pretraining](configs/extended_pretraining_plan.json); other continuation and early-screen configurations are in `configs/` |
| **4.4 Approximation, optimization or generalization** | [`run`, `ce` and `descent_probe` in the full-SFT implementation](smol135/qa_smol135_fullsft_diagnostic.py) | [Full-SFT plan](configs/full_sft_plan.json) |

`story/inspect_checkpoint.ipynb` is the original Colab **inference** notebook. It accepts
the saved checkpoint ZIP and generates continuations; it is not a training notebook.
`shared/genqa/` pins the team-derived defaults and answer scoring used by the main
135M experiments. Their source attribution is retained below.

## What runs immediately

From the repository root, verify this source archive without importing models:

```bash
python tiny_transformer/training/check_sources.py
```

To reproduce the presentation from recorded results on CPU:

```bash
python -m pip install -r tiny_transformer/repro/requirements-analysis.txt
python tiny_transformer/repro/reproduce.py
```

## Original training runtime and inputs

These are **original research scripts**, copied without algorithm or path changes.
They are organized for inspection and reconstruction of the original runs, not a new
one-command training package. This packaging task did not rerun GPU training.

- **Story experiments:** Colab GPU, the original 4,000-token tokenizer, TinyStories data,
  and the preceding model/optimizer state. The `qa_story_*.py` files were executed in
  an existing notebook namespace. They depend on objects such as `story_model`,
  `story_train`, `tokenizer`, `BASE`, `GPT`, and `story_snapshot`; some initialization
  steps were interactive. Opening these files does not reconstruct that state.
  The progression was initial story training, continuation, eight-layer capacity growth,
  corpus expansion, consolidation, and sixteen-layer growth. These were exploratory
  stages, not a controlled single-factor sequence. The initial pipeline's default smoke
  configuration is not the configuration that produced the final story example.
- **Main 135M experiments:** NERSC Linux/CUDA, four-GPU DDP for pretraining and one GPU
  per downstream seed. The original bundle specified Transformers 4.57.3, PEFT 0.18.0,
  Tokenizers 0.22.1 and PyArrow 21.0.0, with a compatible CUDA PyTorch installation.
  The implementations use FP32 master weights, BF16 autocast where supported, and
  IEEE FP32 for the adapter-merge check (threshold 0.002).
- **Required external assets:** the pinned official model/tokenizer snapshot, self-model
  checkpoints and optimizer states, prepared token arrays, and the original QA split.
  Model weights and corpora are not included here. The main official model revision is
  `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`. Model config and recorded input hashes
  are retained in `configs/` and the packaged result records.
- **Paths:** the 135M scripts derive `ROOT` from their historical `scripts/` location;
  the source index records every original workspace-relative path. Restore that layout
  in a separate run workspace, or explicitly adapt `ROOT`, `MODEL`, `OUT`, `E`, and
  the original corpus/checkpoint paths before execution. Put the shared `genqa` package
  on the Python import path. Merely running files from this reorganized folder does
  not supply their inputs or fix historical paths. Keep original results unchanged.
- **Early screens:** `factor_screens/corpus_and_learning_rate.py` accepts `--base`,
  `--corpus`, `--out`, `--stages`, `--sources`, `--lr`, and `--qa-seeds`. Its base bundle
  requires `tiny68m.pt`, tokenizer/data files, `tiny_architecture.py`, and `run_matched.py`.
  This uses an earlier QA protocol, not the final 135M comparison. The capacity/data
  script also reads the original initial-pipeline source by its historical path.

For a complete training entry point already provided by another teammate, see
[`../../training/notebooks/experiment.ipynb`](../../training/notebooks/experiment.ipynb)
and its [runtime guide](../../training/README.md). It trains **Qwen3**, not our model.

## Configuration and evidence provenance

All files in `source_index.json` are exact copies, with original paths, roles, byte counts
and SHA-256 hashes. The source checker verifies these without executing their code.
The historical `../source_snapshot/` remains unchanged. The reorganized archive fills
in pretraining, continuation and early-screen implementations missing from that older
presentation snapshot.

Original plans are kept intact, including earlier intentions and hardware paths.
For example, the budget plan specified three pretraining seeds, but the displayed complete
six-checkpoint trajectory uses **one** pretraining seed with three LoRA seeds. A plan is
not proof that all its runs completed. The displayed measurements and completed-run
records remain in [`../results/`](../results/) and [`../repro/raw/`](../repro/raw/).
None of the presentation measurements were changed during source packaging.

The shared `genqa` files derive from the team's training repository
[`sunweiyi2026-ship-it/LLM-project`](https://github.com/sunweiyi2026-ship-it/LLM-project).
Their exact bytes are preserved separately from the current unified Qwen3 training
package. We do not claim this shared work as an independently implemented training engine.
