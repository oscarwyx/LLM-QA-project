# Training: Baseline, Prompting, and LoRA

[notebooks/experiment.ipynb](notebooks/experiment.ipynb) runs the complete experiment in four sections. Running it generates new predictions and trains new adapters; saved results are available separately in `records/`.

| Stage | Procedure |
|---|---|
| Data preparation | Rebuild MRQA SQuAD 1.1 from public sources, isolate articles, remove exact and near duplicates, and select 2,048 training, 256 validation, and 900 test questions. Verify data and prompt hashes. |
| Baseline | Evaluate Qwen3-0.6B with the original instruction on all three splits; keep weights fixed. |
| Prompting | Evaluate the same model with a short-answer instruction and three training examples; keep weights fixed. |
| LoRA training | Train 12 runs, score 48 checkpoints on validation, select one, evaluate it on train/test, and export its adapter. |

Training updates adapter parameters. Evaluation only generates answers and computes scores. EM measures normalized exact matches; token F1 measures word overlap with reference answers. Both are reported on a 0–100 scale.

## Run the full experiment

**Colab:** [Open the notebook](https://colab.research.google.com/github/oscarwyx/LLM-QA-project/blob/main/training/notebooks/experiment.ipynb), select a GPU runtime, and run cells in order. The first cell obtains the code and installs dependencies while preserving CUDA PyTorch. If a restart is required, restart and set `INSTALL_DEPS=False`. For long runs, mount Drive and set `OUTPUT_ROOT` there.

**Local:** use Python 3.12 and [CUDA-enabled PyTorch](https://pytorch.org/get-started/locally/). The original run used PyTorch 2.7.1+cu128 and Transformers 4.53.3. From the repository root:

```bash
python -m pip install -r training/requirements.txt
python -m pip install notebook
jupyter notebook training/notebooks/experiment.ipynb
```

Alternatively, run the same pipeline from the command line:

```bash
cd training
python -m pip install -e .
python -m genqa run
```

Each run creates `training/runs/joint_<timestamp>/` with data, predictions, logs, search records, metrics, plots, and `best_adapter.zip`. It does not reuse old scores or overwrite `published/`. Interrupted runs remain incomplete; optimizer-state resume is not supported. Set `QA_MODEL_DIR` or `QA_RAW_DIR` to reuse local model/data caches.

To redraw a completed run's plots from `training/`:

```bash
python -m genqa report --run-dir runs/joint_<timestamp>
```

## Search configuration and budget

The base model is `Qwen/Qwen3-0.6B`, revision `c1899de289a04d12100db370d81485cdf75e47ca`. See [configs/joint_search.json](configs/joint_search.json) and [src/genqa/hpo.py](src/genqa/hpo.py).

| Setting | Values |
|---|---|
| Learning rate | `5e-5`, `1e-4`, `2e-4`, `4e-4` |
| Effective batch size | `8`, `16`, `32`; micro batch `4` |
| Budget checkpoints | `1/8`, `1/4`, `1/2`, `1` of the two-epoch run |
| Actual input tokens | `111,058`, `227,916`, `469,940`, `939,880` |
| Fixed LoRA settings | rank `8`, alpha `16`, dropout `0.05`, seed `17` |
| Learning-rate schedule | 10% token-based warmup, then cosine decay over the full two-epoch horizon |

Four learning rates × three batch sizes give **12 independently initialized runs**. Each saves four checkpoints, giving **48 validation candidates**. Smaller budgets are intermediate checkpoints, not independently scheduled runs.

The complete search uses **11,278,560 training input tokens**; each full run uses **939,880**. This counts non-padding prompt, answer, and EOS tokens, including repeated examples. Evaluation, padding, and recomputation are excluded.

Select by validation F1, then EM, lower token cost, and shorter training time. Save the selection before testing. This single-seed grid identifies the best tested setting, not a global optimum; reruns may produce different scores or selections.

## Saved results

Source run: `20261126T223810_168521Z`. The winner used 939,880 tokens, learning rate `4e-4`, effective batch `8`, and seed `17`, with 512 optimizer steps. Validation EM/F1: **74.22 / 86.22**.

| Method | Test EM (%) | Test F1 (%) |
|---|---:|---:|
| Baseline | 22.11 | 44.53 |
| Prompting | 24.44 | 49.17 |
| LoRA | 78.44 | 87.08 |

![Test results by method](records/method_comparison.png)

![Validation results across budgets, learning rates, and batch sizes](records/search_curves.png)

[Result summary](records/joint_search_20261126.json) · [Raw evidence archive](records/joint_search_20261126_evidence.zip)

The archive contains predictions, checkpoint scores, training logs, and selection records, not all checkpoint weights. Historical machine paths are provenance, not runtime dependencies. The original run did not measure the winner's training-set generation EM/F1; reruns add that diagnostic. Notebook outputs are empty until execution.

## Use the selected adapter without training

After installing dependencies, run this from the repository root:

```python
from pathlib import Path
import sys

training = Path("training").resolve()
sys.path.insert(0, str(training / "src"))
from genqa.pretrained import load_published_model

bundle = load_published_model(training, published_dir="published/search_winner")
print(bundle["artifact_id"])  # Expected prefix: search_winner:73096602099a
model, tokenizer = bundle["model"], bundle["tokenizer"]
```

This loads the base model and selected adapter for inference or generalization. To re-evaluate its test set without training:

```bash
cd training
python -m pip install -e .
python -m genqa pretrained --published-dir published/search_winner --split test
```

## Published files and compatibility

Current experiments use the notebook or `python -m genqa run`; current saved results are in `records/`. New runs write only to `runs/`.

Keep published weights, manifests, data, and reference records unchanged. Existing loaders verify file hashes, and downstream code also reads files under `published/seed17_epoch2/reference/`. These older records are compatibility dependencies, not the joint-search results. Raw experimental data and archived logs retain their original contents.
