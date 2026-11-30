# Published adapters

Use `search_winner` for the current joint-search adapter. Follow the [loading example](../README.md#use-the-selected-adapter-without-training) in the training README; no training is required.

`seed17_epoch2` is the earlier publication from run `20261115T182055_377596Z`. It supplies shared data and prompt files required by the current loader. Its historical scores are not the current search results.

| Directory | Contents |
|---|---|
| `search_winner/adapter/` | Selected LoRA weights and configuration |
| `search_winner/manifest.json` | Selection, model revision, and checksums |
| `seed17_epoch2/data/` | Fixed training, validation, and test data |
| `seed17_epoch2/configs/` | Original prompt configurations |
| `seed17_epoch2/reference/` | Earlier results and source logs |

The first model load downloads the pinned Qwen3-0.6B base model unless cached. Re-evaluation writes a new `runs/pretrained_*` directory. It does not retrain or overwrite this publication.

## Archived notes in English

The loader verifies original files byte for byte, including the older README and logs. Those files and the evidence ZIP retain their original text. Source passages may also contain Chinese words; translating them would change the experiment data. The original notes mean:

- Splits were rebuilt from public sources without reusing earlier predictions or scores. Earlier scores do not evaluate the rebuilt test set.
- The project test set comes from public development data, not the official hidden test set. Base-model pretraining exposure is unknown.
- Lexical deduplication cannot exclude every paraphrase. `test.full` is the cleaned candidate pool, not a fresh unused holdout.
- Fixed data, model revision, seeds, and deterministic operations improve reproducibility. Different hardware or library versions may still give different results.
- `PYTHONHASHSEED` records process-start configuration; setting it later cannot change the current process's hash seed.
- SDPA flags permit backends; actual selection depends on hardware, dtype, tensor shape, and PyTorch.
- Paths containing `<source_project>` document provenance only and are not loading dependencies.

All adapter bytes, manifests, shared data, and existing paths are unchanged.
