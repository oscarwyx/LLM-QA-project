# search_winner_squad_900

Frozen search-winner SQuAD output from [Google Drive](https://drive.google.com/drive/folders/1x2IqczE5hp2xPJZBVXmxQ1gsSxN-bG9S). `manifest.json` records the adapter identity, all 900 question IDs and the experiment design. The [full original 46 MB per-question file](https://drive.google.com/file/d/1ybdVOKx9a5x47Y25ZpvI-JO0S-s5FlV1/view) remains in Drive; its SHA-256 is `9c515e18cd0fc81ab50f990d17a1ab35ccb409307d8aaf9431f6be72460f8c8c`.

The repository's `all_predictions.csv.gz` is a **lossless row subset** of the full CSV: all 5,400 model/condition predictions and the fields needed to recompute every summary and paired bootstrap interval (`id`, article, condition, method, question, answers, prediction, EM/F1, and truncation status). Repeated full contexts and timing fields are omitted to keep GitHub small. `demo_cases.csv.gz` preserves exact inputs, answers, and recorded predictions for two fixed live examples. `condition_summary.csv`, `paired_effects.csv`, and `report.md` are copied from the same completed Drive run.

Run `python generalization/repro/scripts/verify_search_winner_results.py` from the repository root to recompute all summary scores and paired intervals without a GPU. The inference notebook is in `generalization/repro/notebooks/`.
