# search_winner_ood_pilot

Frozen search-winner experiment output from [Google Drive](https://drive.google.com/drive/folders/1E0ulL86XZHjcve-cRv6vXSaSnXrS9DY4). `manifest.json` records the adapter identity, exact question IDs and experiment design. `all_predictions.csv.gz` is the unmodified Drive `all_predictions.csv` compressed with gzip mtime 0; its **uncompressed SHA-256** is `8c10f4b7467c052482081644294dc87a95e59237b5dd2c64d751656163a1800a`. It contains 2,400 scored model/condition predictions on 200 per OOD dataset questions. `condition_summary.csv`, `paired_effects.csv`, and `report.md` are copied from the same completed Drive run.

Run `python generalization/repro/scripts/verify_search_winner_results.py` from the repository root to recompute and compare all summary scores and paired bootstrap intervals from the prediction records. The inference notebook is in `generalization/repro/notebooks/`. No training is performed by the verification script.
