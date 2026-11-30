# Start here: final project submission

This ZIP contains the complete `LLM-QA-project` repository snapshot without Git history. It is organized as one folder so relative notebook paths work after extraction.

## Open these first

1. `project_demo.ipynb` — unified CPU notebook covering data/training, generalization, inference, and the separate Tiny Transformer study. Open it from the extracted `LLM-QA-project` folder and select **Run All**. It reads saved records and verifies the published adapter; it does not rerun training or the full GPU benchmarks.
2. `report/final_report.md` — short research report with results, representative errors, and limitations.
3. `report/contribution_statement.md` — named contributions.
4. `README.md` — component map and links to the underlying experiment notebooks, configurations, figures, and predictions.

The current Qwen3 adapter is included at `training/published/search_winner/adapter/`; its weight SHA-256 is `73096602099a143c4890e6e8ed2a3a483feb916974255c3726baaf4d98cf3e4b`. The pinned Qwen3-0.6B base weights are not copied into the ZIP (roughly 1.5 GB); the optional live GPU demos download them at the recorded revision. The unified CPU demo needs no model download.

## Reproduce saved-result checks from the extracted folder

```bash
cd LLM-QA-project
cd training && PYTHONPATH=src python -m genqa pretrained --verify-only
cd ..
python generalization/repro/scripts/verify_search_winner_results.py
python generalization/repro/scripts/analyze_search_winner_em_losses.py
python tiny_transformer/repro/reproduce.py
```

The final report and presentation use the validation-selected `search_winner` adapter for all Qwen3 results. Historical training artifacts remain in `training/` for provenance; earlier-adapter generalization results are archived separately in Google Drive and are not part of this ZIP.
