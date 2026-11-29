# Search-winner aggregate evidence for figures

These four CSV files were copied from the completed Google Drive runs without numerical edits. They contain aggregate scores and paired bootstrap effects. Compressed individual predictions and manifests are archived in the sibling `search_winner_squad_900/` and `search_winner_ood_pilot/` directories; the Drive originals are linked below.

| Local file | Drive source |
| --- | --- |
| `squad_condition_summary.csv` | [condition_summary.csv](https://drive.google.com/file/d/1rkcf_QfJl6NSO7n9OyUQFkTh8MSEmhyD/view) |
| `squad_paired_effects.csv` | [paired_effects.csv](https://drive.google.com/file/d/1H493cmWIjZsCQtxMxlcbQHYp4ucpotrQ/view) |
| `ood_condition_summary.csv` | [condition_summary.csv](https://drive.google.com/file/d/1D7NHIrc961nwyXsD-_eZE5aiAXzF403U/view) |
| `ood_paired_effects.csv` | [paired_effects.csv](https://drive.google.com/file/d/1iHQe_RbWF4-4rk25r0IHUUDksU9-nQnu/view) |

SQuAD uses the new `search_winner` adapter on all 900 fixed questions. OOD uses the same adapter on 200 distinct passages per dataset. Each stressed score averages the two fixed distractor seeds. Run `python generalization/repro/scripts/plot_search_winner_combined.py` from the repository root to regenerate the PNG and SVG figures. The older figures in this repository belong to the original `seed17_epoch2` adapter and must not be relabeled as new-checkpoint results.
