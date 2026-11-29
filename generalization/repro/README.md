# Reproduce the search-winner generalization results

The current adapter SHA-256 is `73096602099a143c4890e6e8ed2a3a483feb916974255c3726baaf4d98cf3e4b`. The [SQuAD archive](data/search_winner_squad_900/README.md) contains 5,400 scored model/condition records on 900 fixed questions. The exploratory [OOD archive](data/search_winner_ood_pilot/README.md) contains 2,400 records across 200 distinct passages each in DuoRC and DROP. Each archive has a frozen manifest, compressed per-question predictions, condition summaries, and paired effects. The [combined tables](data/search_winner_combined/README.md) supply the two current figures.

From the repository root, run:

```bash
python generalization/repro/scripts/verify_search_winner_results.py
python generalization/repro/scripts/analyze_search_winner_em_losses.py
python generalization/repro/scripts/plot_search_winner_combined.py
```

The verifier recomputes EM/F1, the three LoRA-minus-Base paired contrasts, and their article/passage bootstrap intervals from saved predictions. The error audit partitions original-correct → stressed-wrong SQuAD records by whether a full accepted answer span remains in the response. The plotter regenerates the two figures. These CPU analyses do not load the model or retrain it. To rerun model inference, use [`notebooks/search_winner_900_prepend.ipynb`](notebooks/search_winner_900_prepend.ipynb) and [`notebooks/search_winner_ood_mrqa_pilot.ipynb`](notebooks/search_winner_ood_mrqa_pilot.ipynb) on a GPU with a new output directory.

The full [SQuAD source run](https://drive.google.com/drive/folders/1x2IqczE5hp2xPJZBVXmxQ1gsSxN-bG9S) and [OOD source run](https://drive.google.com/drive/folders/1E0ulL86XZHjcve-cRv6vXSaSnXrS9DY4) remain in Drive. Earlier-adapter notebooks, figures, code, and result records are in the [legacy Drive ZIP](https://drive.google.com/file/d/11nGLj3ImM4Mi6KlsUEunW8AyoYBLN60g/view?usp=drivesdk), with an included SHA-256 manifest; the original [90-question](https://drive.google.com/drive/folders/1QIU5KoyjxHKErXKyChWdzL4m9nVHRlSZ) and [810-question](https://drive.google.com/drive/folders/1rtyW2oJjBtCQrDQV7I0hzVf9ltEFXS5E) GPU runs also remain in Drive. They are not part of the current results.
