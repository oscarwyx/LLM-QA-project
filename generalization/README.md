# Generalization

**Exploratory OOD pilot (pending):** [This Colab notebook](repro/notebooks/search_winner_ood_mrqa_pilot.ipynb) tests the new adapter against the same base model on 200 distinct passages each from the official MRQA DuoRC and DROP out-of-domain development sets. It evaluates both original accuracy and a +1,024-token preceding-context perturbation with two fixed seeds, saving results separately by dataset. The pilot was designed after viewing the SQuAD results, and no OOD scores are claimed until it is run.

**New checkpoint rerun (pending):** The training team has published the validation-selected `search_winner` LoRA adapter. The frozen base revision, zero-shot prompt, and 900-question test list are unchanged. Run [the separate 900-question Colab notebook](repro/notebooks/search_winner_900_prepend.ipynb) to repeat the original-versus-1,024-prepended-token comparison with the new adapter. It writes to `MyDrive/LLM-project/generalization_search_winner_900_prepend/`, keeps completed conditions after a disconnect, and does not train. No new robustness result is claimed until that run finishes. The results below remain tied to the original adapter.

This part evaluates the published seed-17, epoch-2 LoRA checkpoint against its Qwen3-0.6B base model when irrelevant context is placed before the answer-bearing SQuAD 1.1 passage. The 90-question initial study and remaining 810-question validation are separate analyses. The original prediction of an 8-point LoRA EM decline was not met in the initial study. In the 810-question validation, LoRA lost 3.40 fewer EM points than the base model (95% article-cluster bootstrap CI +0.93 to +5.80). The questions come from the same 45 articles, so this is not cross-domain transfer.

- [`notebooks/generalization_length.ipynb`](notebooks/generalization_length.ipynb): initial 90-question experiment.
- [`notebooks/generalization_810_prepend.ipynb`](notebooks/generalization_810_prepend.ipynb): 810-question validation.
- [`notebooks/generalization_presentation_demo.ipynb`](notebooks/generalization_presentation_demo.ipynb): short Colab demo that shows saved results and runs four live answers.
- [`repro/`](repro/README.md): prediction-level data, CPU statistics, figures, checksums, and inference notebooks. From `repro/`, run `python reproduce.py` to recompute the reported statistics.
- [`report/generalization_final_section.md`](report/generalization_final_section.md): final English report section.
- [`presentation/`](presentation/demo_runbook.md): demo runbook and Overleaf source with both result figures.

The adapter and fixed 900-question test set live in [`../training/published/seed17_epoch2/`](../training/published/seed17_epoch2/). The experiment notebooks pin the original training repository commit; they do not retrain the model. The demo notebook pins the combined repository's reorganized source commit and does not regenerate the full validation set.
