# Small language models for question answering

This course project studies a compact generative QA system under a compute budget: **train it, test whether its answers hold up, and make inference more efficient**. A separate tiny-Transformer study examines what pretraining contributes. The Qwen3 training, generalization, and inference results below use the same validation-selected `search_winner` LoRA adapter; its weight SHA-256 is `73096602099a143c4890e6e8ed2a3a483feb916974255c3726baaf4d98cf3e4b`.

| Part | Main result | Details |
|---|---|---|
| Training | Zero-shot Base **22.11% EM**, three-shot prompting **24.44%**, selected LoRA **78.44%** on 900 SQuAD questions | [Training guide](training/README.md) |
| Generalization | LoRA stays more accurate under added context, but a smaller EM decline is **not consistent** across SQuAD, DuoRC, and DROP | [Generalization guide](generalization/README.md) |
| Inference | KV caching increases throughput **2.08 → 2.64 questions/s**; batch size 1 → 16 increases it **1.22 → 5.45**; greedy has the best EM/F1 of the tested decoders | [Inference guide](inference/README.md) |
| Tiny Transformer | A separate 135M comparison links pretraining to downstream QA and shows a large validation gap after matched full fine-tuning | [Tiny-Transformer guide](tiny_transformer/README.md) |

## Final submission

- [Start-here guide for the single ZIP hand-in](SUBMISSION_README.md).
- [Short research report](report/final_report.md) and [contribution statement](report/contribution_statement.md) with team roles and names.
- [Unified CPU Colab demo](https://colab.research.google.com/github/oscarwyx/LLM-QA-project/blob/main/project_demo.ipynb): displays and checks saved results across all four parts. It does not rerun training or the full GPU benchmarks.
- [Short live generalization demo](https://colab.research.google.com/github/oscarwyx/LLM-QA-project/blob/main/generalization/notebooks/generalization_presentation_demo.ipynb): optional GPU generation of four answers from the current adapter. Run setup and model loading before speaking.
- [Three generalization slides and speaker notes](generalization/presentation/overleaf/main.tex) and [notes](generalization/presentation/overleaf/speaker_notes.md).

The Qwen3 evaluation uses a fixed **900-question public SQuAD development subset from 45 articles**; it is not the hidden SQuAD test set. The exploratory OOD pilots use **200 distinct passages each** from DuoRC and DROP. The tiny-Transformer work uses a different model, prompt, and 128-question historical validation set; its absolute scores are not directly comparable with the Qwen3 numbers.

## Checkpoint and reproduction

The current adapter files are in [`training/published/search_winner/adapter/`](training/published/search_winner/adapter/). The pinned base revision is `c1899de289a04d12100db370d81485cdf75e47ca`; a first live run downloads the approximately 1.5 GB Qwen3 base. No retraining is needed for the demos.

```bash
cd training && PYTHONPATH=src python -m genqa pretrained --verify-only
cd ..
python generalization/repro/scripts/verify_search_winner_results.py
python generalization/repro/scripts/analyze_search_winner_em_losses.py
python tiny_transformer/repro/reproduce.py
```

The updated inference results were imported from the teammate's [source repository](https://github.com/ZZZeet/qwen3-inference-experiments) at commit `a57034f99c04f8a25e12594d8db0664ef1f9a45f`. The source repository remains independent. [Inference provenance](inference/INTEGRATION.md) checks the same adapter weight hash. Generalization prediction records and manifests are packaged in [`generalization/repro/`](generalization/repro/README.md); the full GPU runs remain linked in Google Drive.

Historical generalization materials for the earlier adapter were removed from the current repository tree after a checksum-recorded [Drive archive](https://drive.google.com/file/d/11nGLj3ImM4Mi6KlsUEunW8AyoYBLN60g/view?usp=drivesdk) was verified. The final report and presentation use the `search_winner` results. Repository Git history retains prior commits.
