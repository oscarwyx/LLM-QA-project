# Tiny Transformer: from pretraining to QA

**Question:** How does pretraining affect post-training QA performance? Does the downstream gap reflect approximation, optimization, or generalization?

This component contains four main presentation sections and an additional zero-/self-pretraining experiment. The unified notebook includes the pretraining-method overview and detailed interpretation:

1. A 13.68M TinyStories Transformer produces a recorded readable story continuation.
2. Matched 135M bases receive the same rank-8 LoRA recipe: before → after validation F1 is **4.45 → 30.25** for our model and **7.32 → 64.49** for official SmolLM2 (three paired LoRA seeds after training).
3. Pretraining-factor comparisons cover token budget, corpus reuse/coverage/domain, learning rate, architecture, capacity and formatting. The main six-checkpoint trajectory increases post-LoRA validation F1 **0.00 to 15.69** across **67.1M to 1,073.7M** processed tokens; earlier screens are shown with their separate protocols.
4. **Approximation, optimization, or generalization?** Both models nearly fit the training set (**99.87/99.95** full-training F1), but validation differs (**34.97/67.03**): the remaining gap is in generalization.
5. **Can the task's own text replace general pretraining?** Following Krishna et al. (ACL 2023), random init and a base pretrained only on SQuAD text (134M tokens) get the same full SFT and LoRA. Final validation F1 stays at **0.20–1.03** at every learning rate (official base **69.06**): self-pretraining closes **0%** of the gap, against about 78% in the paper. [Report](report/zero_and_self-pretraining_report.md).

## Presentation

- [Four-cell notebook](notebooks/pretraining_qa_4cells.ipynb): saved outputs; Run All only redraws recorded results on CPU.
- [Offline HTML presentation](presentation/pretraining_qa_4cells.html): open the downloaded file in a browser.
- [Speaker notes](presentation/speaker_notes.txt): English narration with Chinese reminders.
- [Short report section](report/pretraining_final_section.md).
- [Report: zero-pretraining and SQuAD self-pretraining](report/zero_and_self-pretraining_report.md).
- [Unified team notebook](../project_demo.ipynb): current presentation, including the method overview and section 4.5.
- [Unified HTML presentation](../project_demo.html): recorded plots and tables, ready to display.

- [Original training code and configurations](training/README.md): code map for all four questions, runtime prerequisites, and source hashes.

## Protocol boundaries

The story model and controlled 135M QA models are different models. The QA work uses a fixed local SQuAD 1.1 split (2,048 training / 128 historical validation questions), a plain QA prompt, and SmolLM2 architecture/tokenizer. It is separate from the team's Qwen3-0.6B / 900-question evaluation. Absolute scores across those protocols should not be combined.

Token budget means **processed tokens**, including reuse of a 300M-token corpus. Six checkpoints are from one pretraining seed, each with three LoRA seeds. The selected 2.617B-token base is a separate continuation branch. Full SFT changes all weights and is distinct from longer LoRA. Its main figure compares both bases at identical post-training settings and steps; their pretraining budgets are not matched.

## Reproduce the displayed results

From the repository root:

```bash
python -m pip install -r tiny_transformer/repro/requirements-analysis.txt
python tiny_transformer/repro/reproduce.py
```

This verifies packaged measurements and hashes, executes the four display cells, and writes an executed notebook, HTML and figures under `tiny_transformer/reproduced/`. It uses no GPU, model download, training or inference. The self-contained notebook also runs directly in Colab on CPU.

`results/` contains small JSON/CSV tables and figures. `repro/raw/` contains the original measurement records; `repro/raw_index.json` maps them to original paths and hashes. `source_snapshot/` preserves the historical implementations, including team-derived LoRA code with its original attribution. Those scripts require the original runtime, corpus and checkpoints; they are not a standalone retraining command. Model weights and training corpora are not bundled in this presentation contribution.

All completed learning-rate settings and all LoRA seeds in the reported comparisons are retained. Validation is not a sealed test. The main conclusion concerns the tested setting; initialization-dependent implicit bias is an interpretation, not a proved mechanism or performance ceiling.
