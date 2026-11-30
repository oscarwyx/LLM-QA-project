# Integration provenance

Integrated against team main commit `167cb51ca120b03d4ac4441465c7a870610b7dc5` on 2026-11-28.

This contribution fills the former `tiny_transformer/` placeholder with four Markdown-and-code sections in the team's unified notebook. The short display cells read the result tables and figures, matching the existing team style. The standalone four-cell notebook retains the figure-generation code and embedded measurements. Existing teammate result cells and source artifacts are preserved. Shared-data narration distinguishes those three Qwen3 components from this separate SmolLM2 study.

The canonical evidence is in `results/evidence.json`; the notebook embeds an identical copy for portable presentation. `repro/package_manifest.json` verifies the packaged source and results. Raw-record hashes are retained in `repro/raw_index.json`. No new experiments were launched for this integration.

Main display: architecture-matched LoRA, a controlled token-budget trajectory, the completed pretraining-factor screens, and matched full SFT at LR 5e-5. Early capacity-only language results are labeled separately from post-LoRA QA scores. All prespecified LR 1e-5 and 5e-5 runs remain available in `results/full_sft_snapshots.csv`. Connectivity, spectrum and gradient-coherence investigations are outside this four-question presentation.

The shared entry point is the repository-root `project_demo.ipynb`. Open the [unified Colab presentation](https://colab.research.google.com/github/oscarwyx/LLM-generalization/blob/main/project_demo.ipynb) from the team's main branch, or use the self-contained four-cell notebook for this component alone. The contribution was prepared on `codex/tiny-pretraining-qa`; the existing training, generalization and inference implementations are preserved.
