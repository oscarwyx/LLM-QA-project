# Published repository

The project repository is <https://github.com/oscarwyx/LLM-QA-project>. Its main branch contains the training, generalization, inference, and Tiny Transformer components. `origin` points to this repository; `upstream` points to the original group training repository.

The Qwen3 results in the current report and presentation use the validation-selected adapter at `training/published/search_winner/adapter/`. The fixed base-model revision and adapter identity are recorded in `training/published/search_winner/manifest.json`. Earlier generalization results are archived in Google Drive, not the current repository tree.

To inspect the saved evidence and reproduce the generalization summary on CPU:

```bash
git clone https://github.com/oscarwyx/LLM-QA-project.git
cd LLM-QA-project
python generalization/repro/scripts/verify_search_winner_results.py
python generalization/repro/scripts/analyze_search_winner_em_losses.py
```

Start with `README.md` for the unified demo, report, figures, and component guides.
