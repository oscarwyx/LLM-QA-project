# Contribution statement

Each contributor is listed once, with related experimental and integration work combined in the same row.

| Name | Contribution |
|---|---|
| Weiyi Sun | **Training:** prepared the article-separated Qwen3 data splits and duplicate/leakage checks; implemented Baseline and Prompting; conducted the LoRA budget, learning-rate, and batch-size search; evaluated and analyzed results; selected and delivered the validation-selected checkpoint with reproducible code and records. |
| Yongxu Wang | **Task selection, generalization, and integration:** led task selection and the identification of suitable datasets; designed and ran the context-stress study and exploratory DuoRC/DROP evaluations; computed paired bootstrap intervals, analyzed errors, and prepared figures and prediction records. Participated in Tiny Transformer data preparation, integrated the project components, checked provenance, and prepared the unified demo, slides, and report. |
| Zetong Zhou | **Inference efficiency:** ran KV-cache, batch-size, and decoding experiments with the current checkpoint on the T4; evaluated speed, memory, and answer quality; prepared per-question records and figures. |
| Yuxin Wang | **Tiny Transformer:** prepared the TinyStories and local SQuAD 1.1 datasets; jointly with Yang Han, trained and evaluated the scratch Transformer and self-pretrained 135M model, compared downstream adaptation with official SmolLM2-135M, and analyzed training-budget, full-fine-tuning, and validation-gap results. |
| Yang Han | **Tiny Transformer:** jointly with Yuxin Wang, trained and evaluated the scratch Transformer and self-pretrained 135M model, compared downstream adaptation with official SmolLM2-135M, and analyzed training-budget, full-fine-tuning, and validation-gap results. |

All contributors should review the numerical claims and their own role descriptions. The [short research report](final_report.md) uses only the current Qwen3 adapter for the training, generalization, and inference claims.
