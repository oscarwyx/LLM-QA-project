# Contribution statement

Review the listed names before final submission. A person may appear in more than one row if that reflects the actual work. The descriptions below separate experimental ownership from final integration.

| Name | Contribution |
|---|---|
| Weiyi Sun & Yongxu Wang & Yuxin Wang | **Data and training:** prepared the MRQA SQuAD splits and leakage checks; implemented the zero-shot and three-shot comparisons; ran the LoRA learning-rate, batch-size, and token-budget search; selected and published the `search_winner` adapter from validation results. The Tiny Transformer component prepared its TinyStories and local SQuAD 1.1 datasets separately from these Qwen3 splits. |
| Yongxu Wang | **Generalization:** designed and ran the 900-question preceding-context study and exploratory DuoRC/DROP pilots with the current adapter; computed paired bootstrap intervals, inspected representative errors, prepared figures, and packaged prediction-level reproduction data. |
| Zetong Zhou | **Inference efficiency:** ran the updated `search_winner` KV-cache, batch-size, and decoding experiments on the T4; saved timing, memory, quality, and per-question records and figures. |
| Yuxin Wang & Yang Han | **Tiny Transformer:** trained and evaluated the scratch Transformer and self-pretrained 135M model; compared matched downstream adaptation with official SmolLM2-135M; analyzed token-budget, full-fine-tuning, and validation-gap results. |
| Yongxu Wang | **Integration and communication:** assembled the four components, verified checkpoint and dataset provenance, prepared the unified demo, slides, and short report, and coordinated final reproducibility checks. |

All contributors should review the numerical claims and their own role descriptions. The [short research report](final_report.md) uses only the current Qwen3 adapter for the training, generalization, and inference claims.
