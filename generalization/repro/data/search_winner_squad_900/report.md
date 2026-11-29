# Search-winner 900-question replication: prepended irrelevant context

This is a retrospective replication of the earlier protocol using the newly selected LoRA adapter, not a fresh preregistered validation. The old 90- and 810-question results remain separate. All 900 fixed SQuAD 1.1 questions span the same 45 test articles. The same frozen Qwen3-0.6B base model, zero-shot prompt, greedy decoding, distractor construction, and seeds 101 and 202 were used. All model inputs were untruncated. No training was performed.

Artifact: search_winner:73096602099a143c4890e6e8ed2a3a483feb916974255c3726baaf4d98cf3e4b. Primary LoRA-minus-Baseline EM change from original to +1024 prepended tokens: +3.11 pp (95% article-cluster bootstrap interval -0.33 to +6.33 pp). Interval entirely above zero: False.

This result concerns this checkpoint and this within-SQuAD perturbation. All questions come from the same 45 articles; this is not evidence of transfer to unseen articles or domains. The two distractor seeds are fixed; the bootstrap resamples articles, not seeds. See condition_summary.csv, paired_effects.csv, all_predictions.csv, and lora_failures_1024.csv.
