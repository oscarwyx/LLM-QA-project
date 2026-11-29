# Qwen3-0.6B inference experiments — search-winner adapter

These updated experiments use the validation-selected Qwen3-0.6B `search_winner` LoRA adapter and the same fixed 900-question SQuAD set as the training and generalization parts. The adapter weight SHA-256 is `73096602099a143c4890e6e8ed2a3a483feb916974255c3726baaf4d98cf3e4b`; [provenance details](INTEGRATION.md) connect the imported benchmark to the release. All measurements below come from the teammate's completed NVIDIA T4/FP16 run, imported at upstream commit `a57034f99c04f8a25e12594d8db0664ef1f9a45f`. The [experiment notebook](inference_experiments.ipynb) contains the benchmark code; full runs are not needed for a short demo.

## KV caching

On 900 questions with batch size 4 and three timed repeats per setting, throughput rose from **2.08 to 2.64 questions/s** (**+26.6%**). Peak extra allocated memory rose from **160.57 to 510.73 MiB**, a **350.17 MiB** increase. EM was **78.44%** in both conditions, and 899/900 first-pass decoded answers matched across cache settings. The [saved figure](results-KV%20cache/benchmark.png) and [summary CSV](results-KV%20cache/summary.csv) provide the measurements.

## Batch size

With caching and greedy decoding, batch size 1 → 16 increased throughput from **1.22 to 5.45 questions/s** (**4.46×**), while peak allocated memory rose from **1,315.18 to 2,510.31 MiB**. EM was 78.44% at each tested size. See the [figure](results-batch%20size/batch_size_benchmark.png) and [CSV](results-batch%20size/summary.csv).

## Decoding strategy

Greedy decoding reached **78.44% EM / 87.19% F1** in **335.96 s**. Beam widths 2 and 4 took **2.44×** and **5.77×** as long and reached **75.11%** and **74.22% EM**, respectively. Thus, wider beams did not improve this QA workload. See the [figure](results-decoding%20strategy/decoding_strategy_benchmark.png) and [CSV](results-decoding%20strategy/summary.csv).

The benchmark measures one GPU, model checkpoint, prompt, and 900-question set. Timing and memory values are hardware dependent. See the [unified CPU demo](../project_demo.ipynb) for a short result display.
