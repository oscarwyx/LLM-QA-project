# Generalization presentation runbook — current adapter

Open the [Colab notebook](https://colab.research.google.com/github/oscarwyx/LLM-generalization/blob/main/generalization/notebooks/generalization_presentation_demo.ipynb) and choose a GPU runtime. Run the setup code cell (#1) and model-loading code cell (#3) **before** the talk; first-time loading may download the pinned approximately 1.5 GB Qwen3 base. Keep the runtime connected.

For a 4–5 minute segment, use the two recorded figures in display code cell #2, then run the four-answer SQuAD success example in code cell #4. Code cell #5 always displays the saved failure case without inference; its second live run is optional. Read the error-pattern table and closing line after that. The figures and statistics are from archived `search_winner` predictions; individual live strings can vary slightly across GPU/runtime builds. The full 7,800 model generations are not rerun during the presentation.

The [speaker notes](overleaf/speaker_notes.md) follow this exact figure → paired effect → success/failure sequence. All Qwen3 results in the current presentation use the validation-selected `search_winner` adapter.
