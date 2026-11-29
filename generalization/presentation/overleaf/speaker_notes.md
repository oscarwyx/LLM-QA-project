# Generalization speaker notes — search-winner adapter (about 4–5 minutes)

## Slide 1 (about 75 seconds)

Our question is whether SQuAD fine-tuning with LoRA improves short-answer accuracy and resistance to irrelevant text placed before an answer-bearing passage, and whether either effect transfers to other extractive QA sources. We compare the frozen Qwen3-0.6B base model with the validation-selected search-winner LoRA adapter under the same zero-shot prompt and greedy generation. SQuAD uses all 900 fixed questions from 45 held-out articles. The exploratory OOD pilot uses 200 questions from distinct passages in each of the MRQA DuoRC and DROP development sets. Each question gets its original context and two fixed +1,024-token preceding-context variants. The OOD tests were chosen after viewing SQuAD results, so we report them as exploratory.

## Slide 2 (about 90 seconds)

This first figure answers the accuracy question. The y-axis is the same across all three datasets. LoRA has much higher exact match than Base before and after the extra context: SQuAD 78.44 versus 22.67 originally and 72.67 versus 13.78 after perturbation; DuoRC 47.50 versus 7.00 originally and 40.50 versus 0.75 after; DROP 38.00 versus 10.00 originally and 27.75 versus 7.50 after. The stressed values average two distractor seeds. The Base model's low OOD scores matter because a model close to zero cannot lose many more EM points.

## Slide 3 (about 90 seconds)

The second figure asks a different question: which model loses fewer percentage points? We pair the models on every question, average the two distractor seeds, then bootstrap articles for SQuAD and passages for OOD. Positive values favor LoRA. The new SQuAD checkpoint has a +3.11-point difference, but its 95% interval from −0.33 to +6.33 crosses zero. DuoRC is close to zero with a wide interval. The exploratory DROP result is −7.75 points with an interval from −14.25 to −1.25, in the opposite direction. LoRA still answers far more DROP questions correctly after the perturbation. So our conclusion is an accuracy advantage on these samples, but no consistent evidence that the smaller decline transfers across datasets. We tested one LoRA training seed and two distractor seeds; these are not claims about all domains or all distractions.

For a live demonstration, open `generalization/notebooks/generalization_presentation_demo.ipynb`, run the setup and model-loading cells before the talk, then run the four-answer SQuAD example. A single answer is illustrative, not the source of the aggregate estimates.
