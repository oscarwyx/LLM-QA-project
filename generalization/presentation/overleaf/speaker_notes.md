# Generalization speaker notes — search-winner adapter (about 4–5 minutes)

## Slide 1 — Question and setup (about 75 seconds)

“For my part, I wanted to know what happens *after* we fine-tune Qwen3 on SQuAD. Does the LoRA model answer more questions correctly? And if I put a long piece of unrelated text before the passage with the answer, does it hold up better than the base model?

The setup is simple. Both models get the same question, the same answer-bearing passage, and the same zero-shot prompt. For the stressed version, I add about 1,024 irrelevant tokens *before* that passage. I try two fixed distractor versions and average them. The only difference between the models is the `search_winner` LoRA adapter.

I use all 900 fixed SQuAD questions from 45 articles held out from fine-tuning. I also try 200 questions from distinct passages in each of DuoRC and DROP. I picked those other datasets after seeing SQuAD, so I call that part exploratory.”

## Slide 2 — Figure 1: accuracy (about 80 seconds)

“First, look at the bar heights. They show exact-match accuracy: the answer has to match an accepted answer after normalization. On SQuAD, LoRA goes from 78.44% to 72.67% after the extra text. Base goes from 22.67% to 13.78%. So LoRA answers many more questions correctly in both settings.

That same absolute accuracy lead appears in the other two samples. On DuoRC, LoRA goes from 47.50% to 40.50%, and Base from 7.00% to 0.75%. On DROP, LoRA goes from 38.00% to 27.75%, and Base from 10.00% to 7.50%. The y-axis is the same in every panel. Notice that Base starts very close to zero on those two datasets. It cannot lose many more points from there.

But higher accuracy is only half my question. To ask which model is more *robust*, I need to compare their drops directly.”

## Slide 3 — Figure 2 and takeaway (about 95 seconds)

“In this plot, positive values mean LoRA loses fewer exact-match points than Base. I compare the two models on the same questions. The line around each point is a 95% bootstrap interval, based on articles for SQuAD and passages for the other datasets.

On SQuAD, LoRA loses 3.11 fewer points, but the interval runs from minus 0.33 to plus 6.33. Because it crosses zero, I cannot confidently say the drop is smaller. DuoRC is also inconclusive. Exploratory DROP points the other way: LoRA loses 7.75 *more* points there, although its final accuracy is still much higher than Base.

So my takeaway is: LoRA's accuracy advantage appears in all three samples, but the smaller-drop result does not consistently carry over. This is one training seed, two fixed distractor seeds, and an exploratory OOD pilot. I would not turn this into a claim about every dataset or every kind of irrelevant text.”

## Optional live example (about 30 seconds, after the figures)

“I also saved two short examples. In one, Base gives the right number but adds ‘The answer is:’, so strict exact match counts it wrong; LoRA keeps the short answer. In the other, LoRA changes from the right rainfall amount to a different amount. These show two ways the score can change. The figures, not these examples, support the overall conclusion.”

Open `generalization/notebooks/generalization_presentation_demo.ipynb` and run setup and model loading before speaking. Run the fixed four-answer example live if the GPU is ready; the second example is optional.
