# Generalization speaker notes — search-winner adapter (about 4–5 minutes)

## Opening — where the question came from (about 65 seconds)

“In training, LoRA improved SQuAD accuracy a lot. That made me wonder: does the gain survive when the input gets harder? I test one simple change: put about 1,024 tokens of irrelevant text *before* the passage that contains the answer. The answer is still there. I ask two things: who gets more answers right, and who loses fewer points because of that extra text?

Both Base and LoRA get the same question, the same zero-shot prompt, and the same passage. Only LoRA has the `search_winner` adapter. I try two fixed versions of the added text. I use all 900 fixed SQuAD questions from 45 held-out articles, plus exploratory sets of 200 questions from distinct passages in each of DuoRC and DROP. I chose those other datasets after looking at SQuAD, so I treat them as exploratory.”

## Figure 1 — what each accuracy number means (about 80 seconds)

“This chart shows exact-match accuracy. A score of 78% means roughly 78 out of 100 answers match an accepted answer after normalization. Each dataset has an original score and a score after the extra text; that second score averages the two distractor versions.

On SQuAD, LoRA goes from 78.44% to 72.67%. Base goes from 22.67% to 13.78%. Both lose accuracy, but LoRA still answers many more questions correctly. On DuoRC, LoRA goes from 47.50% to 40.50%, while Base goes from 7.00% to 0.75%. On DROP, LoRA goes from 38.00% to 27.75%, while Base goes from 10.00% to 7.50%. So the absolute accuracy lead appears in all three samples. Notice how low Base starts on the two other datasets; that matters for the next plot.

This chart tells me *who is more accurate*. It does not settle *who is more robust*.”

## Figure 2 — what the drops and intervals mean (about 75 seconds)

“Now I compare the changes for the same questions. A percentage point is just the difference between percentages. On SQuAD, LoRA drops about 5.78 points and Base drops about 8.89 points. That gives LoRA a 3.11-point smaller drop in this sample, shown as a positive point in the figure. The line around it runs from minus 0.33 to plus 6.33. It crosses zero, so the data do not clearly establish a smaller LoRA drop.

DuoRC is minus 0.75 points with a wide interval that also crosses zero. On exploratory DROP, the difference is minus 7.75 points, with an interval from minus 14.25 to minus 1.25. That means LoRA loses *more* points there, though its final accuracy is still higher. The intervals come from resampling articles for SQuAD and passages for DuoRC and DROP. Also, Base starts at only 7% or 10% on those other datasets, so it cannot fall very far.”

## One success, one failure, and the takeaway (about 60 seconds)

“Let me show one success and one failure from the saved predictions. In the typhoid question, the accepted answer is ‘1,000’ or ‘over 1,000.’ LoRA says ‘1,000’ both times, even with the extra text. Base finds the same number, but adds ‘The answer is:’. Strict exact match marks that longer version wrong. This shows an *answer-format* failure: the number is there, but the scoring rule rejects the extra words.

In the rainfall question, LoRA first gives the correct ‘3.55 inches,’ then changes to ‘9.54 inches’ after the added text. That is a *content* failure. So LoRA can still be pulled toward a wrong answer. I also checked how often these *text patterns* appear among cases that went from exact to non-exact. For Base, 129 of 218 losses, or 59%, still contain an accepted answer phrase; for LoRA, 36 of 160, or 23%, do. The remaining 89 Base and 124 LoRA losses lack a complete accepted phrase. These are two distractor-seed records per question and a word-matching audit, not a full semantic diagnosis.

My conclusion is that LoRA has higher answer accuracy on all three samples, but I do not see a consistently smaller drop across datasets. The two plots support that conclusion; the examples help explain what individual score changes can mean.”

For the live demo, load the model before the talk. Run the four-answer typhoid example live if time allows. The rainfall example displays its saved predictions without any new generation.
