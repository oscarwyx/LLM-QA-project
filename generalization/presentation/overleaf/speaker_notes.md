# Generalization speaker notes — about 4–5 minutes

Read this while pointing at the two figures and the two saved examples. **Speaking text: about 560 words.** Set up the live model before the talk; the saved figures and examples need no generation.

## 1. Question and setup (about 45 seconds)

“Training gave LoRA a large gain on SQuAD. I wanted to know whether that gain holds up when the input changes, and whether it appears on other QA datasets. I ask two things: who answers more questions correctly, and who loses fewer points when I add irrelevant text?

The original input has a question and a passage containing the answer. For the stressed input, I add about 1,024 unrelated tokens *before* that same passage. Base and LoRA use the same Qwen3-0.6B base, zero-shot prompt, and greedy 64-token generation; only LoRA has the `search_winner` adapter. These figures use this new adapter, not the older epoch-2 checkpoint. I average two fixed distractor versions. We test 900 SQuAD questions from 45 held-out articles, plus exploratory sets of 200 distinct passages each from DuoRC and DROP.”

## 2. Figure 1 — point left to right (about 70 seconds)

“Look at the red LoRA line and the blue Base line. The y-axis is exact-match accuracy: 78% means about 78 correct answers out of 100. The left point is the original passage; the right point adds irrelevant text.

On SQuAD, LoRA goes from **78.44% to 72.67%**, while Base goes from **22.67% to 13.78%**. In the middle, DuoRC shows **47.50% to 40.50%** for LoRA and **7.00% to 0.75%** for Base. On the right, DROP shows **38.00% to 27.75%** for LoRA and **10.00% to 7.50%** for Base. So LoRA gets more answers right in every panel, even after the extra text. Notice that Base starts very low on the other datasets; it has little room to fall.

This graph shows who is *more accurate*. The next one compares who *loses fewer points*.”

## 3. Figure 2 — start at zero (about 75 seconds)

“Here I compare the drops on the same questions. Right of zero means LoRA loses fewer exact-match points; left means it loses more. The horizontal line around each dot is a 95% interval from resampling articles on SQuAD or passages on the other datasets.

On SQuAD, LoRA drops **5.78 points** and Base drops **8.89**, so the dot is **+3.11**. But its interval runs from **−0.33 to +6.33** and crosses zero. I cannot confidently claim a smaller LoRA drop. DuoRC is **−0.75 [−6.75, +5.25]**, also uncertain. DROP is **−7.75 [−14.25, −1.25]**, to the left of zero: LoRA loses more points there, though its final accuracy is still higher. These OOD datasets were chosen after SQuAD, so I treat them as exploratory.”

## 4. Two examples and the count (about 70 seconds)

“For the typhoid question, the accepted answer is **1,000** or **over 1,000**. LoRA says **1,000** before and after the extra text. Base finds the number too, but adds ‘The answer is:’, so strict exact match marks it wrong. That is an answer-present, overlong response.

For the Fresno rainfall question, LoRA starts with the correct **3.55 inches**, then changes to **9.54 inches**. That is a wrong-number example.

I checked these patterns across all SQuAD losses. For Base, **129 of 218**, or **59%**, still contain an accepted answer phrase. For LoRA, **36 of 160**, or **23%**, do. The remaining **89 Base** and **124 LoRA** losses lack a complete accepted phrase. Each question has two distractor versions, and this is word matching, not a full semantic review. So the examples explain possible score changes; the figures support the overall conclusion.”

## 5. Close (about 15 seconds)

“LoRA has higher accuracy on all three samples. A smaller drop under irrelevant text, however, does not consistently carry over. That is why I show both the final scores and how much they change.”
