#!/usr/bin/env python3
"""Classify observable SQuAD EM losses for the search-winner checkpoint.

The rule is intentionally lexical. A retained answer span is not necessarily a
semantically correct answer, and an absent span is not necessarily a factual error.
"""
from __future__ import annotations

import ast
import re
import string
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/search_winner_squad_900'


def normalize_answer(value: str) -> str:
    value = value.lower().translate(str.maketrans('', '', string.punctuation))
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', value).split())


def retained_answer(prediction: str, answers: str) -> tuple[bool, str]:
    prediction_tokens = normalize_answer(prediction).split()
    for answer in ast.literal_eval(answers):
        answer_tokens = normalize_answer(answer).split()
        if not answer_tokens or len(answer_tokens) >= len(prediction_tokens):
            continue
        if any(prediction_tokens[i:i + len(answer_tokens)] == answer_tokens
               for i in range(len(prediction_tokens) - len(answer_tokens) + 1)):
            return True, answer
    return False, ''


def main() -> None:
    predictions = pd.read_csv(DATA / 'all_predictions.csv.gz')
    assert len(predictions) == 5400
    assert set(predictions.method) == {'Baseline', 'LoRA'}
    assert set(predictions.condition) == {
        'original', 'extra_1024_seed_101', 'extra_1024_seed_202'}
    original = predictions[predictions.condition.eq('original')][
        ['id', 'method', 'prediction', 'em']].rename(
        columns={'prediction': 'original_prediction', 'em': 'original_em'})
    stressed = predictions[predictions.condition.ne('original')].merge(
        original, on=['id', 'method'], validate='many_to_one')
    assert len(stressed) == 3600
    at_risk = stressed[stressed.original_em.eq(1)]
    losses = at_risk[at_risk.em.eq(0)].copy()
    matched = losses.apply(
        lambda row: retained_answer(row.prediction, row.answers),
        axis=1, result_type='expand')
    losses['answer_span_retained'] = matched[0].astype(bool)
    losses['matched_answer'] = matched[1]
    losses['category'] = losses.answer_span_retained.map({
        True: 'accepted_answer_span_retained_with_extra_text',
        False: 'no_complete_accepted_answer_span'})
    losses = losses[['id', 'article', 'method', 'condition', 'distractor_seed',
                     'question', 'answers', 'original_prediction', 'prediction',
                     'original_em', 'em', 'f1', 'category', 'matched_answer']]
    losses.to_csv(DATA / 'em_loss_classification.csv.gz', index=False,
                  compression={'method': 'gzip', 'mtime': 0})

    summary = []
    for method in ('Baseline', 'LoRA'):
        all_method = at_risk[at_risk.method.eq(method)]
        subset = losses[losses.method.eq(method)]
        retained = int(subset.category.eq(
            'accepted_answer_span_retained_with_extra_text').sum())
        absent = len(subset) - retained
        assert len(all_method) == 2 * original[
            original.method.eq(method) & original.original_em.eq(1)].shape[0]
        summary.append({
            'method': method,
            'original_correct_questions': len(all_method) // 2,
            'stressed_records_at_risk': len(all_method),
            'em_loss_records': len(subset),
            'distinct_em_loss_questions': subset.id.nunique(),
            'em_loss_rate_at_risk_pct': 100 * len(subset) / len(all_method),
            'answer_span_retained_records': retained,
            'answer_span_retained_share_of_losses_pct': 100 * retained / len(subset),
            'no_complete_answer_span_records': absent,
            'no_complete_answer_span_share_of_losses_pct': 100 * absent / len(subset),
        })
    table = pd.DataFrame(summary)
    table.to_csv(DATA / 'em_loss_summary.csv', index=False,
                 float_format='%.6f')
    print(table.to_string(index=False, float_format=lambda x: f'{x:.2f}'))


if __name__ == '__main__':
    main()
