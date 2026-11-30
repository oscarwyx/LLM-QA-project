"""Count the fixed sample before allowing a complete training run.

Input includes prompt, answer and EOS; supervised targets are a subset, not an
additional cost. Count repeated presentations and FP16 retries. Report padding
separately; exclude base-model pretraining.
"""
from __future__ import annotations

import hashlib
import json


DEFAULT_MAX_TRAIN_TOKENS = 1_000_000
TOKEN_DEFINITION = ('Non-padding prompt + first reference answer + EOS for each training microbatch presentation, including retries; '
                    'excludes internal activation-checkpoint recomputation and frozen-base pretraining.')


class TokenBudgetExceeded(ValueError):
    """The full plan or next forward pass exceeds budget; do not shorten training."""


class TrainingSequenceTooLong(ValueError):
    """The full prompt, answer and EOS exceed the sequence limit."""


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f'{name} must be a positive integer')


def check_token_budget(nonpadding_input_tokens, max_train_tokens, *, stage='Training plan'):
    _positive_integer(max_train_tokens, 'max_train_tokens')
    if isinstance(nonpadding_input_tokens, bool) or not isinstance(nonpadding_input_tokens, int) or nonpadding_input_tokens < 0:
        raise ValueError('nonpadding_input_tokens must be a nonnegative integer')
    if nonpadding_input_tokens > max_train_tokens:
        raise TokenBudgetExceeded(
            f'{stage} requires {nonpadding_input_tokens:,} non-padding input tokens, '
            f'exceeding the limit of {max_train_tokens:,}. Stopped; will not replace samples or reduce training.')


def batch_token_counts(rows):
    """Count tokens in one micro-batch; padded_input counts rectangular tensor slots.

    Token slots are not exact FLOPs. Count next-token targets from labels[1:].
    """
    if not rows:
        raise ValueError('Cannot count an empty batch')
    nonpadding, targets, lengths = 0, 0, []
    for row in rows:
        ids, labels = row['input_ids'], row['labels']
        if not ids or len(ids) != len(labels) or labels[0] != -100:
            raise ValueError('Tokenized lengths differ or the first position is supervised')
        count = sum(value != -100 for value in labels[1:])
        if count < 1 or any(label != -100 and label != token for label, token in zip(labels, ids)):
            raise ValueError('Supervised labels must match answer tokens in input_ids')
        if 'target_tokens' in row and count != row['target_tokens']:
            raise ValueError('target_tokens does not match supervised labels')
        nonpadding += len(ids)
        targets += count
        lengths.append(len(ids))
    padded = len(rows) * max(lengths)
    return {'nonpadding_input_tokens': nonpadding, 'supervised_target_tokens': targets,
            'padded_input_tokens': padded, 'padding_tokens': padded - nonpadding}


def step_token_counts(rows, micro_batch_size):
    """Sum token counts after padding each micro-batch separately."""
    _positive_integer(micro_batch_size, 'micro_batch_size')
    if not rows:
        raise ValueError('Cannot count an empty step')
    total = dict.fromkeys(('nonpadding_input_tokens', 'supervised_target_tokens', 'padded_input_tokens', 'padding_tokens'), 0)
    for start in range(0, len(rows), micro_batch_size):
        for name, value in batch_token_counts(rows[start:start + micro_batch_size]).items():
            total[name] += value
    return total


def plan_training_budget(tokenized_rows, *, epochs=2, max_train_tokens=DEFAULT_MAX_TRAIN_TOKENS):
    """Plan complete epochs without retries; fingerprint row order and token IDs."""
    _positive_integer(epochs, 'epochs')
    counts = batch_token_counts(tokenized_rows)
    total = counts['nonpadding_input_tokens'] * epochs
    check_token_budget(total, max_train_tokens)
    tokenized_hash = hashlib.sha256(json.dumps(tokenized_rows, ensure_ascii=False,
        sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest()
    return {
        'n': len(tokenized_rows), 'epochs': epochs, 'max_train_tokens': max_train_tokens,
        'per_epoch_nonpadding_input_tokens': counts['nonpadding_input_tokens'],
        'per_epoch_supervised_target_tokens': counts['supervised_target_tokens'],
        'planned_nonpadding_input_tokens': total,
        'planned_supervised_target_tokens': counts['supervised_target_tokens'] * epochs,
        'planned_examples_presented': len(tokenized_rows) * epochs,
        'tokenized_rows_sha256': tokenized_hash,
        'token_definition': TOKEN_DEFINITION,
        'padding_counted_in_budget': False,
        'retries_counted_in_actual_budget': True,
        'padding_note': 'Actual per-micro-batch padded token slots are logged separately; not a FLOP count.',
    }


def selection_rank(row_id, seed=42):
    """Rank by ID alone, without reading question text, answers or model scores."""
    return hashlib.sha256(f'train-selection:{seed}:{row_id}'.encode('utf-8')).hexdigest()


def select_training_rows(pool, tokenizer, prompt, n=2048, seed=42, maxseq=768,
                         max_train_tokens=DEFAULT_MAX_TRAIN_TOKENS, epochs=2):
    """Select the first n valid, length-eligible rows in fixed ID-hash order.

    Answers are used only to validate labels and length, not to favor easy samples.
    Once selected, rows are fixed: excess budget raises an error rather than
    substituting shorter rows. Return raw rows and a JSON-compatible budget audit.
    """
    from .engine import tokenize_training_rows
    _positive_integer(n, 'n')
    _positive_integer(maxseq, 'maxseq')
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError('seed must be an integer')
    if len({row['id'] for row in pool}) != len(pool):
        raise ValueError('Duplicate IDs in the training pool')
    ranked = sorted(pool, key=lambda row: (selection_rank(row['id'], seed), row['id']))
    selected, tokenized = [], []
    invalid_labels, overlength, considered = 0, 0, 0
    for row in ranked:
        considered += 1
        answers = row.get('answers')
        if (not isinstance(answers, list) or not answers
                or any(not isinstance(answer, str) or not answer.strip() for answer in answers)):
            invalid_labels += 1
            continue
        try:
            item = tokenize_training_rows([row], tokenizer, prompt, maxseq)[0]
        except TrainingSequenceTooLong:
            overlength += 1
            continue
        selected.append(row)
        tokenized.append(item)
        if len(selected) == n:
            break
    if len(selected) != n:
        raise ValueError(f'Only {len(selected)} valid, length-eligible samples; required count: {n}')
    budget = plan_training_budget(tokenized, epochs=epochs, max_train_tokens=max_train_tokens)
    budget.update(selection_seed=seed, selection_hash='SHA256(train-selection:{seed}:{id})',
        max_seq_length=maxseq, pool_n=len(pool), considered_n=considered,
        skipped_invalid_labels_n=invalid_labels, skipped_overlength_n=overlength,
        selected_ids=[row['id'] for row in selected],
        selection_policy='First n valid length-eligible rows in fixed ID-hash order; no score filtering or budget-fitting replacement.')
    return selected, budget
