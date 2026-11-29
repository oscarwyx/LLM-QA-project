"""Recompute new-checkpoint aggregate tables and paired bootstrap CIs on CPU."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / 'data'
ARTIFACT = 'search_winner:73096602099a143c4890e6e8ed2a3a483feb916974255c3726baaf4d98cf3e4b'


def check_close(actual, expected, label):
    if not np.isclose(actual, expected, atol=1e-9, rtol=0):
        raise AssertionError(f'{label}: recomputed {actual}, archived {expected}')


def effects_for(frame, cluster, n_questions, n_clusters):
    def changes(method, metric):
        subset = frame[frame.method.eq(method)]
        before = subset[subset.condition.eq('original')].set_index('id')[metric]
        after = subset[subset.condition.ne('original')].groupby([cluster, 'id'])[metric].mean()
        values = after.reset_index()
        values['change'] = values[metric] - values.id.map(before)
        assert len(values) == n_questions and values.change.notna().all()
        return values.set_index([cluster, 'id'])['change'].sort_index()

    def interval(values):
        cluster_means = values.groupby(level=cluster).mean().to_numpy()
        assert len(cluster_means) == n_clusters
        draws = np.random.default_rng(42).choice(
            cluster_means, size=(2000, n_clusters), replace=True).mean(axis=1)
        return [100 * cluster_means.mean(), *[100 * x for x in np.quantile(draws, [.025, .975])]]

    out = {}
    for metric in ('em', 'f1'):
        baseline, lora = changes('Baseline', metric), changes('LoRA', metric)
        assert baseline.index.equals(lora.index)
        for contrast, values in [('Baseline', baseline), ('LoRA', lora),
                                 ('LoRA_minus_Baseline', lora - baseline)]:
            out[metric, contrast] = interval(values)
    return out


def verify_squad():
    folder = ROOT / 'search_winner_squad_900'
    manifest = json.loads((folder / 'manifest.json').read_text())
    assert manifest['artifact_id'] == ARTIFACT and len(manifest['question_ids']) == 900
    frame = pd.read_csv(folder / 'all_predictions.csv.gz')
    assert len(frame) == 5400 and frame.id.nunique() == 900 and frame.article.nunique() == 45
    assert not frame.context_truncated.any()
    assert not frame.duplicated(['method', 'condition', 'id']).any()
    summary = pd.read_csv(folder / 'condition_summary.csv')
    for row in summary.itertuples():
        subset = frame[frame.method.eq(row.method) & frame.extra_target_tokens.eq(row.extra_target_tokens)]
        subset = subset[subset.distractor_seed.isna() if pd.isna(row.distractor_seed)
                        else subset.distractor_seed.eq(row.distractor_seed)]
        assert len(subset) == row.n == 900
        check_close(100 * subset.em.mean(), row.em, 'SQuAD EM')
        check_close(100 * subset.f1.mean(), row.f1, 'SQuAD F1')
    effects = effects_for(frame, 'article', 900, 45)
    for row in pd.read_csv(folder / 'paired_effects.csv').itertuples():
        for actual, expected in zip(effects[row.metric, row.contrast],
                                    [row.change_pp, row.ci95_low_pp, row.ci95_high_pp]):
            check_close(actual, expected, 'SQuAD paired effect')
    return len(frame)


def verify_ood():
    folder = ROOT / 'search_winner_ood_pilot'
    manifest = json.loads((folder / 'manifest.json').read_text())
    assert manifest['artifact_id'] == ARTIFACT
    assert {name: len(ids) for name, ids in manifest['question_ids'].items()} == {'DuoRC': 200, 'DROP': 200}
    frame = pd.read_csv(folder / 'all_predictions.csv.gz')
    assert len(frame) == 2400 and not frame.context_truncated.any()
    assert not frame.duplicated(['dataset', 'method', 'condition', 'id']).any()
    summary = pd.read_csv(folder / 'condition_summary.csv')
    for row in summary.itertuples():
        subset = frame[frame.dataset.eq(row.dataset) & frame.method.eq(row.method)
                       & frame.condition.eq(row.condition)]
        assert len(subset) == row.n == 200
        check_close(100 * subset.em.mean(), row.em, 'OOD EM')
        check_close(100 * subset.f1.mean(), row.f1, 'OOD F1')
    for name in ('DuoRC', 'DROP'):
        part = frame[frame.dataset.eq(name)]
        assert part.id.nunique() == part.passage.nunique() == 200
        effects = effects_for(part, 'passage', 200, 200)
        for row in pd.read_csv(folder / 'paired_effects.csv').query('dataset == @name').itertuples():
            for actual, expected in zip(effects[row.metric, row.contrast],
                                        [row.change_pp, row.ci95_low_pp, row.ci95_high_pp]):
                check_close(actual, expected, f'{name} paired effect')
    return len(frame)


if __name__ == '__main__':
    print('Verified SQuAD predictions:', verify_squad())
    print('Verified OOD predictions:', verify_ood())
    print('All archived aggregate scores and paired intervals reproduced.')
