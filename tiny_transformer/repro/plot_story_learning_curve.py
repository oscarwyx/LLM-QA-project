"""Plot all recorded story pretraining stages; no training or inference.

Both series are token-weighted CE on fixed 128-story subsets. The initial
4-layer model was already WikiText-pretrained. The five stages add story
training, 4->8-layer expansion, a larger corpus, further training, then
8->16-layer expansion. Cumulative story tokens include repeated corpus passes.
This is a sequential training history, not a controlled single-factor study.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path,
                        default=ROOT / 'results/story_learning_curve.png')
    args = parser.parse_args()
    spec = json.loads((ROOT / 'repro/story_learning_stages.json').read_text())
    records, boundaries, offset = [], [], 0
    last = None
    for stage in spec['stages']:
        rows = json.loads((ROOT / stage['history']).read_text())
        if stage.get('history_key'):
            rows = rows[stage['history_key']]
        assert rows[0]['additional_target_tokens'] == 0
        assert all(a['additional_target_tokens'] < b['additional_target_tokens']
                   for a, b in zip(rows, rows[1:]))
        if last is not None:
            for key in ['training_subset_nll', 'validation_nll']:
                assert abs(last[key] - rows[0][key]) < 2e-6, (stage['name'], key)
        boundaries.append(offset / 1e6)
        for row in rows[(1 if records else 0):]:
            records.append(dict(row, cumulative_story_tokens=offset + row['additional_target_tokens']))
        offset += rows[-1]['additional_target_tokens']
        last = rows[-1]
    assert offset == 700009717 and len(records) == 23
    x = [r['cumulative_story_tokens'] / 1e6 for r in records]
    with plt.rc_context({'font.size': 12, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.titlepad': 16}):
        fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.9), layout='constrained')
        for ax, first in zip(axes, [0, 1]):
            for key, color, style, label in [
                ('training_subset_nll', '#397c96', '--o', 'Training (128 stories)'),
                ('validation_nll', '#d78235', '-o', 'Validation (128 stories)')]:
                ax.plot(x[first:], [r[key] for r in records[first:]], style,
                        color=color, linewidth=2, markersize=4, label=label)
            for boundary in boundaries[1:]:
                ax.axvline(boundary, color='#657381', linestyle=':', alpha=.55, linewidth=1)
            ax.grid(alpha=.15)
            ax.set(xlim=(-8, 760), xticks=[0, 140, 260, 460, 700])
        axes[0].set(title='All recorded story-training stages',
                    ylabel='Next-token cross-entropy (lower is better)', ylim=(1.0, 5.1))
        axes[0].legend(loc='upper right', frameon=False, fontsize=10)
        axes[0].annotate('Already pretrained on WikiText', (0, records[0]['validation_nll']),
                         xytext=(65, 3.85), fontsize=10,
                         arrowprops=dict(arrowstyle='-', color='#555'))
        axes[1].set(title='Detail after the first 5M story tokens', ylim=(1.02, 2.06))
        for center, label in [(30, '4 layers'), (260, '8 layers'), (585, '16 layers')]:
            axes[1].text(center, 2.025, label, fontsize=10, ha='center', va='top')
        axes[1].annotate('Corpus expanded:\n100K → 300K stories', (boundaries[2], 1.345),
                         xytext=(235, 1.62), fontsize=10,
                         arrowprops=dict(arrowstyle='-', color='#555'))
        for key, color in [('training_subset_nll', '#397c96'), ('validation_nll', '#d78235')]:
            axes[1].annotate(f"{records[-1][key]:.3f}", (x[-1], records[-1][key]),
                             xytext=(6, 0), textcoords='offset points', va='center',
                             color=color, fontsize=10)
        fig.supxlabel('Cumulative story-training tokens (millions; includes corpus reuse)', fontsize=12)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.output, dpi=180, facecolor='white')
        plt.close(fig)
    print(args.output)
    print(f'{len(records)} snapshots; {offset:,} story-token exposures; five recorded stages.')


if __name__ == '__main__':
    main()
