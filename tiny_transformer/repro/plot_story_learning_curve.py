"""Plot recorded story-model learning snapshots; no training or inference.

Run from any directory with Python and matplotlib installed. The raw JSON is
copied byte-for-byte from the final 16-layer story run. Both series are
token-weighted next-token cross-entropy evaluated on fixed 128-story subsets.
The zero-token snapshot is already pretrained: this stage appended eight
identity residual blocks to a trained 8-layer parent and reset the optimizer.
The x-axis counts additional target-token exposures, including corpus reuse.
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
    records = json.loads((ROOT / 'repro/raw/20261114_235827_story_depth16/history.json').read_text())
    x = [r['additional_target_tokens'] / 1e6 for r in records]
    with plt.rc_context({'font.size': 12, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.titlepad': 16}):
        fig, ax = plt.subplots(figsize=(9.3, 4.7), layout='constrained')
        ax.plot(x, [r['training_subset_nll'] for r in records],
                '--o', color='#397c96', linewidth=2.3, markersize=6,
                label='Training subset (128 stories)')
        ax.plot(x, [r['validation_nll'] for r in records],
                '-o', color='#d78235', linewidth=2.3, markersize=6,
                label='Validation (128 stories)')
        ax.set(title='Continued story pretraining (13.68M parameters)',
               xlabel='Additional pretraining tokens in the final stage (millions)',
               ylabel='Next-token cross-entropy (lower is better)',
               xlim=(-6, 265), ylim=(1.02, 1.285), xticks=[0, 60, 120, 180, 240])
        for key, color in [('training_subset_nll', '#397c96'),
                           ('validation_nll', '#d78235')]:
            ax.annotate(f"{records[-1][key]:.3f}", (x[-1], records[-1][key]),
                        xytext=(9, 0), textcoords='offset points', va='center',
                        color=color, fontsize=11)
        ax.grid(alpha=.18)
        ax.legend(loc='upper right', frameon=False, fontsize=11)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.output, dpi=180, facecolor='white')
        plt.close(fig)
    print(args.output)


if __name__ == '__main__':
    main()
