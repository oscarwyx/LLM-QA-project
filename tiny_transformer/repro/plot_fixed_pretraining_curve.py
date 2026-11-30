"""Plot one fixed-architecture pretraining run and its matched QA evaluations.

No training, downloads, model loading or synthetic measurements. All weights
start random (seed 101); architecture is unchanged for all 1,024 updates.
Training CE is logged every eight updates, starting at update 8, rather than
at initialization. Each entry averages that update's microbatches and GPUs,
not eight updates. WikiText CE is measured before LoRA at six checkpoints.
QA F1 uses the same two-epoch LoRA recipe at each checkpoint (three seeds).
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'repro/raw/smol135_budget_coherence_20261127'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path,
                        default=ROOT / 'results/fixed_pretraining_learning_curve.png')
    args = parser.parse_args()
    history = json.loads((RAW / 'init101/history.json').read_text())
    initialization = json.loads((RAW / 'init101/initialization.json').read_text())
    plan = json.loads((RAW / 'plan.json').read_text())
    rows = sorted(json.loads((RAW / 'summary.json').read_text())['rows'], key=lambda r: r['step'])
    assert initialization['seed'] == 101
    assert initialization['parameter_sha256'] == '0887869ddd692d549327bd13687ad9cc5abdbb568ba4dd3defe5144708277478'
    assert {r['seed'] for r in rows} == {101}
    assert [r['step'] for r in rows] == plan['steps']
    assert [r['step'] for r in history] == list(range(8, 1025, 8))
    assert all(r['tokens'] == r['step'] * plan['tokens_per_step'] for r in history + rows)
    x = [r['tokens'] / 1e9 for r in history]
    checkpoints = [r['tokens'] / 1e9 for r in rows]
    with plt.rc_context({'font.size': 12, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.titlepad': 14}):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout='constrained')
        axes[0].plot(x, [r['loss'] for r in history], color='#397c96', linewidth=1.8,
                     label='Training CE (FineWeb-Edu)')
        axes[0].plot(checkpoints, [r['lm_nll'] for r in rows], '-o',
                     color='#d78235', linewidth=2, markersize=5,
                     label='Held-out CE (WikiText)')
        axes[0].set(title='Pretraining learning curve', ylabel='Next-token cross-entropy',
                    ylim=(3, 9.2))
        axes[0].legend(loc='upper right', frameon=False, fontsize=10)
        axes[1].errorbar(checkpoints, [r['f1'] for r in rows],
                         yerr=[r['f1_lora_sd'] for r in rows],
                         color='#397c96', fmt='-o', linewidth=2, markersize=5, capsize=4,
                         label='Same LoRA recipe; mean ± SD (3 seeds)')
        axes[1].set(title='QA validation F1 after LoRA', ylabel='F1 (0–100)', ylim=(-1, 19))
        axes[1].legend(loc='upper left', frameon=False, fontsize=10)
        for ax in axes:
            ax.grid(alpha=.18)
            ax.set(xlim=(0, 1.13), xlabel='Pretraining tokens processed (billions)')
        fig.suptitle('From random initialization · fixed 135M model, 30 layers', fontsize=15)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.output, dpi=180, facecolor='white')
        plt.close(fig)
    print(args.output)
    print(f'{len(history)} recorded training updates, {len(rows)} evaluated checkpoints; first loss is at update 8.')


if __name__ == '__main__':
    main()
