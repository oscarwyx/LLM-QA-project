"""Render the new-checkpoint SQuAD + exploratory OOD figures from archived Drive CSVs."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'search_winner_combined'
FIG = ROOT / 'figures'
FIG.mkdir(parents=True, exist_ok=True)

sq = pd.read_csv(DATA / 'squad_condition_summary.csv')
ood = pd.read_csv(DATA / 'ood_condition_summary.csv')
se = pd.read_csv(DATA / 'squad_paired_effects.csv')
oe = pd.read_csv(DATA / 'ood_paired_effects.csv')
assert set(sq.method) == set(ood.method) == {'Baseline', 'LoRA'}
assert set(ood.dataset) == {'DuoRC', 'DROP'}
assert set(sq.extra_target_tokens) == {0, 1024}

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'svg.fonttype': 'none', 'savefig.facecolor': 'white'})
colors = {'Baseline': '#2B6F91', 'LoRA': '#C75448'}

# Absolute accuracy uses one common scale so the OOD floor effect remains visible.
fig, axes = plt.subplots(1, 3, figsize=(12.4, 5.1), sharey=True)
for ax, dataset, n in zip(axes, ['SQuAD', 'DuoRC', 'DROP'], [900, 200, 200]):
    for method in ['Baseline', 'LoRA']:
        if dataset == 'SQuAD':
            frame = sq[sq.method.eq(method)]
            before = frame[frame.extra_target_tokens.eq(0)].em.iloc[0]
            after = frame[frame.extra_target_tokens.eq(1024)].em.mean()
        else:
            frame = ood[ood.dataset.eq(dataset) & ood.method.eq(method)]
            before = frame[frame.condition.eq('original')].em.iloc[0]
            after = frame[frame.condition.ne('original')].em.mean()
        ax.plot([0, 1], [before, after], color=colors[method], lw=2.6,
                marker='o', ms=8, label=method, zorder=3)
        for x, value in enumerate([before, after]):
            offset = 3.2 if method == 'LoRA' else 2.4
            ax.annotate(f'{value:.1f}%', (x, value), xytext=(0, offset),
                        textcoords='offset points', ha='center', va='bottom',
                        color=colors[method], fontsize=10, fontweight='bold')
    ax.set_title(f'{dataset}  ·  n={n}', fontweight='bold', pad=13)
    ax.set_xticks([0, 1], ['Original', '+1,024 tokens'])
    ax.set_xlim(-.22, 1.22)
    ax.set_ylim(-4, 95)
    ax.grid(axis='y', color='#DCE5E9', lw=.8)
    ax.set_axisbelow(True)
axes[0].set_ylabel('Exact match (%)')
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='upper center', ncol=2, frameon=False,
           bbox_to_anchor=(.5, 1.015))
fig.suptitle('Answer accuracy under irrelevant preceding context',
             fontsize=16, fontweight='bold', y=1.085)
fig.text(.5, -.01, 'New search-winner adapter. Stressed scores average two fixed distractor seeds. '
         'OOD results are exploratory.', ha='center', fontsize=9.5, color='#4D5E66')
fig.tight_layout(rect=(0, .035, 1, .94))
for ext in ['png', 'svg']:
    target = FIG / f'search_winner_absolute_em.{ext}'
    fig.savefig(target, dpi=250, bbox_inches='tight')
    if ext == 'svg':
        target.write_text('\n'.join(line.rstrip() for line in target.read_text().splitlines()) + '\n')
plt.close(fig)

# Direct paired contrast of changes, the quantity needed for a robustness claim.
rows=[]
for dataset, frame in [('SQuAD', se), ('DuoRC', oe), ('DROP', oe)]:
    part = frame[frame.metric.eq('em') & frame.contrast.eq('LoRA_minus_Baseline')]
    if dataset != 'SQuAD':
        part = part[part.dataset.eq(dataset)]
    assert len(part) == 1
    rows.append((dataset, part.iloc[0]))
fig, ax = plt.subplots(figsize=(9.7, 4.7))
ys = np.arange(len(rows))[::-1]
for y, (dataset, row) in zip(ys, rows):
    point, low, high = row.change_pp, row.ci95_low_pp, row.ci95_high_pp
    color = '#2F738E' if dataset == 'SQuAD' else '#C75448'
    ax.errorbar(point, y, xerr=[[point-low], [high-point]], fmt='o',
                ms=10, elinewidth=2.5, capsize=5, capthick=2,
                color=color, zorder=3)
    ax.text(9.3, y, f'{point:+.2f}  [{low:+.2f}, {high:+.2f}]',
            va='center', ha='left', fontsize=11, color='#263942')
ax.axvline(0, color='#596B73', lw=1.2, ls='--')
ax.set_yticks(ys, ['SQuAD  ·  900 questions', 'DuoRC  ·  200 passages',
                    'DROP  ·  200 passages'])
ax.set_xlim(-16.5, 26)
ax.set_ylim(-.65, 2.65)
ax.set_xticks([-15, -10, -5, 0, 5, 10])
ax.grid(axis='x', color='#E4EAED', lw=.8)
ax.set_axisbelow(True)
ax.set_xlabel('LoRA EM change − Baseline EM change (percentage points)')
ax.set_title('Does LoRA lose fewer EM points? Paired 95% intervals',
             fontsize=15, fontweight='bold', pad=15)
fig.text(.49, .015, 'Positive favors LoRA. SQuAD CI resamples 45 articles; OOD CIs resample 200 passages each. '
         'OOD tests are exploratory.', ha='center', fontsize=9.2, color='#4D5E66')
fig.tight_layout(rect=(0, .06, 1, 1))
for ext in ['png', 'svg']:
    target = FIG / f'search_winner_paired_em_effects.{ext}'
    fig.savefig(target, dpi=250, bbox_inches='tight')
    if ext == 'svg':
        target.write_text('\n'.join(line.rstrip() for line in target.read_text().splitlines()) + '\n')
plt.close(fig)
print('Saved four figure files in', FIG)
