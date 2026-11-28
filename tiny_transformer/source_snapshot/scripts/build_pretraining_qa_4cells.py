"""Build the four-question presentation notebook from completed experiments.

No model training, inference, network calls, or sealed-test access. The notebook
embeds the small result tables so it can redraw its figures without this repo.
"""
from pathlib import Path
import ast
import hashlib
import html
import json
import shutil

import nbformat

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / 'output/experiments'
OUT = ROOT / 'output/llm_project/pretraining_qa_4cells'
OUT.mkdir(parents=True, exist_ok=True)
sources = {}


def read(path):
    raw = path.read_bytes()
    sources[str(path.relative_to(ROOT))] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw)


def source_text(path):
    raw = path.read_bytes()
    sources[str(path.relative_to(ROOT))] = hashlib.sha256(raw).hexdigest()
    return raw.decode()


story_path = EX / '20261114_235827_story_depth16'
story_manifest = read(story_path / 'manifest.json')
generations = read(story_path / 'generations.json')
last_step = max(r['step'] for r in generations)
story = next(r for r in generations if r['step'] == last_step
             and r['qid'] == 'story_dev_0' and r['decoding'] == 'greedy')
story = {k: v for k, v in story.items() if k != 'output_ids'}

lora = []
lora_before = []
for model, folder in [
    ('Self', EX / 'smol135_overnight_20261127/branches/extend_best/qa/scratch_2617245696'),
    ('Official', EX / 'smol135_nersc_20261126/qa/official_cuda'),
]:
    base = read(folder / 'base_metrics.json')
    before = read(folder / 'before_lora_dev.json')
    assert base['qa'] == before['metrics'] and base['qa']['n'] == 128
    before_qids = [r['qid'] for r in before['predictions']]
    assert abs(sum(r['f1'] for r in before['predictions']) / 128 - base['qa']['f1']) < 1e-10
    lora_before.append(dict(model=model, validation_f1=base['qa']['f1'],
                            validation_em=base['qa']['em'], n=128,
                            evaluation='One greedy evaluation of the unchanged pretrained base'))
    for seed in [17, 123, 2026]:
        result = read(folder / f'seed{seed}/result.json')
        protocol = read(folder / f'seed{seed}/protocol.json')
        after = read(folder / f'seed{seed}/dev.json')
        assert [r['qid'] for r in after['predictions']] == before_qids
        assert after['metrics'] == result['dev']
        assert result['frozen_base_unchanged'] and result['merge_max_abs'] < .002
        lora.append(dict(model=model, seed=seed, validation_f1=result['dev']['f1'],
                         train128_f1=result['train128']['f1'], steps=result['steps'],
                         qa_sha256=protocol['qa_sha256'], order_sha256=result['order_sha256']))
assert len({r['qa_sha256'] for r in lora}) == 1
for seed in [17, 123, 2026]:
    assert len({r['order_sha256'] for r in lora if r['seed'] == seed}) == 1
lora_config = protocol['team_hparams']

budget_summary = read(EX / 'smol135_budget_coherence_20261127/summary.json')
budget_plan = read(EX / 'smol135_budget_coherence_20261127/plan.json')
budget = [{k: r[k] for k in ['seed', 'step', 'tokens', 'lm_nll', 'f1', 'f1_lora_sd']}
          for r in budget_summary['rows']]
assert len(budget) == 6 and {r['seed'] for r in budget} == {101}
branches = []
for name, label, lr in [
    ('repeat_data', 'Repeated pool', .0006),
    ('fresh_data', 'Fresh pool', .0006),
    ('learning_rate', 'Fresh pool + higher LR', .003),
]:
    folder = EX / 'smol135_overnight_20261127/branches' / name / 'qa/scratch_1342177280'
    vals = [read(folder / f'seed{s}/result.json')['dev']['f1'] for s in [17, 123, 2026]]
    branches.append(dict(label=label, peak_lr=lr, validation_f1=vals,
                         total_tokens=1342177280, added_tokens=268435456))

# Earlier completed screens are kept separate because their protocols differ.
architecture = read(ROOT / 'output/colab/architecture_screen_20261126/summary.json')
assert architecture['status'] == 'complete'
capacity = read(EX / 'pretrain_5x_pilot_20261116/summary.json')
study = ROOT / 'output/colab/pretrain_factor_study'
corpus = read(study / 'corpus_replication_analysis.json')
duration = read(study / 'duration_diversity_analysis.json')
packing = read(study / 'bos_wiki2m_contrasts.json')
old_lr = read(study / 'v4_screening_protocol.json')
factor_screens = dict(
    architecture=architecture['rows'],
    capacity=capacity['results'],
    corpus=corpus['pairs'],
    duration=[dict(label=r['label'], tokens=r['tokens'],
                   validation_f1=r['snapshot']['dev']['f1']) for r in duration['runs']],
    formatting=[
        dict(label='Packed text windows', validation_f1=packing['packed2M']['candidate']['dev']['f1']-packing['packed2M']['f1_delta']),
        dict(label='Preserved document boundaries', validation_f1=packing['packed2M']['candidate']['dev']['f1']),
    ],
    old_learning_rates=[r['lr'] for r in old_lr['arms']],
)

full_plan = read(EX / 'smol135_fullsft_diagnostic_20261128/plan.json')
full = []
for model in ['scratch', 'official']:
    for lr in ['1e-05', '5e-05']:
        result = read(EX / 'smol135_fullsft_diagnostic_20261128/runs' / f'{model}_lr{lr}' / 'result.json')
        assert result['steps'] == 1024 and result['source_unchanged'] and not result['smoke']
        snapshots = []
        for row in result['snapshots']:
            s = dict(step=row['step'], train_loss=row['train']['ce'],
                     validation_loss=row['validation']['ce'],
                     train_f1=row['train128_f1']['f1'], validation_f1=row['validation_f1']['f1'])
            if 'train2048_f1' in row:
                s['train2048_f1'] = row['train2048_f1']['f1']
            snapshots.append(s)
        full.append(dict(model=model, lr=float(lr), snapshots=snapshots,
                         order_sha256=result['order_sha256']))
assert len({r['order_sha256'] for r in full}) == 1
assert full_plan['qa_sha256'] == lora[0]['qa_sha256']

# Preserve the original implementation alongside the results notebook.
# These historical scripts require the original checkpoints/data/runtime;
# opening or running the presentation notebook never invokes them.
code_files = [
    'scripts/qa_smol135_control.py', 'scripts/qa_smol135_eval_recovery.py',
    'scripts/qa_smol135_budget_run.py', 'scripts/qa_smol135_fullsft_diagnostic.py',
    'scripts/qa_prepare_natural_diversity.py',
    'scripts/qa_story_language_iteration.py', 'scripts/qa_story_depth16_iteration.py',
    'scripts/qa_story_consolidation.py',
    'scripts/qa_architecture_screen.py', 'scripts/qa_architecture_screen_report.py',
    'output/colab/teammate_repo_review_20261126/LLM-generalization/training/src/genqa/engine.py',
    'output/colab/teammate_repo_review_20261126/LLM-generalization/training/src/genqa/budget.py',
    'output/colab/teammate_repo_review_20261126/LLM-generalization/training/src/genqa/__init__.py',
]
for rel in code_files:
    source_text(ROOT / rel)
    target = OUT / 'source_snapshot' / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / rel, target)
story_nb = read(story_path / 'tiny_transformer_language_playground.ipynb')
architecture = next(''.join(c['source']) for c in story_nb['cells']
                    if c['cell_type'] == 'code' and 'class GPT(' in ''.join(c['source']))
architecture_source = ('# Extracted unchanged from the recorded story notebook.\n'
                       'import math\nfrom dataclasses import dataclass\nimport torch\n'
                       'from torch import nn\nfrom torch.nn import functional as F\n\n' + architecture)
(OUT / 'source_snapshot/tiny_transformer_architecture.py').write_text(architecture_source)
ast.parse(architecture_source)

data = dict(
    story=story, story_model=story_manifest['model'],
    story_parameters=story_manifest['config']['parameters'],
    story_unique_tokens=story_manifest['unique_training_target_tokens'],
    lora=lora, lora_before=lora_before, lora_config=lora_config, budget=budget, branches=branches, full=full,
    factor_screens=factor_screens,
    self_pretraining_tokens=2617245696,
    budget_corpus_tokens=budget_plan['pretraining']['unique_corpus_tokens'],
    protocol=dict(train_questions=2048, validation_questions=128,
                  parameters=134515008, tokenizer='SmolLM2-135M',
                  dataset='SQuAD 1.1, fixed local article-disjoint subset',
                  lora_seeds=[17, 123, 2026], full_sft_seed=17),
)
(OUT / 'evidence.json').write_text(json.dumps(data, indent=2, ensure_ascii=False))
(OUT / 'source_manifest.json').write_text(json.dumps(sources, indent=2))

cells = []


def add(code, title):
    c = nbformat.v4.new_code_cell(code.strip())
    c.metadata.update(jupyter={'source_hidden': True}, collapsed=True,
                      slideshow={'slide_type': 'slide'}, title=title)
    cells.append(c)


add(r'''
# Cell 1 — readable language is the starting point, not the end goal.
import json, html, os
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display, HTML, Markdown
get_ipython().run_line_magic('matplotlib', 'inline')

# Completed experiment records are embedded: Run All needs no GPU or downloads.
DATA = json.loads(DATA_PLACEHOLDER)
COLORS = {'train':'#8393a7', 'validation':'#196b78', 'self':'#8393a7', 'official':'#196b78'}
plt.rcParams.update({'font.size':12, 'figure.dpi':120, 'axes.spines.top':True,
                     'axes.spines.right':True, 'axes.titleweight':'normal',
                     'axes.labelcolor':'black', 'text.color':'black'})

def text(s): display(Markdown(s))
def heading(number, question, seconds):
    display(Markdown(f'## {number}. {question}'))
def answer(s):
    display(Markdown('**Result.** '+s.replace('<b>','**').replace('</b>','**')))
def details(title, body):
    display(HTML('<details style="margin:14px 0;color:#48606e;"><summary style="cursor:pointer;">'
                 +html.escape(title)+'</summary><div style="padding:10px 14px;font-size:14px;">'+body+'</div></details>'))
def table(headers, rows):
    return ('<table><tr>' + ''.join(f'<th>{html.escape(str(h))}</th>' for h in headers)
            + '</tr>' + ''.join('<tr>'+''.join(f'<td>{html.escape(str(v))}</td>' for v in row)+'</tr>' for row in rows) + '</table>')
def code_details(title, code, explanation=''):
    details(title, '<p>'+html.escape(explanation)+'</p><pre style="overflow:auto;background:#f2f5f7;padding:14px;">'+html.escape(code)+'</pre>')

text('# From Pretraining to QA\n**How does pretraining affect post-training QA performance?**')
heading(1, 'Does the pretrained Transformer have basic language ability?', 40)
text('**Experiment.** Next-token pretraining on TinyStories: **13.68M parameters**, '
     '**16 layers**, hidden width **256**, and a **4,000-token vocabulary**.')
story=DATA['story']
text('**Prompt**\n\n'+story['prompt'])
text('**Recorded greedy continuation**\n\n'+story['output'].strip())
answer('The model produces a readable short continuation, showing basic language-generation ability in this example.')
text('*This is a recorded illustrative example, not live generation. The continuation stops at its length cap.*')
code_details('Method & code: next-token training', """# Core objective used by the story model
x = tokens[:, :-1]
y = tokens[:, 1:]
logits, loss = model(x, y)  # causal decoder; cross-entropy on valid targets
optimizer.zero_grad(set_to_none=True)
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
optimizer.step()""", 'Training-loop schematic; the original architecture and AMP training scripts are included in source_snapshot. The displayed output is unchanged from the recorded checkpoint.')
'''.replace('DATA_PLACEHOLDER', repr(json.dumps(data, ensure_ascii=False))), 'Language learning')


add(r'''
# Cell 2 — compute the comparison directly from all paired LoRA-seed results.
heading(2, 'How well do different pretrained models adapt to the same post-training?', 55)
text('**Experiment.** Our pretrained 135M base versus **SmolLM2-135M Base**; '
     'same architecture/tokenizer, **2,048 SQuAD 1.1 training questions**, **128 validation questions**, '
     '**rank-8 LoRA**, **2 epochs**, and **3 paired LoRA seeds**.')
fig,ax=plt.subplots(figsize=(9,4.2),layout='constrained')
means={}
for i,model in enumerate(['Self','Official']):
    scores=np.array([r['validation_f1'] for r in DATA['lora'] if r['model']==model])
    before=next(r['validation_f1'] for r in DATA['lora_before'] if r['model']==model)
    means[model]=scores.mean()
    label='Our pretrained 135M' if model=='Self' else 'Official SmolLM2-135M'
    color=COLORS[model.lower()]
    ax.plot([0,1],[before,scores.mean()],'o-',linewidth=2.2,markersize=7,color=color,label=label)
    ax.errorbar(1,scores.mean(),yerr=scores.std(ddof=1),fmt='none',color=color,capsize=5)
    ax.scatter(1+np.array([-.025,0,.025]),scores,color=color,s=20,zorder=3,alpha=.65)
    ax.annotate(f'{before:.2f}',(0,before),xytext=(-10,-2 if model=='Self' else 10),
                textcoords='offset points',ha='right',color=color)
    ax.annotate(f'{scores.mean():.2f}',(1,scores.mean()),xytext=(12,0),
                textcoords='offset points',va='center',color=color,weight='bold')
ax.set(xticks=[0,1],xticklabels=['Before LoRA','After the same LoRA training'],xlim=(-.13,1.18),
       ylabel='QA validation F1',ylim=(0,80),title='QA performance before and after identical LoRA training')
ax.legend(loc='upper left',fontsize=10)
ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True);plt.show()
text('*Before: one greedy evaluation per pretrained base. After: mean of three paired LoRA seeds; '
     'error bars show sample SD. Both stages use exactly the same 128 validation questions and generation settings.*')
comparison=[]
for model in ['Self','Official']:
    before=next(r['validation_f1'] for r in DATA['lora_before'] if r['model']==model)
    comparison.append(['Our pretrained 135M' if model=='Self' else 'Official SmolLM2-135M',
                       f'{before:.2f}',f'{means[model]:.2f}',f'+{means[model]-before:.2f}'])
display(HTML(table(['Pretrained model','Before LoRA F1','After LoRA F1','Gain (F1 points)'],comparison)))
answer('Our model improves from <b>4.45 to 30.25 F1</b>; official SmolLM2 improves from '
       '<b>7.32 to 64.49 F1</b>. The same LoRA training produces different gains from different pretrained starting points.')
text('**Next question:** which aspect of pretraining produces a clear downstream trend?')
code_details('Method & code: fixed LoRA configuration', """LoraConfig(
    r=8, lora_alpha=16, lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    bias="none", task_type="CAUSAL_LM",
)
# Same for each base: 2 epochs, LR 2e-4, effective batch 16,
# answer + EOS loss, seeds 17 / 123 / 2026; greedy QA generation.""",
    'Team-derived LoRA settings; this experiment uses a local SQuAD 1.1 split and a plain QA prompt, not the team Qwen chat template or an MRQA split.')
details('Experimental scope', '<p>Bars show the mean; dots are the three LoRA seeds; error bars are sample SD. '
        'These are downstream seeds, not independent pretraining runs. Our selected base has processed 2.62B tokens '
        'and is a separate continued-pretraining branch from the trajectory in Question 3. '
        'The 128-question validation set has been used in prior exploration; it is not an untouched test set.</p>')
''', 'Matched LoRA comparison')


add(r'''
# Cell 3 — all six completed budgets, without selecting favorable checkpoints.
heading(3, 'Which pretraining factors affect post-training performance?', 75)
text('**Experiment.** Hold the 135M architecture, corpus pool, data order and training recipe fixed. '
     'Compare **six checkpoints on one pretraining trajectory**, each followed by the same three-seed LoRA protocol.')
rows=sorted(DATA['budget'],key=lambda r:r['tokens'])
tokens=np.array([r['tokens']/1e6 for r in rows])
fig,axes=plt.subplots(1,2,figsize=(11.5,3.8),layout='constrained')
axes[0].plot(tokens,[r['lm_nll'] for r in rows],'o-',color=COLORS['self'],linewidth=2)
axes[0].set(title='Language loss improves',ylabel='Held-out language cross-entropy')
axes[1].errorbar(tokens,[r['f1'] for r in rows],yerr=[r['f1_lora_sd'] for r in rows],
                fmt='o-',capsize=4,color=COLORS['self'],linewidth=2)
axes[1].set(title='Post-LoRA QA improves overall',ylabel='Validation F1 (mean ± SD)')
for ax in axes:
    ax.set_xscale('log',base=2);ax.set_xticks(tokens,[f'{v:.0f}' for v in tokens])
    ax.set_xlabel('Processed pretraining tokens (millions)');ax.grid(alpha=.18)
plt.show()
answer(f'From <b>{tokens[0]:.1f}M to {tokens[-1]:.1f}M processed tokens</b>, '
       f'language CE drops from <b>{rows[0]["lm_nll"]:.2f} to {rows[-1]["lm_nll"]:.2f}</b>, '
       f'while post-LoRA validation F1 rises from <b>{rows[0]["f1"]:.2f} to {rows[-1]["f1"]:.2f}</b>.')
text('**Course connection:** more pretraining can provide a better starting point for downstream learning.\n\n'
     '*Budget means processed tokens: this run reuses a fixed 300M-token corpus. It does not isolate the effect of adding unique data.*')
text('**Other completed QA comparisons.** Each panel is a separate controlled comparison; '
     'compare settings within a panel, not absolute scores across different models and protocols.')
fig,axes=plt.subplots(2,2,figsize=(11.5,8),layout='constrained')
def score_line(ax, labels, groups, title, ylim):
    means=np.array([np.mean(v) for v in groups])
    ax.plot(range(len(groups)),means,'o-',color=COLORS['self'],linewidth=2,markersize=6)
    for i, values in enumerate(groups):
        values=np.array(values,dtype=float)
        if len(values)>1:
            ax.errorbar(i,values.mean(),yerr=values.std(ddof=1),fmt='none',color=COLORS['self'],capsize=4)
            ax.scatter(i+np.linspace(-.03,.03,len(values)),values,color=COLORS['self'],s=16,alpha=.5,zorder=3)
        top=max(values.max(),values.mean()+(values.std(ddof=1) if len(values)>1 else 0))
        ax.text(i,top+ylim*.035,f'{values.mean():.2f}',ha='center',fontsize=11)
    ax.set(xticks=range(len(labels)),xticklabels=labels,title=title,
           ylabel='Post-LoRA validation F1',ylim=(0,ylim),xlabel='Pretraining setting',
           xlim=(-.2,len(labels)-.8))
    ax.tick_params(axis='x',labelsize=10)
    ax.grid(alpha=.18);ax.set_axisbelow(True)
br=DATA['branches']; fs=DATA['factor_screens']
score_line(axes[0,0],['Reuse existing\ncorpus','Use fresh\ncorpus'],
           [br[0]['validation_f1'],br[1]['validation_f1']],
           'Corpus reuse: 135M, +268M tokens',27)
score_line(axes[0,1],['Learning rate\n0.0006','Learning rate\n0.003'],
           [br[1]['validation_f1'],br[2]['validation_f1']],
           'Learning rate: same fresh corpus',27)
score_line(axes[1,0],['Original\nTransformer','Rotary positions\n(RoPE)','Gated MLP\n(SwiGLU)'],
           [[r['after_lora_dev_f1']] for r in fs['architecture']],
           'Architecture: ~68M, 2M tokens',1.3)
score_line(axes[1,1],['Story\ncontinuation','Wikipedia\ncontinuation'],
           [[r['stories']['f1'] for r in fs['corpus']],[r['wiki']['f1'] for r in fs['corpus']]],
           'Corpus domain: 68M, +2M tokens',9)
plt.show()
text('**Readout.** For 135M, fresh versus reused text gives **15.11 vs 17.32 F1**; '
     'raising the learning rate on fresh text gives **18.14 vs 15.11 F1** '
     '(three LoRA seeds each). The architecture screen remains below **1 F1** after only 2M '
     'pretraining tokens, so it cannot establish an architecture ranking for trained models. '
     'Wikipedia continuation outperforms story continuation in all three early paired runs '
     '(mean **5.11 vs 2.41 F1**).')
text('*Upper panels: same 135M parent and 2,048-question, two-epoch LoRA. '
     'Architecture: randomly initialized ~68M models, same 2,048-question LoRA; '
     'SwiGLU also changes the number of adapter parameters. Domain: the same early 68M parent, '
     '320-question, 500-step LoRA. Connected circles are means, faint dots are repeats, '
     'and error bars are sample SD. On categorical axes, lines only link the measured alternatives.*')

text('**Earlier capacity and data-processing screens.** These complete the factor overview; '
     'the capacity panel measures language loss only, while the other panels measure QA transfer.')
fig,axes=plt.subplots(2,2,figsize=(11.5,8),layout='constrained')
cap=fs['capacity']; xx=np.array([13.680896,68.261376])
for j,(unique,label,color) in enumerate([(874050,'0.87M unique tokens',COLORS['self']),
                                       (4372116,'4.37M unique tokens',COLORS['official'])]):
    rs=sorted([r for r in cap if r['unique_target_tokens']==unique],key=lambda r:r['parameters'])
    vals=[r['same_source_dev_nll'] for r in rs]
    axes[0,0].plot(xx,vals,'o-',linewidth=2,label=label,color=color)
    for x,v in zip(xx,vals): axes[0,0].annotate(f'{v:.2f}',(x,v),xytext=(0,10 if j==0 else -17),
                                              textcoords='offset points',ha='center',fontsize=10,color=color)
axes[0,0].set(xticks=xx,xticklabels=['13.7','68.3'],ylim=(1.8,2.9),xlim=(5,77),
              title='Capacity × unique data: 4.37M processed tokens',ylabel='Language cross-entropy (lower is better)',
              xlabel='Model parameters (millions)')
axes[0,0].legend(fontsize=9,loc='upper right')
duration=fs['duration']
score_line(axes[0,1],['Smaller corpus\n7,875 windows','Broader corpus\n125,453 windows'],
           [[r['validation_f1']] for label in ['new_small','new_large']
            for r in duration if r['label']==label and r['tokens']==20000000],
           'Corpus coverage: 68M, +20M tokens',6)
score_line(axes[1,0],['Packed text\nwindows','Preserved document\nboundaries'],
           [[r['validation_f1']] for r in fs['formatting']],
           'Formatting: 68M, +2M Wikipedia tokens',7)
for name,label,color in [('lr_high','Learning rate 0.0001',COLORS['self']),
                         ('lr_low','Learning rate 0.00002',COLORS['official'])]:
    rs=sorted([r for r in duration if r['label']==name],key=lambda r:r['tokens'])
    axes[1,1].plot([r['tokens']/1e6 for r in rs],[r['validation_f1'] for r in rs],
                   'o-',label=label,color=color,linewidth=2)
axes[1,1].set(title='Earlier learning-rate check: 68M',xlabel='Additional pretraining tokens (millions)',
              ylabel='Post-LoRA validation F1',ylim=(0,7),xticks=[2,10,20])
axes[1,1].legend(fontsize=9)
for ax in axes.flat:
    ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
plt.show()
text('*Capacity: one scratch-pretraining seed, matched processed-token budget, no QA evaluation. '
     'Remaining panels: early 68M base with fixed 320-question, 500-step LoRA, one paired run per setting. '
     'Formatting changes both boundaries and sampling. Corpus coverage differs in pool size and repetition.*')
answer('Pretraining token budget gives the clearest downstream trend in our main 135M study. '
       'Corpus domain also changes early QA transfer; the other short screens give smaller, mixed, '
       'or near-zero QA changes. They do not show that these factors are universally unimportant.')
details('Secondary screens: data freshness and learning rate',
    table(['Same parent + 268M processed tokens','Peak LR','Validation F1 (3-seed mean)'],[
        [r['label'],f'{r["peak_lr"]:.0e}',f'{np.mean(r["validation_f1"]):.2f}'] for r in DATA['branches']])+
    '<p>These short continuation variants produced smaller changes and did not close the reference gap. '
    'They do not establish that other hyperparameters are generally unimportant. This screen is a separate branch, '
    'not extra points on the plotted trajectory.</p>')
code_details('Method & code: controlled checkpoint comparison', """# Analysis of the completed six-checkpoint trajectory
rows = sorted(DATA["budget"], key=lambda row: row["tokens"])
x = [row["tokens"] for row in rows]
y = [row["f1"] for row in rows]         # average of 3 fixed LoRA seeds
sd = [row["f1_lora_sd"] for row in rows]
plt.errorbar(x, y, yerr=sd, fmt="o-")
# Architecture, data pool, LR schedule and LoRA recipe are held fixed.""",
    'The original distributed pretraining implementation is included as qa_smol135_budget_run.py. Only pretraining seed 101 completed all six budgets; checkpoints are related observations, not six independent runs.')
text('**Next:** does the remaining QA gap reflect approximation, optimization, or generalization?')
''', 'Pretraining budget')


add(r'''
# Cell 4 — the requested actual-training figure, with no connectivity plots.
heading(4, 'Approximation, optimization, or generalization?', 110)
text('**Conclusion from our experiment: the remaining QA gap is a generalization gap.** '
     'Both models nearly fit the training set, but their validation performance remains very different.')
text('**Matched post-training budget.** Compare our more extensively pretrained **135M base '
     '(2.62B processed tokens)** with **SmolLM2-135M Base**. Train **all parameters** for '
     '**8 epochs / 1,024 steps**, with the same **2,048 QA questions, data order, batch 16, '
     'LR 5e-5, seed 17**, and 26-step warmup followed by a constant LR. '
     'This is full SFT, not extended LoRA; the pretraining budgets are not matched.')
matched=[r for r in DATA['full'] if r['lr']==5e-5]
assert len(matched)==2 and len({r['order_sha256'] for r in matched})==1
assert len({tuple(s['step'] for s in r['snapshots']) for r in matched})==1
fig,axes=plt.subplots(1,2,figsize=(12,4.4),layout='constrained')
for r in matched:
    own=r['model']=='scratch'
    label='Our pretrained model' if own else 'Official SmolLM2'
    color=COLORS['self'] if own else COLORS['official']
    ss=r['snapshots'];steps=[s['step'] for s in ss]
    for split,style,marker in [('train','--','s'),('validation','-','o')]:
        for ax,metric in zip(axes,['f1','loss']):
            ax.plot(steps,[s[f'{split}_{metric}'] for s in ss],linestyle=style,marker=marker,
                    color=color,linewidth=2.2,markersize=5,alpha=.8 if split=='train' else 1,
                    label=f'{label} — {split}')
    axes[0].annotate(f'{ss[-1]["validation_f1"]:.1f}',
                     (steps[-1],ss[-1]['validation_f1']),xytext=(-7,9),
                     textcoords='offset points',ha='right',color=color,weight='bold')
axes[0].set(title='Training and validation F1',ylabel='F1 (0–100)',ylim=(-2,107))
axes[1].set(title='Training and validation loss',ylabel='QA cross-entropy (answer + EOS)')
for ax in axes:
    ax.set_xlabel('Full-SFT optimizer step (matched budget)');ax.grid(alpha=.18);ax.legend(fontsize=8.3)
plt.show()
text('*Color = pretrained base; dashed squares = training; solid circles = validation. '
     'F1 uses the same fixed 128 training / 128 validation questions; loss uses all 2,048 training / 128 validation questions.*')
answer('Both models reach <b>nearly 100 training F1</b>, but validation F1 remains about '
       '<b>35 vs 67</b>. <b>The remaining difference is in generalization.</b>')
display(HTML(table(['Same full-SFT setting, final checkpoint','Training F1 (all 2,048)','Validation F1 (128)'],[
    ['Our pretrained 135M' if r['model']=='scratch' else 'SmolLM2-135M Base',
     f'{r["snapshots"][-1]["train2048_f1"]:.2f}',f'{r["snapshots"][-1]["validation_f1"]:.2f}'] for r in matched])))
text('### What this tells us about pretraining\n**Pretraining affects how well the model generalizes after '
     'post-training. Fitting the same QA training set does not erase the difference between pretrained starting points.**')
details('Course connection & limits',
    '<p><b>Course reference:</b> Lecture 1, slides 36–37: empirical versus population risk and '
    'the three fundamental challenges in learning.</p>'
    '<p><b>Approximation, optimization, and generalization:</b> the full-SFT comparison uses the same architecture '
    'and permits all weights to change, so the two models have the same function class. Both nearly interpolate '
    'the training set, while validation performance remains different. This is an empirical diagnosis, not '
    'a numerical decomposition of population approximation, optimization, and generalization errors. '
    'The fixed-base LoRA comparison alone cannot separate restricted adaptation capacity from optimization.</p>'
    '<p>The result is consistent with an initialization-dependent implicit bias: different pretrained starting '
    'points can lead to low-training-loss solutions with different validation performance. We have not identified '
    'the internal mechanism, proved a bad local minimum, or established an immutable performance ceiling.</p>'
    '<p>The plot shows the completed 8-epoch run, not a proof of convergence or an unlimited-training result. '
    'The self model here is the more mature 2.62B-token checkpoint from Question 2, not an early low-budget checkpoint. '
    'The matched full-SFT reference uses the same LR/data/seed; it is separate from the LoRA comparison in Question 2. '
    'One full-SFT seed and a small, repeatedly examined validation set limit the conclusion.</p>')
details('All prespecified full-SFT runs',table(['Base','LR','Final training loss','Full training F1','Validation F1'],[
    ['Self' if r['model']=='scratch' else 'Official',f'{r["lr"]:.0e}',
     f'{r["snapshots"][-1]["train_loss"]:.6f}',f'{r["snapshots"][-1]["train2048_f1"]:.2f}',
     f'{r["snapshots"][-1]["validation_f1"]:.2f}'] for r in DATA['full']]))
code_details('Method & code: full-parameter SFT', """# Core update; exact experiment implementation is in source_snapshot.
model.requires_grad_(True)
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)
# Loss supervises answer + EOS tokens; context/question tokens are masked.
loss = answer_token_cross_entropy(model, batch)
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
optimizer.step()
# At fixed steps: evaluate both training and validation; never stop on validation.""",
    'Training-loop schematic. The exact batch weighting, warmup, gradient accumulation and fixed snapshots are implemented in qa_smol135_fullsft_diagnostic.py and qa_smol135_control.py.')
text('*Presentation notebook: four executable result-analysis cells; all figures use recorded runs. '
     'Run All redraws the results without training, downloading models, or accessing an unseen test set.*')
text('**My hypothesis:** insufficient pretraining data may bias subsequent post-training toward '
     'parameter solutions with poorer generalization.')
''', 'Training fit and generalization')

assert len(cells) == 4
for cell in cells:
    # Keep the presentation as plain notebook prose and plots. Detailed methods,
    # all prespecified runs and original source remain in the report/data bundle.
    tree = ast.parse(cell.source)
    omit = {'details', 'code_details'}
    tree.body = [n for n in tree.body
                 if not (isinstance(n, ast.FunctionDef) and n.name in omit)
                 and not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
                          and isinstance(n.value.func, ast.Name) and n.value.func.id in omit)]
    cell.source = ast.unparse(tree)
    assert 'Bezier' not in cell.source and 'Bézier' not in cell.source
nb = nbformat.v4.new_notebook(cells=cells, metadata={
    'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
    'language_info': {'name': 'python', 'version': '3'},
    'title': 'From Pretraining to QA — Four Questions',
    'presentation_seconds': 280,
    'source_sha256': sources,
    'execution_policy': 'Results-only: embedded recorded metrics; no training, downloads or test-set access.',
})
nbformat.validate(nb)
path = OUT / 'pretraining_qa_4cells.ipynb'
nbformat.write(nb, path)
shutil.copy2(__file__, OUT / 'source_snapshot/scripts/build_pretraining_qa_4cells.py')
print(path)
print('Exactly four code cells; completed evidence embedded; original source snapshot included.')
