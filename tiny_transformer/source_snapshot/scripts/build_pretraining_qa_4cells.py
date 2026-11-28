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
for model, folder in [
    ('Self', EX / 'smol135_overnight_20261127/branches/extend_best/qa/scratch_2617245696'),
    ('Official', EX / 'smol135_nersc_20261126/qa/official_cuda'),
]:
    for seed in [17, 123, 2026]:
        result = read(folder / f'seed{seed}/result.json')
        protocol = read(folder / f'seed{seed}/protocol.json')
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
    lora=lora, lora_config=lora_config, budget=budget, branches=branches, full=full,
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
COLORS = {'train':'#236b8e', 'validation':'#d87535', 'self':'#d87535', 'official':'#236b8e'}
plt.rcParams.update({'font.size':11, 'figure.dpi':120, 'axes.spines.top':False,
                     'axes.spines.right':False, 'axes.titleweight':'bold',
                     'axes.labelcolor':'#233746', 'text.color':'#233746'})

def text(s): display(Markdown(s))
def heading(number, question, seconds):
    display(HTML(f'<div style="border-left:5px solid #236b8e;padding:8px 18px;margin:20px 0 14px;">'
                 f'<div style="color:#597181;font:600 12px sans-serif;letter-spacing:1px;">'
                 f'QUESTION {number} / 4 · {seconds} SECONDS</div>'
                 f'<h2 style="margin:6px 0;font-size:27px;line-height:1.25;">{html.escape(question)}</h2></div>'))
def answer(s):
    display(HTML('<div style="background:#eaf3f5;padding:12px 16px;border-radius:8px;margin:12px 0;">'
                 '<b>Answer.</b> '+s+'</div>'))
def details(title, body):
    display(HTML('<details style="margin:14px 0;color:#48606e;"><summary style="cursor:pointer;">'
                 +html.escape(title)+'</summary><div style="padding:10px 14px;font-size:14px;">'+body+'</div></details>'))
def table(headers, rows):
    return ('<table style="border-collapse:collapse;width:100%;font-size:15px;"><tr>'
            + ''.join(f'<th style="text-align:left;padding:8px;border-bottom:2px solid #b9cbd5;">{html.escape(str(h))}</th>' for h in headers)
            + '</tr>' + ''.join('<tr>'+''.join(f'<td style="padding:8px;border-bottom:1px solid #dce5ea;">{html.escape(str(v))}</td>' for v in row)+'</tr>' for row in rows) + '</table>')
def code_details(title, code, explanation=''):
    details(title, '<p>'+html.escape(explanation)+'</p><pre style="overflow:auto;background:#f2f5f7;padding:14px;">'+html.escape(code)+'</pre>')

text('# From Pretraining to QA\n**How does pretraining affect post-training QA performance?**')
heading(1, 'Can our tiny Transformer learn to continue a story?', 40)
text('**Experiment.** Next-token pretraining on TinyStories: **13.68M parameters**, '
     '**16 layers**, hidden width **256**, and a **4,000-token vocabulary**.')
story=DATA['story']
display(HTML('<div style="background:#f4f6f8;padding:16px 20px;border-radius:8px;">'
    '<b>Prompt</b><p style="margin:6px 0 16px;">'+html.escape(story['prompt']).replace('\n','<br>')+'</p>'
    '<b>Recorded greedy continuation</b><p style="margin:6px 0;">'
    +html.escape(story['output'].strip()).replace('\n','<br>')+'</p></div>'))
answer('The model produces a readable short continuation. <b>Does that make it ready to learn QA?</b>')
text('*This is a recorded illustrative example, not live generation. The continuation stops at its length cap.*')
code_details('Method & code: next-token training', """# Core objective used by the story model
x = tokens[:, :-1]
y = tokens[:, 1:]
logits, loss = model(x, y)  # causal decoder; cross-entropy on valid targets
optimizer.zero_grad(set_to_none=True)
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
optimizer.step()""", 'Training-loop schematic; the original architecture and AMP training scripts are included in source_snapshot. The displayed output is unchanged from the recorded checkpoint.')
text('**Next:** use a separate **135M model matched to SmolLM2 in architecture and tokenizer** for the controlled QA experiments.')
'''.replace('DATA_PLACEHOLDER', repr(json.dumps(data, ensure_ascii=False))), 'Language learning')


add(r'''
# Cell 2 — compute the comparison directly from all paired LoRA-seed results.
heading(2, 'Does the same LoRA recipe produce the same QA performance?', 55)
text('**Experiment.** Our pretrained 135M base versus **SmolLM2-135M Base**; '
     'same architecture/tokenizer, **2,048 SQuAD 1.1 training questions**, **128 validation questions**, '
     '**rank-8 LoRA**, **2 epochs**, and **3 paired LoRA seeds**.')
fig,ax=plt.subplots(figsize=(9,3.8),layout='constrained')
means={}
for i,model in enumerate(['Self','Official']):
    scores=np.array([r['validation_f1'] for r in DATA['lora'] if r['model']==model])
    means[model]=scores.mean()
    ax.bar(i,scores.mean(),width=.5,color=COLORS[model.lower()],alpha=.85)
    ax.errorbar(i,scores.mean(),yerr=scores.std(ddof=1),fmt='none',color='#233746',capsize=5)
    ax.scatter(i+np.array([-.06,0,.06]),scores,color='#233746',s=22,zorder=3)
    ax.text(i,scores.mean()+4.5,f'{scores.mean():.2f}',ha='center',fontsize=15,weight='bold')
ax.set(xticks=[0,1],xticklabels=['Our pretrained 135M','SmolLM2-135M Base'],
       ylabel='Post-LoRA validation F1',ylim=(0,80),title='Same downstream recipe; different starting models')
ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True);plt.show()
answer(f'Validation F1 is <b>{means["Self"]:.2f} vs {means["Official"]:.2f}</b> '
       f'— a <b>{means["Official"]-means["Self"]:.2f}-point gap</b>. Matching size and LoRA settings is not enough.')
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
heading(3, 'How does the pretraining token budget affect later QA?', 75)
text('**Experiment.** Hold the 135M architecture, corpus pool, data order and training recipe fixed. '
     'Compare **six checkpoints on one pretraining trajectory**, each followed by the same three-seed LoRA protocol.')
rows=sorted(DATA['budget'],key=lambda r:r['tokens'])
tokens=np.array([r['tokens']/1e6 for r in rows])
fig,axes=plt.subplots(1,2,figsize=(11.5,3.8),layout='constrained')
axes[0].plot(tokens,[r['lm_nll'] for r in rows],'o-',color='#695b9a',linewidth=2)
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
    label='Self (2.62B tokens)' if own else 'Official SmolLM2'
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
axes[0].set(title='Training fit catches up; validation gap persists',ylabel='F1 (0–100)',ylim=(-2,107))
axes[1].set(title='Both bases show a growing loss gap',ylabel='QA cross-entropy (answer + EOS)')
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
''', 'Training fit and generalization')

assert len(cells) == 4
for cell in cells:
    ast.parse(cell.source)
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
