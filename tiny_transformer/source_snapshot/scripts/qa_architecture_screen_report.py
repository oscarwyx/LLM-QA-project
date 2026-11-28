"""Read-only aggregation and paired article bootstrap for architecture screen."""
import hashlib
import html
import json
import csv
import os
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/colab/architecture_screen_20261126'

def read(p):return json.loads(p.read_text()) if p.exists() else None

def contrast(base,variant):
    assert [r['qid'] for r in base]==[r['qid'] for r in variant]
    groups=sorted({r['title'] for r in base})
    delta=np.array([v['f1']-b['f1'] for b,v in zip(base,variant)])
    sums=np.array([sum(d for r,d in zip(base,delta) if r['title']==title) for title in groups])
    counts=np.array([sum(r['title']==title for r in base) for title in groups])
    rng=np.random.default_rng(261126);idx=rng.integers(len(groups),size=(5000,len(groups)))
    vals=sums[idx].sum(1)/counts[idx].sum(1)
    return {'delta_dev_f1_points':float(delta.mean()),
            'article_bootstrap_95_percentile_ci':np.quantile(vals,[.025,.975]).tolist(),
            'all_scores_zero_floor':all(r['f1']==0 for r in base+variant),
            'n_articles':len(groups),'n_questions':len(base),'replicates':5000,
            'interpretation':'Conditional on one training seed; excludes seed uncertainty and multiple-screen selection.'}

def main():
    rows=[];preds={};streams=[];lora_streams=[]
    for variant in ['baseline','rope','swiglu']:
        d=OUT/variant;p=read(d/'pretraining_protocol.json');pr=read(d/'pretraining_result.json')
        result=read(d/'result.json');lora=read(d/'lora_protocol.json')
        if not p:continue
        row={'variant':variant,'parameters':p['parameters'],'planned_pretraining_tokens':p['tokens'],
             'status':'complete' if result else 'lora_or_eval' if pr else 'pretraining',
             'initial_validation_nll':pr['initial_validation']['nll'] if pr else None,
             'final_validation_nll':pr['final_validation']['nll'] if pr else None,
             'pretrain_seconds':pr['seconds'] if pr else None,
             'adapter_parameters':lora['trainable_parameters'] if lora else None,
             'before_lora_dev_f1':result['before_lora_dev']['f1'] if result else None,
             'after_lora_dev_f1':result['after_lora_dev']['f1'] if result else None,
             'after_lora_dev_em':result['after_lora_dev']['em'] if result else None,
             'after_lora_train128_f1':result['after_lora_train128']['f1'] if result else None}
        rows.append(row);streams.append(p['selected_stream_sha256'])
        if result:
            assert result['frozen_base_unchanged'];lora_streams.append(result['data_order_sha256'])
            preds[variant]=read(d/'after_lora_dev.json')['predictions']
    assert len(set(streams))<=1 and len(set(lora_streams))<=1
    comparisons={v:contrast(preds['baseline'],preds[v]) for v in ['rope','swiglu'] if v in preds and 'baseline' in preds}
    parent=read(OUT/'existing68m_team_lora/result.json')
    parent_language=read(OUT/'existing68m_team_lora/language_validation.json')
    summary={'status':'complete' if len(preds)==3 else 'running','rows':rows,'contrasts':comparisons,
       'existing_checkpoint_control':parent,
       'existing_checkpoint_language_validation':parent_language,
       'shared_pretrain_stream_verified':len(set(streams))==1,'shared_lora_order_verified':len(set(lora_streams))==1,
       'data_manifest':read(OUT/'data_manifest.json'),'protocol':read(OUT/'screen_protocol.json'),
       'cautions':['Single seed and short 2M-token scratch training; not evidence of converged model quality.',
        'Historical development set; not a new untouched final test.',
        'SwiGLU changes both the FFN and the count of rank-8 LoRA parameters.',
        'Compare architectures inside this screen. Team Qwen scores use different data, tokenization and official weights.']}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
    if rows:
        with (OUT/'summary.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    if len(preds)==3:
        os.environ.setdefault('MPLCONFIGDIR',str(OUT/'.matplotlib'))
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,3,figsize=(14,4.3))
        colors=['#457b9d','#e9a23b','#2a9d8f']
        for row,color in zip(rows,colors):
            h=read(OUT/row['variant']/'pretraining_history.json')
            axes[0].plot([r['tokens']/1e6 for r in h],[r['loss'] for r in h],label=row['variant'],color=color)
        axes[0].set(xlabel='Pretraining targets (millions)',ylabel='Batch language-model loss',title='Same training batches')
        axes[0].legend(frameon=False)
        names=[r['variant'] for r in rows]
        vals=[r['final_validation_nll'] for r in rows]
        axes[1].bar(names,vals,color=colors)
        axes[1].set(title='Held-out language-model NLL',ylabel='NLL (lower is better)',ylim=(0,max(vals)*1.15))
        for i,v in enumerate(vals):axes[1].text(i,v+.03,f'{v:.3f}',ha='center')
        x=np.arange(3)
        train=[r['after_lora_train128_f1'] for r in rows];dev=[r['after_lora_dev_f1'] for r in rows]
        axes[2].bar(x-.18,train,.36,label='Train128',color='#9bbbd0')
        axes[2].bar(x+.18,dev,.36,label='Dev128',color='#457b9d')
        axes[2].set_xticks(x,names);axes[2].set(title='After team-recipe LoRA',ylabel='QA F1 (%)',ylim=(0,max(10,max(train+dev)*1.3+1)))
        axes[2].legend(frameon=False)
        for i,v in enumerate(dev):axes[2].text(i+.18,v+.2,f'{v:.2f}',ha='center',fontsize=9)
        for ax in axes:ax.spines[['top','right']].set_visible(False)
        fig.suptitle('68M scratch models | 2M pretraining tokens each | one seed | exploratory',fontsize=12)
        fig.tight_layout();fig.savefig(OUT/'comparison.png',dpi=170);fig.savefig(OUT/'comparison.pdf');plt.close(fig)
    cols=['variant','parameters','adapter_parameters','final_validation_nll','before_lora_dev_f1',
          'after_lora_dev_f1','after_lora_dev_em','after_lora_train128_f1','status']
    labels=['模型','参数量','LoRA参数','预训练验证NLL↓','LoRA前 dev F1','LoRA后 dev F1','LoRA后 dev EM','训练128题 F1','状态']
    def fmt(v):return '—' if v is None else f'{v:.3f}' if isinstance(v,float) else html.escape(str(v))
    table='<tr>'+''.join(f'<th>{s}</th>' for s in labels)+'</tr>'
    for row in rows:table+='<tr>'+''.join(f'<td>{fmt(row.get(c))}</td>' for c in cols)+'</tr>'
    notes='<ul>'+''.join('<li>'+html.escape(s)+'</li>' for s in summary['cautions'])+'</ul>'
    doc='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>Tiny 架构实验</title>
<style>body{font:16px system-ui;max-width:1250px;margin:40px auto;padding:0 24px;color:#203040}table{border-collapse:collapse;width:100%;font-size:14px}th,td{border-bottom:1px solid #ddd;padding:12px;text-align:left}th{background:#f0f4f8}pre{background:#f4f6f9;padding:18px;white-space:pre-wrap}li{margin:10px 0}</style>
<h1>68M 架构对照：原架构、RoPE、SwiGLU</h1>
<p>每组从随机初始化训练 2,000,000 token；同一语料顺序、原生 4k tokenizer、256 token 上下文。QA 使用固定 2,048/128 道训练/验证题，文章不重叠。</p>
<p>队友 LoRA 设置：r=8，alpha=16，dropout=0.05，Attention + MLP，LR=2e-4，2 epochs，effective batch=16；实际复用 PEFT 和队友评分函数。原始数据切分、提示模板和设备与队友的 Qwen 实验不同。</p>'''
    doc+=f'<p>实验状态：{summary["status"]}</p><table>{table}</table><h2>相对原架构的配对比较</h2>'
    if len(preds)==3 and max(r['after_lora_dev_f1'] for r in rows)<1:
        doc+='<p><b>解读：</b>RoPE 在本轮降低了语言模型验证 NLL；三个新模型的 QA 验证 F1 均低于 1，训练题也很弱。200 万 token 的从零预训练预算不足以给出可靠的下游架构排序，不能据此断言架构无效。配对区间仅反映本次训练所得模型在验证文章上的抽样波动，不包含训练种子的不确定性。</p>'
    if len(preds)==3:doc+='<img src="comparison.png" style="width:100%" alt="Pretraining loss and QA comparison">'
    doc+='<pre>'+html.escape(json.dumps(comparisons,indent=2,ensure_ascii=False))+'</pre>'+notes
    if parent:
        pp={k:parent[k] for k in ['before_lora_dev','after_lora_dev','after_lora_train128','frozen_base_unchanged']}
        pp['language_validation']=parent_language
        doc+='<h2>已有较充分预训练底座：相同 QA / LoRA 协议</h2><p>预训练历史不同，这是底座适应能力的补充检查，不能当作架构或单独训练时长的因果比较。</p><pre>'+html.escape(json.dumps(pp,indent=2,ensure_ascii=False))+'</pre>'
    if preds:
        sample=read(OUT/'qa_data.json')['dev'][:3]
        doc+='<h2>固定前三道验证题的输出</h2>'
        pp=read(OUT/'existing68m_team_lora/after_lora_dev.json')
        available=dict(preds)
        if pp:available['existing68m_team_lora']=pp['predictions']
        for r in sample:
            doc+='<p><b>'+html.escape(r['question'])+'</b><br>参考答案：'+html.escape(' / '.join(r['answers']))+'</p><ul>'
            for name,records in available.items():
                match=next(x for x in records if x['qid']==r['qid'])
                doc+='<li>'+html.escape(name)+': '+html.escape(repr(match['prediction']))+'</li>'
            doc+='</ul>'
    doc+='<p>原始日志、每题预测、协议和模型 checkpoint 均保存在同目录。</p></html>'
    (OUT/'report.html').write_text(doc)
    print(json.dumps({'status':summary['status'],'rows':rows,'contrasts':comparisons},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
