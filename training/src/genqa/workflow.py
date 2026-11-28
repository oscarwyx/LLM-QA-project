"""公开原料 → 数据划分 → Baseline → Prompting → LoRA 联合搜索 → 对比报告。

Notebook 与命令行共用这些函数。每次 run 建立独立目录，不读取旧实验成绩。
"""
from __future__ import annotations
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

from . import engine
from .budget import select_training_rows
from .data import prepare_data
from .runtime import configure_reproducibility, resolve_model, environment_info


def read_config(path='configs/experiment.json'):
    path = Path(path).expanduser().resolve()
    config = engine.load_json(path)
    if config['schema_version'] != 1:
        raise ValueError('不支持的配置版本')
    if config['model']['model_id'] != engine.MODEL_ID or config['model']['revision'] != engine.MODEL_REVISION:
        raise ValueError('本项目固定 Qwen3-0.6B 及提交版本')
    root = path.parent.parent
    canonical_model = engine.load_json(root/'configs/experiment.json')['model']
    if config['model'] != canonical_model:
        raise ValueError('备用配置必须保留固定模型及文件校验清单；只修改训练/数据/运行参数')
    return root, config


def resolve_path(root, value):
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (Path(root)/path).resolve()


def new_run(root, config, smoke=False):
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    path = resolve_path(root, config['paths']['runs']) / (('smoke_joint_' if smoke else 'joint_') + stamp)
    path.mkdir(parents=True, exist_ok=False)
    engine.save_json(path/'status.json', {'status':'running', 'smoke':smoke})
    return path


def choose_demonstrations(train, prompt, seed=42):
    """从实际训练集固定选择三篇不同文章的示例，不看验证/测试答案或模型分数。"""
    candidates = sorted(train, key=lambda r: hashlib.sha256(f'few-shot:{seed}:{r["id"]}'.encode()).hexdigest())
    demos, articles = [], set()
    for row in candidates:
        if row['article_title'] in articles:
            continue
        articles.add(row['article_title'])
        demos.append({k:row[k] for k in ('id','context','question','article_title')})
        demos[-1]['answer'] = row['answers'][0]
        if len(demos) == 3:
            break
    if len(demos) != 3:
        raise ValueError('至少需要三篇训练文章才能构建固定 three-shot 提示')
    result = deepcopy(prompt)
    result['demonstrations'] = demos
    return result


def prepare_experiment(root, config, *, raw_dir=None, model_dir=None, output_dir=None, smoke=False):
    """真正重做清理/文章划分，再按固定排名选择训练样本并做训练预算预检。"""
    root = Path(root).resolve()
    output = resolve_path(root, output_dir or config['paths']['prepared'])
    raw = resolve_path(root, raw_dir or config['paths']['raw'])
    manifest = prepare_data(raw, output, **config['data'])
    model_source = model_dir or os.environ.get('QA_MODEL_DIR') or config['paths']['model']
    model_path = resolve_model(root, model_source)
    tokenizer = engine.load_tokenizer(str(model_path), local_files_only=True)
    baseline = engine.load_json(root/'configs/baseline.json')
    training = config['training']
    train, budget = select_training_rows(
        engine.load_jsonl(output/'train.jsonl'), tokenizer, baseline,
        n=64 if smoke else training['train_examples'], seed=config['data']['seed'],
        maxseq=training['max_seq_length'], epochs=training['epochs'],
        max_train_tokens=training['max_train_tokens'])
    splits = {'train':train, 'validation':engine.load_jsonl(output/'validation.jsonl'),
              'test':engine.load_jsonl(output/'squad_test.jsonl')}
    if smoke:
        splits['validation'] = splits['validation'][:8]
        splits['test'] = splits['test'][:8]
    prompting = choose_demonstrations(train, engine.load_json(root/'configs/prompting.json'), config['data']['seed'])
    engine.save_jsonl(output/'train_selected.jsonl', train)
    engine.save_json(output/'budget_plan.json', budget)
    engine.save_json(output/'prompting_selected.json', prompting)
    engine.save_json(output/'sample_ids.json', {s:[r['id'] for r in rows] for s,rows in splits.items()})
    print(f"数据：train={len(train)} / validation={len(splits['validation'])} / test={len(splits['test'])}", flush=True)
    print(f"计划训练 input tokens={budget['planned_nonpadding_input_tokens']:,} / 上限={training['max_train_tokens']:,}；"
          f"监督子集={budget['planned_supervised_target_tokens']:,}", flush=True)
    return {'root':root, 'config':deepcopy(config), 'directory':output, 'model_dir':model_path,
            'tokenizer':tokenizer, 'splits':splits, 'baseline':baseline, 'prompting':prompting,
            'budget':budget, 'data_manifest':manifest, 'smoke':smoke}


def setup_reproducibility(config):
    # CUBLAS 环境配置必须在第一次 CUDA 运算之前；命令行和 Notebook 都会提前设置。
    return configure_reproducibility(config['training']['seed'], config['runtime']['strict_determinism'])


def check_cuda(config):
    """实际进行矩阵计算，而不只检查能否识别GPU。"""
    import torch
    dtype = engine.resolve_precision(config['runtime']['precision'])
    probe = torch.ones((8,8),device='cuda',dtype=dtype)
    try:
        if (probe @ probe)[0,0].item() != 8:
            raise RuntimeError('CUDA矩阵运算自检失败')
    finally:
        del probe
        engine.free_memory()
    return {'gpu':torch.cuda.get_device_name(0),'dtype':str(dtype),'torch':torch.__version__}


def record_run(run_dir, prepared, reproducibility, dtype):
    """保存实际配置、输入/代码指纹、样本 ID 和环境；不依赖作者目录或历史结果。"""
    root, config = prepared['root'], prepared['config']
    code = {}
    for path in sorted([*root.joinpath('src').rglob('*.py'), *root.joinpath('notebooks').glob('*.ipynb'),
                        root/'requirements.txt',root/'pyproject.toml']):
        if path.suffix == '.ipynb':
            notebook = engine.load_json(path)
            contents = [{'cell_type':c['cell_type'],'source':c['source']} for c in notebook['cells']]
            code[path.relative_to(root).as_posix()] = engine.object_sha256(contents)
        else:
            code[path.relative_to(root).as_posix()] = engine.file_sha256(path)
    model_spec = config['model']
    engine.save_json(Path(run_dir)/'run_manifest.json', {
        'schema_version':1, 'smoke':prepared['smoke'], 'formal_run':not prepared['smoke'],
        'config':config, 'budget_plan':prepared['budget'], 'model_files_verified':model_spec,
        'reproducibility':reproducibility, 'environment':environment_info(dtype), 'code_sha256':code,
        'data_manifest':prepared['data_manifest'],
        'active_counts':{s:len(rows) for s,rows in prepared['splits'].items()},
        'active_rows_sha256':{s:engine.object_sha256(rows) for s,rows in prepared['splits'].items()},
        'prompt_sha256':{s:engine.object_sha256(prepared[s]) for s in ('baseline','prompting')},
    })
    engine.save_json(Path(run_dir)/'sample_ids.json', {s:[r['id'] for r in rows] for s,rows in prepared['splits'].items()})


def evaluate_one(model, prepared, run_dir, method, phase):
    """各集合真实生成答案；EM/F1覆盖全体，NLL等覆盖预先固定的最多64题。"""
    config = prepared['config']
    if method not in ('Baseline', 'Prompting'):
        raise ValueError('此入口只评 Baseline / Prompting；LoRA 使用联合搜索赢家')
    folder = method.lower()
    prompt = prepared['prompting'] if method == 'Prompting' else prepared['baseline']
    metrics = engine.evaluate(model, prepared['tokenizer'], prepared['splits'][phase], prompt,
        Path(run_dir)/folder/phase, run_label=f'{method} {phase}',
        **config['evaluation'])
    score = metrics['by_split'][0]
    loss = metrics['heldout_loss'][score['split']]
    row = {'method':method,'phase':phase,'n':score['n'], 'EM (%)':score['em'],
           'F1 (%)':score['f1'],'mean_output_tokens':score['mean_output_tokens'],
           'loss_n':loss['n'],'answer_NLL':loss['answer_nll'],'answer_PPL':loss['answer_perplexity'],
           'TF_token_accuracy (%)':loss['teacher_forced_token_accuracy']}
    engine.save_json(Path(run_dir)/folder/phase/'table_row.json', row)
    print(json.dumps(row,ensure_ascii=False),flush=True)
    return row


def evaluate_method(model, prepared, run_dir, method):
    return [evaluate_one(model, prepared, run_dir, method, phase) for phase in ('train','validation','test')]


def check_search_inputs(prepared, search):
    """正式实验固定同一份数据和提示词，防止把不同实验混在一起。"""
    if search['seeds'] != [17]:
        raise ValueError('当前交接流程固定单 seed 17，不自动挑选最好的 seed')
    if prepared['config']['training'] != search['training_data']:
        raise ValueError('数据准备参数与联合搜索配置不同')
    if not prepared['smoke']:
        for split, expected in search['expected_data_sha256'].items():
            if engine.object_sha256(prepared['splits'][split]) != expected:
                raise ValueError(f'{split} 与固定实验数据不同')
        for name, expected in search['expected_prompt_sha256'].items():
            if engine.object_sha256(prepared[name]) != expected:
                raise ValueError(f'{name} 提示词与固定实验不同')


def search_lora(prepared, run_dir, search):
    """只给搜索函数训练集和验证集；先保存赢家，再进入测试阶段。"""
    from itertools import product
    from .hpo import make_checkpoint_plan, train_trajectory, evaluate_trajectory, select_best
    import pandas as pd
    check_search_inputs(prepared, search)
    config = prepared['config']
    splits, tokenizer, prompt = prepared['splits'], prepared['tokenizer'], prepared['baseline']
    folder = Path(run_dir) / 'search'
    folder.mkdir()
    tokenized = engine.tokenize_training_rows(splits['train'], tokenizer, prompt, 768)
    plans = [make_checkpoint_plan(tokenized, seed, search['fractions'], formal=not prepared['smoke'])
             for seed in search['seeds']]
    total = sum(plan['full_horizon_tokens'] for plan in plans) * len(search['learning_rates']) * len(search['effective_batches'])
    engine.save_json(folder/'design.json', {**search, 'training_input_tokens':total,
                     'selection_split':'validation', 'test_used_for_selection':False})
    records = []
    for seed, lr, batch in product(search['seeds'], search['learning_rates'], search['effective_batches']):
        trial = folder / f'seed{seed}_lr{lr:g}_batch{batch}'
        print(f'联合搜索：seed={seed}, lr={lr:g}, effective batch={batch}', flush=True)
        train_trajectory(splits['train'], tokenizer, prompt, trial, model_path=str(prepared['model_dir']),
                         peak_lr=lr, effective_batch=batch, seed=seed, fractions=search['fractions'],
                         formal=not prepared['smoke'], precision=config['runtime']['precision'],
                         strict=config['runtime']['strict_determinism'])
        records += evaluate_trajectory(trial, splits['validation'], model_path=str(prepared['model_dir']),
                                       batch_size=config['evaluation']['batch_size'])
        engine.save_json(folder/'search_records.json', records)
        pd.DataFrame(records).to_csv(folder/'search_records.csv', index=False)
    expected = len(search['seeds']) * len(search['learning_rates']) * len(search['effective_batches']) * len(search['fractions'])
    if len(records) != expected:
        raise ValueError('候选未全部完成，不能选优')
    selection = select_best(records, expected_seeds=tuple(search['seeds']))
    engine.save_json(folder/'selection_frozen_before_test.json', selection)
    return records, selection, total


def evaluate_winner(prepared, run_dir, selection):
    """直接评已选中的检查点，不额外训练，不按测试分数重选。"""
    from .training_report import metric_rows
    locked = engine.load_json(Path(run_dir)/'search/selection_frozen_before_test.json')
    if locked != selection:
        raise ValueError('冻结后的选择发生变化')
    chosen = locked['winner']['checkpoints'][0]
    adapter = Path(chosen['adapter_dir']).resolve()
    if chosen['seed'] != 17 or not adapter.is_relative_to(Path(run_dir).resolve()):
        raise ValueError('赢家必须是本次运行的 seed17 检查点')
    if engine.file_sha256(adapter/'adapter_model.safetensors') != chosen['adapter_sha256']:
        raise ValueError('赢家权重与选择记录不符')
    rows = [{'method':'LoRA', 'phase':'validation', 'n':chosen['validation_n'],
             'EM (%)':chosen['em'], 'F1 (%)':chosen['f1']}]
    config = prepared['config']
    model = engine.load_model(str(prepared['model_dir']), adapter_dir=adapter,
                              precision=config['runtime']['precision'], local_files_only=True)
    try:
        for phase in ('train', 'test'):
            metrics = engine.evaluate(model, prepared['tokenizer'], prepared['splits'][phase],
                                      prepared['baseline'], Path(run_dir)/'winner'/phase,
                                      **config['evaluation'], run_label=f'Winner {phase}')
            rows.append(metric_rows(metrics, 'LoRA', phase))
    finally:
        del model
        engine.free_memory()
    return rows


def export_winner(prepared, run_dir, selection, search):
    """只导出到本次运行目录，不覆盖任何 published 权重。"""
    import shutil
    directory = Path(run_dir).resolve()
    if engine.load_json(directory/'search/selection_frozen_before_test.json') != selection:
        raise ValueError('导出前发现选择记录变化')
    winner = selection['winner']
    chosen = winner['checkpoints'][0]
    source = Path(chosen['adapter_dir']).resolve()
    if not source.is_relative_to(directory):
        raise ValueError('不能把其他运行的 adapter 冒充本次赢家')
    best = directory/'best_adapter'
    best.mkdir()
    for name in ('adapter_config.json', 'adapter_model.safetensors'):
        shutil.copy2(source/name, best/name)
    if engine.file_sha256(best/'adapter_model.safetensors') != chosen['adapter_sha256']:
        raise ValueError('导出权重的 SHA256 不一致')
    config = prepared['config']
    engine.save_json(best/'training_source.json', {
        'run_id':directory.name, 'winner':{k:v for k,v in winner.items() if k != 'checkpoints'},
        'adapter_sha256':chosen['adapter_sha256'], 'checkpoint':source.relative_to(directory).as_posix(),
        'model':config['model'], 'evaluation':config['evaluation'],
        'data_sha256':{s:engine.object_sha256(rows) for s,rows in prepared['splits'].items()},
        'prompt_sha256':engine.object_sha256(prepared['baseline'])})
    shutil.make_archive(str(directory/'best_adapter'), 'zip', best)
    return best


def run_experiment(config_path='configs/experiment.json', *, raw_dir=None, model_dir=None, smoke=False):
    """命令行与 Notebook 使用同一个搜索实现，旧固定两轮训练不再作为入口。"""
    from .report import make_report
    import pandas as pd
    root, config = read_config(config_path)
    search = engine.load_json(root/'configs/joint_search.json')
    if smoke:
        # 小检查只走一条轨迹、两个检查点，所有输出标为非正式。
        search.update(learning_rates=[4e-4], effective_batches=[8], fractions=[0.5, 1.0])
    config['training'] = deepcopy(search['training_data'])
    config['search'] = {k:search[k] for k in ('learning_rates','effective_batches','fractions','seeds')}
    repro = setup_reproducibility(config)
    print(check_cuda(config), flush=True)
    run_dir = new_run(root, config, smoke)
    print('新运行目录：', run_dir, flush=True)
    try:
        prepared = prepare_experiment(root, config, raw_dir=raw_dir, model_dir=model_dir,
                                      output_dir=run_dir/'data', smoke=smoke)
        check_search_inputs(prepared, search)
        engine.save_json(run_dir/'search_config.json', search)
        rows = []
        model = engine.load_model(str(prepared['model_dir']), precision=config['runtime']['precision'], local_files_only=True)
        try:
            record_run(run_dir, prepared, repro, next(model.parameters()).dtype)
            for method in ('Baseline', 'Prompting'):
                rows += evaluate_method(model, prepared, run_dir, method)
        finally:
            del model
            engine.free_memory()
        records, selection, total = search_lora(prepared, run_dir, search)
        rows += evaluate_winner(prepared, run_dir, selection)
        pd.DataFrame(rows).to_csv(run_dir/'metrics.csv', index=False)
        export_winner(prepared, run_dir, selection, search)
        make_report(run_dir)
        engine.save_json(run_dir/'status.json', {'status':'completed', 'kind':'joint_search',
                         'smoke':smoke, 'formal_run':not smoke, 'candidates':len(records), 'training_input_tokens':total})
    except Exception as error:
        engine.save_json(run_dir/'status.json', {'status':'failed', 'smoke':smoke,
                         'error_type':type(error).__name__, 'error':str(error)})
        raise
    print('全部阶段完成：', run_dir, flush=True)
    return run_dir

