"""Budget, learning-rate, and effective-batch search.

Budgets are checkpoints along each trajectory, not independent training runs.
Use validation for selection and test only afterward. Do not resume partial adapters.
"""
import bisect
import math
from pathlib import Path
import random
import statistics
import time

from genqa import engine
from genqa.budget import batch_token_counts, check_token_budget, step_token_counts


HPO_FRACTIONS = (0.125, 0.25, 0.5, 1.0)
HPO_BATCHES = (8, 16, 32)
HPO_HARD_CAP = 1_000_000


def make_checkpoint_plan(tokenized_rows, seed=17, fractions=HPO_FRACTIONS,
                         epochs=2, formal=True):
    """Plan shared data order and 32-sample checkpoint boundaries on CPU.

    For each nominal fraction of the two-epoch token total, use the last shared
    boundary within budget. Keep complete samples and a two-epoch LR schedule.
    Smoke tests may use 64 rows and fractions=(0.5, 1.0), marked non-formal.
    """
    if epochs != 2 or isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError('The fixed two-epoch stream requires an integer seed')
    if not tokenized_rows or (formal and len(tokenized_rows) != 2048):
        raise ValueError('Formal runs require 2048 rows; use formal=False for small samples')
    if len({r['id'] for r in tokenized_rows}) != len(tokenized_rows):
        raise ValueError('Duplicate training IDs')
    for row in tokenized_rows:
        batch_token_counts([row])  # Check labels and target counts without model scores.
        if len(row['input_ids']) > 768:
            raise ValueError('Training sequence exceeds 768 tokens; truncation is not allowed')
    if len(tokenized_rows) % 32:
        raise ValueError('Training row count must be divisible by 32 for shared batch boundaries')
    if any(isinstance(f, bool) for f in fractions):
        raise ValueError('Budget fractions cannot be bool')
    values = sorted(float(f) for f in fractions)
    if not values or len(set(values)) != len(values) or any(not 0 < f <= 1 for f in values):
        raise ValueError('fractions must be distinct budget fractions in (0, 1]')
    stream = []
    for epoch in range(epochs):
        order = list(range(len(tokenized_rows)))
        random.Random(seed + epoch).shuffle(order)
        stream.extend(order)
    cumulative, cumulative_targets = [0], [0]
    for index in stream:
        cumulative.append(cumulative[-1] + len(tokenized_rows[index]['input_ids']))
        cumulative_targets.append(cumulative_targets[-1] + sum(t != -100 for t in tokenized_rows[index]['labels'][1:]))
    horizon = cumulative[-1]
    check_token_budget(horizon, HPO_HARD_CAP, stage='full two-epoch schedule')
    ends = list(range(32, len(stream) + 1, 32))
    costs = [cumulative[end] for end in ends]
    checkpoints = []
    for fraction in values:
        requested = math.floor(horizon * fraction)
        position = bisect.bisect_right(costs, requested) - 1
        if position < 0:
            raise ValueError('Budget is below the first 32-row boundary; increase rows or use fractions=(0.5,1)')
        end = ends[position]
        if checkpoints and end == checkpoints[-1]['end_examples']:
            raise ValueError('Two budgets map to one checkpoint; increase rows or reduce fractions')
        checkpoints.append({'budget_label': ('fraction_' + format(fraction, 'g')).replace('.', 'p'),
            'fraction': fraction, 'requested_tokens': requested, 'end_examples': end,
            'successful_input_tokens': cumulative[end], 'planned_target_tokens': cumulative_targets[end]})
    return {'formal': formal, 'seed': seed, 'n': len(tokenized_rows), 'epochs_horizon': epochs,
        'full_horizon_tokens': horizon, 'hard_cap': HPO_HARD_CAP, 'common_boundary_examples': 32,
        'stream_indices': stream, 'stream_sha256': engine.object_sha256(stream),
        'tokenized_sha256': engine.object_sha256(tokenized_rows), 'checkpoints': checkpoints,
        'scheduler_horizon_note': 'Full two-epoch tokens, even when the largest requested fraction is below 1.',
        'token_definition': 'Nonpadding prompt+answer+EOS per presentation; targets are a subset; padding/recompute are not added to the cap.'}


def token_learning_rate(tokens_before_step, peak_lr, full_horizon_tokens, warmup_fraction=0.1):
    """Schedule LR by successful input tokens, not optimizer steps.

    Each update uses the preceding token count: 10% linear warmup, then cosine.
    The first LR is zero, matching the original protocol.
    """
    if (not math.isfinite(peak_lr) or peak_lr <= 0 or full_horizon_tokens <= 0
            or not 0 < warmup_fraction < 1 or tokens_before_step < 0):
        raise ValueError('Invalid token-based learning-rate schedule')
    progress = min(tokens_before_step / full_horizon_tokens, 1.0)
    if progress < warmup_fraction:
        return peak_lr * progress / warmup_fraction
    return peak_lr * 0.5 * (1 + math.cos(math.pi * (progress - warmup_fraction) / (1 - warmup_fraction)))


def _hpo_empty_dir(path):
    path = Path(path).expanduser().resolve()
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f'Use a fresh trajectory directory; adapter resume is unsupported: {path}')
    path.mkdir(parents=True, exist_ok=True)
    return path


def _hpo_append(path, record):
    import json
    with Path(path).open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + '\n')


def train_trajectory(rows, tokenizer, prompt, output_dir, *, model_path, peak_lr,
                     effective_batch, seed=17, fractions=HPO_FRACTIONS, formal=True,
                     precision='auto', strict=True, fp16_init_scale=1024.0):
    """Train fresh LoRA weights and save budget checkpoints without evaluation.

    Normalize answer-only CE over the effective batch; micro-batch size is 4.
    FP16 overflow fails the run. Consumed tokens count attempted forwards;
    successful tokens count completed updates. The hard cap is one million.
    """
    if effective_batch not in HPO_BATCHES or isinstance(effective_batch, bool):
        raise ValueError('effective_batch must be 8/16/32; micro_batch is fixed at 4')
    if not math.isfinite(fp16_init_scale) or fp16_init_scale <= 0:
        raise ValueError('fp16_init_scale must be positive')
    token_learning_rate(0, peak_lr, 1)
    if prompt.get('demonstrations'):
        raise ValueError('LoRA requires the fixed zero-shot training prompt')
    tokenized = engine.tokenize_training_rows(rows, tokenizer, prompt, 768)
    plan = make_checkpoint_plan(tokenized, seed, fractions, formal=formal)
    out = _hpo_empty_dir(output_dir)
    config = {'seed': seed, 'peak_lr': peak_lr, 'effective_batch': effective_batch, 'micro_batch': 4,
        'formal': formal, 'precision': precision, 'strict': strict, 'fp16_init_scale': fp16_init_scale,
        'model_id': engine.MODEL_ID,
        'model_revision': engine.MODEL_REVISION, 'training_rows_sha256': engine.object_sha256(rows),
        'prompt_sha256': engine.object_sha256(prompt), 'plan_sha256': engine.object_sha256(plan),
        'lora': {'r': 8, 'alpha': 16, 'dropout': .05, 'target_modules': engine.DEFAULT_TRAINING['target_modules']},
        'optimizer': {'name': 'AdamW', 'weight_decay': .01, 'max_grad_norm': 1.0},
        'scheduler': 'token-progress warmup 0.1 + cosine; fixed full two-epoch horizon',
        'overflow_policy': 'Fail explicitly; no silent skipped update, no optimizer resume'}
    config_sha256 = engine.object_sha256(config)
    engine.save_json(out / 'config.json', config)
    engine.save_json(out / 'plan.json', plan)
    engine.save_json(out / 'prompt.json', prompt)
    counts = dict(successful_input_tokens=0, successful_target_tokens=0, actual_input_tokens=0,
                  actual_target_tokens=0, padded_input_tokens=0, padding_tokens=0, optimizer_steps=0)
    engine.save_json(out / 'status.json', {'status': 'running', 'config_sha256': config_sha256, **counts})
    model = base = optimizer = scaler = None
    parameters, trainable, frozen, checkpoints = [], [], [], []
    started = None
    try:
        from genqa.runtime import configure_reproducibility, environment_info
        repro = configure_reproducibility(seed, strict=strict)
        import torch
        from peft import LoraConfig, TaskType, get_peft_model
        dtype = engine.resolve_precision(precision)
        base = engine.load_model(model_path, precision=precision, local_files_only=True)
        base.config.use_cache = False
        model = get_peft_model(base, LoraConfig(task_type=TaskType.CAUSAL_LM, r=8,
            lora_alpha=16, lora_dropout=.05, target_modules=engine.DEFAULT_TRAINING['target_modules'],
            bias='none'), autocast_adapter_dtype=True)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        model.enable_input_require_grads()
        model.train()
        trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        frozen = [(n, p) for n, p in model.named_parameters() if not p.requires_grad]
        if not trainable or any('lora_' not in n or p.dtype != torch.float32 for n, p in trainable):
            raise RuntimeError('Only float32 LoRA parameters may be trained')
        parameters = [p for _, p in trainable]
        base_hash, adapter_before = engine._tensor_digest(frozen), engine._tensor_digest(trainable)
        parameter_n = sum(p.numel() for p in parameters)
        optimizer = torch.optim.AdamW(parameters, lr=peak_lr, weight_decay=.01)
        scaler = torch.amp.GradScaler('cuda', enabled=dtype == torch.float16, init_scale=fp16_init_scale)
        engine.save_json(out / 'environment.json', {'reproducibility': repro, 'environment': environment_info(dtype)})
        wanted = {c['end_examples']: c for c in plan['checkpoints']}
        stream = plan['stream_indices'][:max(wanted)]
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        total_nll, total_correct, seen_examples = 0., 0, 0
        for offset in range(0, len(stream), effective_batch):
            group = [tokenized[i] for i in stream[offset:offset + effective_batch]]
            expected = step_token_counts(group, 4)
            check_token_budget(counts['actual_input_tokens'] + expected['nonpadding_input_tokens'], HPO_HARD_CAP)
            lr = token_learning_rate(counts['successful_input_tokens'], peak_lr, plan['full_horizon_tokens'])
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr
            optimizer.zero_grad(set_to_none=True)
            step_nll, step_correct, step_targets = 0., 0, 0
            for start in range(0, len(group), 4):
                micro = group[start:start + 4]
                batch = engine.collate_rows(micro, tokenizer.pad_token_id, 'cuda')
                cost = batch_token_counts(micro)
                for key, cost_key in [('actual_input_tokens', 'nonpadding_input_tokens'),
                        ('actual_target_tokens', 'supervised_target_tokens'),
                        ('padded_input_tokens', 'padded_input_tokens'), ('padding_tokens', 'padding_tokens')]:
                    counts[key] += cost[cost_key]
                with torch.autocast(device_type='cuda', dtype=dtype):
                    loss, correct, targets = engine.answer_loss_sum(model, batch)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite loss; trajectory failed')
                scaler.scale(loss / expected['supervised_target_tokens']).backward()
                step_nll += loss.detach().item()
                step_correct += int(correct.item())
                step_targets += int(targets.item())
                del batch, loss, correct, targets
            if step_targets != expected['supervised_target_tokens'] or any(p.grad is not None for _, p in frozen):
                raise RuntimeError('Supervised-token count or frozen-base gradient check failed')
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=not scaler.is_enabled()).item()
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.is_enabled() and scaler.get_scale() < old_scale:
                raise FloatingPointError('FP16 overflow skipped an update; trajectory failed, restart in a fresh directory')
            counts['successful_input_tokens'] += expected['nonpadding_input_tokens']
            counts['successful_target_tokens'] += step_targets
            counts['optimizer_steps'] += 1
            seen_examples += len(group)
            total_nll += step_nll
            total_correct += step_correct
            torch.cuda.synchronize()
            record = {**counts, 'examples_presented': seen_examples, 'learning_rate': lr,
                'step_nll': step_nll / step_targets, 'step_tf_accuracy_pct': 100 * step_correct / step_targets,
                'grad_norm_before_clip': grad_norm, 'train_wall_seconds': time.perf_counter() - started}
            _hpo_append(out / 'train_log.jsonl', record)
            if counts['optimizer_steps'] == 1 or counts['optimizer_steps'] % 16 == 0:
                print(f"seed={seed} lr={peak_lr:g} batch={effective_batch} step={counts['optimizer_steps']} "
                      f"tokens={counts['successful_input_tokens']:,} loss={record['step_nll']:.4f}", flush=True)
            if seen_examples in wanted:
                if (counts['successful_input_tokens'] != wanted[seen_examples]['successful_input_tokens']
                        or counts['successful_target_tokens'] != wanted[seen_examples]['planned_target_tokens']):
                    raise RuntimeError('Checkpoint input/target counts differ from the CPU plan')
                checkpoint = {**wanted[seen_examples], **counts, 'seed': seed,
                    'config_sha256': config_sha256,
                    'peak_lr': peak_lr, 'effective_batch': effective_batch, 'formal': formal,
                    'train_nll': total_nll / counts['successful_target_tokens'],
                    'train_tf_accuracy_pct': 100 * total_correct / counts['successful_target_tokens'],
                    'trainable_parameters': parameter_n,
                    'peak_memory_gib': torch.cuda.max_memory_allocated() / 2**30,
                    'peak_reserved_memory_gib': torch.cuda.max_memory_reserved() / 2**30,
                    'base_dtype': str(dtype), 'model_revision': engine.MODEL_REVISION}
                cp = out / 'checkpoints' / checkpoint['budget_label']
                model.save_pretrained(cp, safe_serialization=True, save_embedding_layers=False)
                portable = engine.load_json(cp / 'adapter_config.json')
                portable.update(base_model_name_or_path=engine.MODEL_ID, revision=engine.MODEL_REVISION)
                engine.save_json(cp / 'adapter_config.json', portable)
                checkpoint.update(adapter_dir=str(cp), train_wall_seconds=time.perf_counter() - started,
                    adapter_sha256=engine.file_sha256(cp / 'adapter_model.safetensors'),
                    adapter_config_sha256=engine.file_sha256(cp / 'adapter_config.json'))
                engine.save_json(cp / 'checkpoint.json', checkpoint)
                checkpoints.append(checkpoint)
        if counts['successful_input_tokens'] != plan['checkpoints'][-1]['successful_input_tokens']:
            raise RuntimeError('Final successful-token count differs from the planned checkpoint boundary')
        if engine._tensor_digest(frozen) != base_hash:
            raise RuntimeError('Frozen base parameters changed')
        summary = {'status': 'complete', 'config': config, 'config_sha256': config_sha256,
            **counts, 'checkpoints': checkpoints,
            'base_parameters_unchanged': True, 'adapter_parameters_changed': engine._tensor_digest(trainable) != adapter_before}
        engine.save_json(out / 'summary.json', summary)
        engine.save_json(out / 'status.json', {'status': 'complete', 'config_sha256': config_sha256, **counts})
        return summary
    except BaseException as error:
        try:
            engine.save_json(out / 'status.json', {'status': 'failed', 'config_sha256': config_sha256, **counts,
                'error_type': type(error).__name__, 'error': str(error)})
        except Exception as logging_error:
            error.add_note(f'Failed to write failure status: {logging_error}')
        raise
    finally:
        del model, base, optimizer, scaler, parameters, trainable, frozen
        engine.free_memory()


def _hpo_validation_hash(rows):
    if not rows or any(r.get('split') != 'validation' for r in rows):
        raise ValueError('Search requires rows labeled validation; test is forbidden in search')
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate validation IDs')
    return engine.object_sha256(rows)


def evaluate_trajectory(trajectory_dir, validation_rows, *, model_path, batch_size=4):
    """Load each saved adapter independently after training; evaluate validation only."""
    val_hash = _hpo_validation_hash(validation_rows)  # Reject test rows before loading a GPU model.
    folder = Path(trajectory_dir).resolve()
    if engine.load_json(folder / 'status.json')['status'] != 'complete':
        raise ValueError('Trajectory incomplete; partial adapters cannot be evaluated')
    summary, config = engine.load_json(folder / 'summary.json'), engine.load_json(folder / 'config.json')
    if (summary['config'] != config or engine.object_sha256(config) != summary['config_sha256']
            or (config['formal'] and len(validation_rows) != 256)):
        raise ValueError('Config mismatch or formal validation size is not 256')
    prompt = engine.load_json(folder / 'prompt.json')
    if engine.object_sha256(prompt) != config['prompt_sha256']:
        raise ValueError('Prompt changed after training')
    from genqa.runtime import configure_reproducibility
    configure_reproducibility(42, strict=config['strict'])
    tokenizer = engine.load_tokenizer(model_path, local_files_only=True)
    records = []
    for cp in summary['checkpoints']:
        adapter = Path(cp['adapter_dir'])
        if (engine.file_sha256(adapter / 'adapter_model.safetensors') != cp['adapter_sha256']
                or engine.file_sha256(adapter / 'adapter_config.json') != cp['adapter_config_sha256']):
            raise ValueError('Checkpoint file hash mismatch')
        model = None
        try:
            model = engine.load_model(model_path, precision=config['precision'], adapter_dir=adapter, local_files_only=True)
            destination = folder / 'validation' / cp['budget_label']
            metrics = engine.evaluate(model, tokenizer, validation_rows, prompt, destination,
                batch_size=batch_size, max_input_tokens=8192, max_new_tokens=64,
                loss_examples_per_split=min(64, len(validation_rows)), seed=42, run_label=cp['budget_label'])
            record = {**cp, 'trajectory_dir': str(folder), 'evaluation_dir': str(destination),
                'validation_rows_sha256': val_hash, 'validation_n': len(validation_rows),
                'training_rows_sha256': config['training_rows_sha256'], 'prompt_sha256': config['prompt_sha256'],
                'em': metrics['overall']['em'], 'f1': metrics['overall']['f1'],
                'answer_nll': metrics['heldout_loss']['validation']['answer_nll']}
            engine.save_json(destination / 'search_record.json', record)
            records.append(record)
        finally:
            if model is not None:
                del model
            engine.free_memory()
    engine.save_json(folder / 'validation_records.json', records)
    return records


def select_best(records, expected_seeds=(17, 123, 2026)):
    """Rank complete seed groups by mean validation F1, EM, then token/time cost.

    expected_seeds=(17,) is a single-seed search, not multi-seed evidence.
    Return every expected seed checkpoint for the winning configuration.
    """
    expected = set(expected_seeds)
    if not records or not expected or len(expected) != len(expected_seeds):
        raise ValueError('records/expected_seeds are empty or seeds are duplicated')
    for key in ('validation_rows_sha256', 'training_rows_sha256', 'prompt_sha256', 'formal', 'validation_n', 'base_dtype', 'model_revision'):
        if len({r[key] for r in records}) != 1:
            raise ValueError(f'Search records disagree on {key}.')
    groups = {}
    for row in records:
        if not all(math.isfinite(row[k]) for k in ('f1', 'em', 'actual_input_tokens', 'train_wall_seconds')):
            raise ValueError('Scores and costs must be finite')
        if not (0 <= row['f1'] <= 100 and 0 <= row['em'] <= 100
                and 0 < row['actual_input_tokens'] <= HPO_HARD_CAP and row['train_wall_seconds'] >= 0):
            raise ValueError('Score or cost outside its valid range')
        key = (row['fraction'], row['budget_label'], row['peak_lr'], row['effective_batch'])
        groups.setdefault(key, []).append(row)
    ranking = []
    for key, values in groups.items():
        if len(values) != len(expected) or {v['seed'] for v in values} != expected:
            raise ValueError(f'Config {key} has missing/duplicate seeds; incomplete results cannot be compared')
        ranking.append({'fraction': key[0], 'budget_label': key[1], 'peak_lr': key[2],
            'effective_batch': key[3], 'seeds': sorted(expected), 'seed_count': len(expected),
            'mean_f1': statistics.mean(v['f1'] for v in values),
            'mean_em': statistics.mean(v['em'] for v in values),
            'std_f1': statistics.stdev(v['f1'] for v in values) if len(values) > 1 else None,
            'std_em': statistics.stdev(v['em'] for v in values) if len(values) > 1 else None,
            'mean_actual_input_tokens': statistics.mean(v['actual_input_tokens'] for v in values),
            'mean_train_wall_seconds': statistics.mean(v['train_wall_seconds'] for v in values),
            'checkpoints': sorted(values, key=lambda v: v['seed'])})
    ranking.sort(key=lambda r: (-r['mean_f1'], -r['mean_em'], r['mean_actual_input_tokens'],
        r['mean_train_wall_seconds'], r['peak_lr'], r['effective_batch']))
    return {'winner': ranking[0], 'ranking': ranking, 'selection_split': 'validation',
            'rule': 'mean F1 desc, mean EM desc, actual input tokens asc, training seconds asc; never best seed'}
