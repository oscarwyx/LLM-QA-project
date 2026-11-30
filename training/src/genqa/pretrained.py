"""Verify, load, and re-evaluate published LoRA weights without retraining.

Manifest paths are relative to the publication directory. Historical cache
paths are provenance only; load the pinned model from the local cache.
Default verification uses the standard library without torch or network access.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
import re
import traceback

from . import engine, runtime


DEFAULT_PUBLICATION = 'published/search_winner'
ORIGINAL_PUBLICATION = 'published/seed17_epoch2'
WINNER_ADAPTER_SHA256 = '73096602099a143c4890e6e8ed2a3a483feb916974255c3726baaf4d98cf3e4b'
WINNER_MANIFEST_SHA256 = '53f53ac20f32821842358b28733488de8ca5fc7a6106135c171bfa3ee15478ae'
EXPECTED_COUNTS = {'train': 2048, 'validation': 256, 'test': 900}


def _inside(folder, value):
    """Reject absolute paths, drive letters, traversal, and escaping symlinks."""
    if not isinstance(value, str) or not value or '\\' in value or ':' in value:
        raise ValueError(f'Publication paths must be relative POSIX paths: {value!r}')
    relative = PurePosixPath(value)
    if relative.is_absolute() or '..' in relative.parts or relative.as_posix() != value:
        raise ValueError(f'Invalid publication path: {value!r}')
    target = (folder / value).resolve()
    if not target.is_relative_to(folder) or target == folder:
        raise ValueError(f'Path escapes the publication directory: {value!r}')
    return target


def _publication(root, published_dir):
    root = Path(root).expanduser().resolve()
    selected = Path(published_dir).expanduser()
    folder = (selected if selected.is_absolute() else root / selected).resolve()
    return root, folder


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _verified_v1_bundle(root, published_dir, model_dir=None):
    root, folder = _publication(root, published_dir)
    manifest_path = folder / 'manifest.json'
    spec = engine.load_json(manifest_path)
    _require(spec.get('schema_version') == 1 and spec.get('kind') == 'genqa_lora_publication',
             'Unsupported publication manifest format')
    _, canonical_model = runtime._model_spec(root)
    _require(spec['model'] == canonical_model, 'Published base model, revision, or file list mismatch')
    files = spec['files']
    _require(isinstance(files, dict) and bool(files), 'Publication files cannot be empty')
    checked = {}
    for name, record in files.items():
        _require(name != 'manifest.json', 'Exclude manifest.json from files to avoid circular hashes')
        path = _inside(folder, name)
        _require(isinstance(record, dict), f'Invalid file record: {name}')
        digest, size = record.get('sha256'), record.get('bytes')
        _require(isinstance(digest, str) and re.fullmatch('[0-9a-f]{64}', digest) is not None,
                 f'Invalid file SHA256: {name}')
        _require(type(size) is int and size > 0, f'Invalid file byte count: {name}')
        _require(path.is_file(), f'Missing published file: {name}')
        _require(path.stat().st_size == size and engine.file_sha256(path) == digest,
                 f'Published file SHA256/size mismatch: {name}')
        checked[name] = path

    def listed(name):
        _inside(folder, name)
        _require(name in checked, f'Required file not listed in the SHA256 manifest: {name}')
        return checked[name]

    source = spec['source_run']
    _require(isinstance(source.get('name'), str) and bool(source['name']), 'Missing source run name')
    _require(re.fullmatch('[0-9a-f]{40}', source.get('source_commit', '')) is not None,
             'source_commit must be a full Git commit SHA')
    original = engine.load_json(listed(source['run_manifest']))
    training_config = engine.load_json(listed(source['training_run_config']))
    summary = engine.load_json(listed(source['training_summary']))
    _require(original.get('formal_run') is True and original.get('smoke') is False,
             'Only completed formal runs may be published; smoke models are not formal results')
    config = original['config']
    _require(config['model'] == spec['model'], 'Source model differs from the publication manifest')
    _require(spec['evaluation'] == config['evaluation'] and spec['runtime'] == config['runtime'],
             'Published evaluation/runtime config differs from the source run')
    _require(set(spec['evaluation']) == {'seed', 'batch_size', 'max_input_tokens',
                                       'max_new_tokens', 'loss_examples_per_split'},
             'Published evaluation parameters are incompatible with this interface')
    _require(config['runtime'].get('precision') in ('auto', 'bf16', 'fp16')
             and type(config['runtime'].get('strict_determinism')) is bool,
             'Invalid precision or strict-determinism setting')
    declared_training = {'seed': config['training']['seed'], 'epoch': config['training']['epochs'],
                         'train_examples': config['training']['train_examples']}
    _require(spec['training'] == declared_training == {'seed': 17, 'epoch': 2, 'train_examples': 2048},
             'This publication format requires seed 17, 2048 training rows, and epoch 2')
    hp = {key: config['training'][key] for key in engine.DEFAULT_TRAINING}
    _require(training_config.get('complete') is True and summary.get('complete') is True
             and summary.get('formal_training_complete') is True,
             'Source training is incomplete')
    _require(training_config['train_hparams'] == hp and training_config['seed'] == 17
             and training_config['model_id'] == engine.MODEL_ID
             and training_config['model_revision'] == engine.MODEL_REVISION,
             'Source training model or hyperparameter mismatch')
    _require(training_config.get('fresh_adapter') is True and training_config.get('resume_from') is None,
             'Publication requires formal training with a fresh adapter')
    _require(summary['seed'] == 17 and summary['completed_epochs'] == 2
             and summary['examples_presented'] == 4096 and summary['global_step'] == 256,
             'Source training epochs, sample presentations, or optimizer steps are incomplete')
    _require(summary.get('base_parameters_unchanged') is True
             and summary.get('adapter_parameters_changed') is True,
             'Missing evidence that the base stayed frozen and the adapter changed')
    _require(summary.get('budget_satisfied') is True
             and 0 < summary['consumed_nonpadding_input_tokens'] <= config['training']['max_train_tokens'],
             'Source training violated the actual token budget')

    adapter_dir = _inside(folder, spec['adapter_dir'])
    adapter_config_path = listed(spec['adapter_dir'] + '/adapter_config.json')
    listed(spec['adapter_dir'] + '/adapter_model.safetensors')
    _require(adapter_dir.is_dir(), 'Adapter directory does not exist')
    adapter = engine.load_json(adapter_config_path)
    _require(adapter.get('base_model_name_or_path') == engine.MODEL_ID
             and adapter.get('revision') == engine.MODEL_REVISION,
             'Published adapters require the pinned model ID and revision, not a local cache path')
    _require(adapter.get('peft_type') == 'LORA' and adapter.get('task_type') == 'CAUSAL_LM'
             and adapter.get('bias') == 'none' and adapter.get('r') == hp['lora_r']
             and adapter.get('lora_alpha') == hp['lora_alpha']
             and adapter.get('lora_dropout') == hp['lora_dropout']
             and set(adapter.get('target_modules', [])) == set(hp['target_modules'])
             and not adapter.get('use_dora', False) and not adapter.get('use_rslora', False)
             and not adapter.get('modules_to_save'), 'Adapter identity or LoRA config differs from the training record')
    # Always load the verified local base, even when the adapter pins a remote ID.
    prompt = engine.load_json(listed(spec['prompt']))
    _require(not prompt.get('demonstrations') and prompt.get('enable_thinking') is False,
             'LoRA evaluation requires the fixed non-thinking zero-shot training prompt')
    _require(engine.object_sha256(prompt) == original['prompt_sha256']['baseline']
             == training_config['prompt_sha256'], 'Published prompt differs from the formal training/evaluation prompt')
    if 'configs/prompting.json' in checked:
        prompting = engine.load_json(checked['configs/prompting.json'])
        _require(engine.object_sha256(prompting) == original['prompt_sha256']['prompting'],
                 'Included few-shot prompt differs from the source run')

    _require(set(spec['data']) == set(EXPECTED_COUNTS), 'Fixed train/validation/test splits are required')
    rows = {}
    for split, expected_n in EXPECTED_COUNTS.items():
        record = spec['data'][split]
        rows[split] = engine.load_jsonl(listed(record['path']))
        selected = rows[split]
        _require(len(selected) == record['n'] == original['active_counts'][split] == expected_n,
                 f'{split} sample count differs from the publication config')
        _require(len({r['id'] for r in selected}) == expected_n, f'{split} contains duplicate IDs')
        _require(all(isinstance(r.get('context'), str) and isinstance(r.get('question'), str)
                     and isinstance(r.get('article_title'), str) and isinstance(r.get('answers'), list)
                     and bool(r['answers']) and all(isinstance(a, str) for a in r['answers'])
                     for r in selected), f'{split} is not complete answerable SQuAD 1.1 data')
        _require(engine.object_sha256(selected) == record['rows_sha256']
                 == original['active_rows_sha256'][split], f'{split} data content/order differs from the source run')
    _require(engine.object_sha256(rows['train']) == training_config['training_rows_sha256'],
             'Published training data differs from the actual training samples')
    for first, second in [('train', 'validation'), ('train', 'test'), ('validation', 'test')]:
        for key in ('id', 'article_title'):
            _require(not ({r[key] for r in rows[first]} & {r[key] for r in rows[second]}),
                     f'{first}/{second} has cross-split overlap in {key}')

    verified_model = None
    if model_dir is not None:
        # Verify offline without resolve_model, which may download missing files.
        local = Path(model_dir).expanduser()
        local = (local if local.is_absolute() else root / local).resolve()
        runtime._checked_model_files(local, spec['model'])
        verified_model = str(local)
    verification = {
        'status': 'passed', 'publication_dir': str(folder), 'manifest_sha256': engine.file_sha256(manifest_path),
        'verified_files': len(checked), 'counts': {s: len(r) for s, r in rows.items()},
        'source_run': source['name'], 'source_commit': source['source_commit'],
        'model_revision': spec['model']['revision'], 'model_files_checked': model_dir is not None,
        'model_dir': verified_model, 'gpu_used': False, 'network_used': False,
    }
    return {'root': root, 'publication_dir': folder, 'spec': spec, 'config': config,
            'rows': rows, 'prompt': prompt, 'adapter_dir': adapter_dir, 'verification': verification}



def _verified_search_bundle(root, published_dir, model_dir=None):
    """Use verified shared dependencies from the original publication, not its training evidence."""
    root, folder = _publication(root, published_dir)
    manifest_path = folder / 'manifest.json'
    _require(engine.file_sha256(manifest_path) == WINNER_MANIFEST_SHA256,
             'Search-winner manifest checksum mismatch; use matching loader and manifest versions')
    spec = engine.load_json(manifest_path)
    _require(spec.get('schema_version') == 2 and spec.get('kind') == 'genqa_search_winner_overlay'
             and spec.get('artifact_version') == 'search_winner', 'Unsupported search-winner publication format')
    shared = spec['shared_publication']
    _require(shared['path'] == ORIGINAL_PUBLICATION, 'Shared data must come from the retained v1 publication')
    original = _verified_v1_bundle(root, ORIGINAL_PUBLICATION, model_dir)
    _require(original['verification']['manifest_sha256'] == shared['manifest_sha256'],
             'Original v1 manifest differs from the fixed search data source')
    _require(spec['model'] == original['spec']['model']
             and spec['runtime'] == original['spec']['runtime']
             and spec['evaluation'] == original['spec']['evaluation'], 'Model, precision, or evaluation protocol mismatch')
    _require(spec['data'] == original['spec']['data'] and spec['prompt'] == original['spec']['prompt']
             and spec['data_path_base'] == spec['prompt_path_base'] == 'shared_publication',
             'Shared data or prompt reference mismatch')
    _require(spec['prompt_sha256'] == engine.object_sha256(original['prompt']), 'Search prompt SHA256 mismatch')
    expected_files = {'adapter/adapter_config.json', 'adapter/adapter_model.safetensors'}
    _require(spec['adapter_dir'] == 'adapter' and set(spec['files']) == expected_files,
             'Minimal publication must list exactly two adapter files')
    for name, record in spec['files'].items():
        path = _inside(folder, name)
        _require(path.is_file() and path.stat().st_size == record['bytes']
                 and engine.file_sha256(path) == record['sha256'], f'Search publication file SHA256/size mismatch: {name}')
    weights = folder / 'adapter/adapter_model.safetensors'
    _require(engine.file_sha256(weights) == spec['adapter_sha256'] == WINNER_ADAPTER_SHA256,
             'Adapter weights are not the validation-selected search winner')
    hp = spec['training_config']
    expected_hp = deepcopy(original['config']['training'])
    expected_hp.update(learning_rate=4e-4, gradient_accumulation_steps=2,
        scheduler='token-progress warmup 0.1 + cosine; fixed full two-epoch horizon',
        scheduler_unit='nonpadding_input_tokens', scheduler_horizon_tokens=939880,
        fp16_init_scale=1024.0,
        overflow_policy='Fail explicitly; no silent skipped update, no optimizer resume')
    _require(hp == expected_hp, 'Search config mismatch; original hyperparameters cannot be labeled as the search winner')
    training = spec['training']
    expected_training = {'seed': 17, 'epoch': 2, 'train_examples': 2048, 'examples_presented': 4096,
        'learning_rate': 4e-4, 'micro_batch_size': 4, 'effective_batch_size': 8,
        'gradient_accumulation_steps': 2, 'optimizer_steps': 512,
        'input_tokens': 939880, 'supervised_tokens': 25392, 'scheduler': hp['scheduler'],
        'from_base_fresh_adapter': True, 'base_parameters_unchanged': True,
        'adapter_parameters_changed': True}
    _require(training == expected_training, 'Search training identity or budget mismatch')
    selection = spec['selection']
    _require(selection['split'] == 'validation' and selection['candidate_count'] == 48
             and selection['trajectory_count'] == 12 and selection['seeds'] == [17]
             and selection['fraction'] == 1.0 and selection['peak_lr'] == 4e-4
             and selection['effective_batch'] == 8 and selection['validation_n'] == 256
             and selection['selection_frozen_before_test'] is True,
             'Published weights differ from the frozen validation selection')
    adapter = engine.load_json(folder / 'adapter/adapter_config.json')
    _require(adapter.get('base_model_name_or_path') == engine.MODEL_ID
             and adapter.get('revision') == engine.MODEL_REVISION
             and adapter.get('peft_type') == 'LORA' and adapter.get('task_type') == 'CAUSAL_LM'
             and adapter.get('r') == hp['lora_r'] and adapter.get('lora_alpha') == hp['lora_alpha']
             and adapter.get('lora_dropout') == hp['lora_dropout'] and adapter.get('bias') == 'none'
             and set(adapter.get('target_modules', [])) == set(hp['target_modules'])
             and not adapter.get('use_dora', False) and not adapter.get('use_rslora', False)
             and not adapter.get('modules_to_save'), 'Search adapter config or pinned base mismatch')
    # Preserve search provenance and its token-based schedule.
    config = deepcopy(original['config'])
    config['training'] = deepcopy(hp)
    config['runtime'] = deepcopy(spec['runtime'])
    config['evaluation'] = deepcopy(spec['evaluation'])
    verification = {
        'status': 'passed', 'publication_dir': str(folder),
        'manifest_sha256': engine.file_sha256(manifest_path), 'verified_files': len(spec['files']),
        'counts': {name: len(rows) for name, rows in original['rows'].items()},
        'source_run': spec['source_run']['name'], 'source_commit': spec['source_run']['source_commit'],
        'source_commit_scope': spec['source_run']['source_commit_scope'],
        'model_revision': spec['model']['revision'], 'model_files_checked': model_dir is not None,
        'model_dir': original['verification']['model_dir'], 'gpu_used': False, 'network_used': False,
        'shared_publication': {'path': ORIGINAL_PUBLICATION,
            'manifest_sha256': original['verification']['manifest_sha256'],
            'verified_files': original['verification']['verified_files']},
        'verification_scope': spec['verification_scope'], 'source_logs_reaudited': False,
    }
    return {'root': root, 'publication_dir': folder, 'spec': spec, 'config': config,
        'rows': original['rows'], 'prompt': original['prompt'], 'adapter_dir': folder / 'adapter',
        'shared_publication_dir': original['publication_dir'], 'verification': verification}


def _verified_bundle(root, published_dir, model_dir=None):
    """Verify legacy v1 packages; never fall back from a missing/corrupt new publication."""
    root, folder = _publication(root, published_dir)
    header = engine.load_json(folder / 'manifest.json')
    if header.get('schema_version') == 1 and header.get('kind') == 'genqa_lora_publication':
        bundle = _verified_v1_bundle(root, published_dir, model_dir)
        version = 'original_epoch2'
    else:
        bundle = _verified_search_bundle(root, published_dir, model_dir)
        version = 'search_winner'
    adapter_sha = engine.file_sha256(bundle['adapter_dir'] / 'adapter_model.safetensors')
    artifact_id = version + ':' + adapter_sha
    bundle['verification'].update(adapter_sha256=adapter_sha, artifact_version=version,
        artifact_id=artifact_id, prompt_sha256=engine.object_sha256(bundle['prompt']),
        data_rows_sha256={name: engine.object_sha256(rows) for name, rows in bundle['rows'].items()})
    bundle.update(artifact_id=artifact_id, artifact_version=version, adapter_version=version,
        manifest=bundle['spec'], model_spec=bundle['spec']['model'],
        settings=dict(bundle['spec']['evaluation']), engine=engine)
    return bundle


def read_published_bundle(root='.', published_dir=DEFAULT_PUBLICATION, *, model_dir=None):
    """Return verified data, prompts, config, and weight paths without loading a model."""
    return _verified_bundle(root, published_dir, model_dir)


def verify_original_results(root='.', published_dir=ORIGINAL_PUBLICATION):
    """Verify retained v1 artifacts and historical results for legacy display checks."""
    return _verified_v1_bundle(root, published_dir)['verification']


def verify_published(root='.', published_dir=DEFAULT_PUBLICATION, *, model_dir=None):
    """Verify on CPU; an explicit model_dir also verifies the eight base files offline."""
    return _verified_bundle(root, published_dir, model_dir)['verification']


def load_published_model(root='.', published_dir=DEFAULT_PUBLICATION, *, model_dir=None):
    """Verify and load base+LoRA; return model, tokenizer, spec, and runtime_info.

    Cache defaults to root/cache/model; missing files use the pinned revision.
    Requires a working CUDA GPU. After use, release model references and call
    engine.free_memory(). No training occurs.
    """
    from .workflow import check_cuda, setup_reproducibility
    loaded = _verified_bundle(root, published_dir)
    config = loaded['config']
    reproducibility = setup_reproducibility(config)
    cuda_probe = check_cuda(config)
    model_path = runtime.resolve_model(loaded['root'], model_dir if model_dir is not None else 'cache/model')
    tokenizer = engine.load_tokenizer(str(model_path), local_files_only=True)
    try:
        model = engine.load_model(str(model_path), precision=config['runtime']['precision'],
                                  adapter_dir=loaded['adapter_dir'], local_files_only=True)
    except BaseException as error:
        # PEFT may fail after the base reaches CUDA; Notebooks retain tracebacks.
        # Clear exited-frame references so free_memory can release the base.
        # Keep the active frame and re-raise the original exception.
        traceback.clear_frames(error.__traceback__)
        engine.free_memory()
        raise
    try:
        environment = runtime.environment_info(next(model.parameters()).dtype)
    except BaseException:
        del model
        engine.free_memory()
        raise
    loaded.update(model=model, tokenizer=tokenizer, model_dir=model_path,
                  runtime_info={'reproducibility': reproducibility, 'cuda_probe': cuda_probe,
                                'environment': environment})
    return loaded


def evaluate_published(root='.', published_dir=DEFAULT_PUBLICATION, *, split='test', model_dir=None,
                       output_dir=None):
    """Generate and score fresh answers with the published config in a new directory.

    Allowed splits: train/validation/test. Train generation scores are not
    training token accuracy. Reference predictions are never reused as outputs.
    """
    if split not in EXPECTED_COUNTS:
        raise ValueError('split must be train, validation, or test')
    root, _ = _publication(root, published_dir)
    # Reject invalid publications before creating output directories or using the GPU.
    verification = verify_published(root, published_dir)
    if output_dir is None:
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
        destination = root / 'runs' / ('pretrained_' + stamp)
    else:
        path = Path(output_dir).expanduser()
        destination = (path if path.is_absolute() else root / path).resolve()
    destination.mkdir(parents=True, exist_ok=False)
    engine.save_json(destination / 'status.json', {'status': 'running', 'training_performed': False, 'split': split})
    loaded = None
    try:
        loaded = load_published_model(root, published_dir, model_dir=model_dir)
        engine.save_json(destination / 'run_manifest.json', {
            'schema_version': 1, 'kind': 'published_lora_evaluation', 'training_performed': False,
            'split': split, 'publication': verification, 'config': loaded['config'],
            'runtime_info': loaded['runtime_info'], 'model_dir': str(loaded['model_dir']),
            'active_rows_sha256': engine.object_sha256(loaded['rows'][split]),
            'prompt_sha256': engine.object_sha256(loaded['prompt']),
            'code_sha256': {str(path.relative_to(root)).replace('\\', '/'): engine.file_sha256(path)
                            for path in sorted((root / 'src' / 'genqa').glob('*.py'))},
        })
        metrics = engine.evaluate(loaded['model'], loaded['tokenizer'], loaded['rows'][split],
            loaded['prompt'], destination / split, run_label=f'Published LoRA {split}',
            **loaded['spec']['evaluation'])
        engine.save_json(destination / 'status.json', {'status': 'completed', 'training_performed': False, 'split': split})
        return {'run_dir': str(destination), 'metrics': metrics, 'verification': verification,
                'runtime_info': loaded['runtime_info']}
    except BaseException as error:
        engine.save_json(destination / 'status.json', {'status': 'failed', 'training_performed': False,
                                                      'split': split, 'error_type': type(error).__name__,
                                                      'error': str(error)})
        raise
    finally:
        if loaded is not None:
            del loaded['model']
            engine.free_memory()
