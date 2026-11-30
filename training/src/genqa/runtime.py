"""Model caching, reproducibility settings, and run manifests.

Top-level imports use the standard library only. Set CUBLAS_WORKSPACE_CONFIG
to :4096:8 before importing torch. Paths are relative to package_dir.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path, PurePosixPath
import platform
import random
import sys
import warnings


MODEL_ID = 'Qwen/Qwen3-0.6B'
MODEL_REVISION = 'c1899de289a04d12100db370d81485cdf75e47ca'
MODEL_FILENAMES = (
    'README.md', 'config.json', 'generation_config.json', 'merges.txt',
    'model.safetensors', 'tokenizer.json', 'tokenizer_config.json', 'vocab.json',
)
REPRODUCIBILITY_LIMIT = (
    'Fixed data, model revision, seeds, and deterministic operators improve repeatability; '
    'bitwise equality across GPUs, dtypes, CUDA, or library versions is not guaranteed.'
)


def _sha256(path):
    """Hash large model files incrementally."""
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _package_path(package_dir):
    root = Path(package_dir).expanduser().resolve()
    if not (root / 'configs' / 'experiment.json').is_file():
        raise FileNotFoundError(f'Provide the extracted experiment directory; missing: {root / "configs/experiment.json"}')
    return root


def _model_spec(package_dir):
    root = _package_path(package_dir)
    spec = json.loads((root / 'configs' / 'experiment.json').read_text(encoding='utf-8'))['model']
    if spec.get('model_id') != MODEL_ID or spec.get('revision') != MODEL_REVISION:
        raise ValueError('Model manifest repository/revision differs from the pinned version')
    files = spec.get('files', [])
    if len(files) != len(MODEL_FILENAMES) or {r.get('name') for r in files} != set(MODEL_FILENAMES):
        raise ValueError('Model manifest must list exactly eight model/tokenizer files')
    for record in files:
        name = PurePosixPath(record['name'])
        if name.is_absolute() or '..' in name.parts:
            raise ValueError('Model manifest cannot contain path traversal')
        digest = record.get('sha256', '')
        if len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
            raise ValueError(f'Invalid model SHA256: {name}')
        if not isinstance(record.get('bytes'), int) or record['bytes'] < 1:
            raise ValueError(f'Invalid model file size: {name}')
    return root, spec


def _checked_model_files(model_dir, spec, *, allow_missing=False):
    verified, missing = [], []
    for record in spec['files']:
        path = model_dir / record['name']
        if not path.exists():
            missing.append(record['name'])
            continue
        if not path.is_file():
            raise ValueError(f'Expected a regular model file: {path}')
        size = path.stat().st_size
        if size != record['bytes']:
            raise ValueError(f'Model file size mismatch; existing file preserved: {path}')
        actual = _sha256(path)
        if actual != record['sha256']:
            raise ValueError(f'Model SHA256 mismatch; existing file preserved: {path}')
        verified.append({'name': record['name'], 'bytes': size, 'sha256': actual})
    if missing and not allow_missing:
        raise FileNotFoundError(f'Missing model files: {missing}; directory: {model_dir}')
    return verified, missing


def resolve_model(package_dir, model_dir=None):
    """Verify cached model files; download missing files at the pinned revision.

    Priority: model_dir, QA_MODEL_DIR, then package cache/model. Relative paths
    use package_dir. Mismatched existing files fail without overwrite.
    A complete verified cache works offline.
    """
    root, spec = _model_spec(package_dir)
    selected = model_dir if model_dir is not None else os.environ.get('QA_MODEL_DIR', '').strip()
    target = Path(selected or 'cache/model').expanduser()
    if not target.is_absolute():
        target = root / target
    target = target.resolve()
    if target.exists() and not target.is_dir():
        raise ValueError(f'Model cache path is not a directory: {target}')
    _, missing = _checked_model_files(target, spec, allow_missing=True)
    if missing:
        from huggingface_hub import snapshot_download
        target.mkdir(parents=True, exist_ok=True)
        print(f'Downloading {len(missing)} missing files at revision {MODEL_REVISION} to {target}', flush=True)
        snapshot_download(
            repo_id=MODEL_ID, repo_type='model', revision=MODEL_REVISION,
            local_dir=str(target), allow_patterns=missing,
        )
        _checked_model_files(target, spec)
    print(f'All eight model file checksums verified: {target}', flush=True)
    return target


def configure_reproducibility(seed, strict=True):
    """Set Python/NumPy/PyTorch seeds before loading models or using CUDA.

    strict=True rejects known nondeterministic operations; False warns.
    Record PYTHONHASHSEED without claiming to change it in the running process.
    """
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError('seed must be an integer in [0, 2**32)')
    if not isinstance(strict, bool):
        raise TypeError('strict must be bool')
    loaded_torch = sys.modules.get('torch')
    cuda_initialized = bool(loaded_torch is not None and loaded_torch.cuda.is_initialized())
    workspace = os.environ.get('CUBLAS_WORKSPACE_CONFIG')
    if workspace is None and not cuda_initialized:
        # Notebooks should set this before importing torch; also support direct Python use.
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        workspace = ':4096:8'
    if workspace not in (':4096:8', ':16:8'):
        message = ('CUBLAS_WORKSPACE_CONFIG is invalid. Restart the kernel and, before importing torch, '
                   "set os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'.")
        if strict:
            raise RuntimeError(message)
        warnings.warn(message, RuntimeWarning, stacklevel=2)
    import numpy as np
    import torch
    torch.set_num_threads(4)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    torch.use_deterministic_algorithms(True, warn_only=not strict)
    return {
        'seed': seed, 'strict': strict,
        'python_random_seeded': True, 'numpy_random_seeded': True,
        'torch_seeded': True, 'cuda_all_devices_seeded': bool(torch.cuda.is_available()),
        'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
        'deterministic_warn_only': torch.is_deterministic_algorithms_warn_only_enabled(),
        'cudnn_benchmark': torch.backends.cudnn.benchmark,
        'cudnn_deterministic': torch.backends.cudnn.deterministic,
        'cuda_matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
        'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
        'float32_matmul_precision': torch.get_float32_matmul_precision(),
        'torch_num_threads': torch.get_num_threads(),
        'CUBLAS_WORKSPACE_CONFIG': workspace,
        'cuda_initialized_before_configuration': cuda_initialized,
        'PYTHONHASHSEED': os.environ.get('PYTHONHASHSEED'),
        'python_hash_seed_note': 'Records process-start configuration; runtime assignment cannot change current hash randomization.',
        'limitations': REPRODUCIBILITY_LIMIT,
    }


def environment_info(dtype):
    """Record the environment without computation or cross-device equivalence claims."""
    import torch
    distributions = ('numpy', 'torch', 'transformers', 'peft', 'accelerate',
                     'huggingface-hub', 'tokenizers', 'safetensors')
    versions = {}
    for name in distributions:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    gpu = []
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            gpu.append({'index': index, 'name': props.name,
                        'compute_capability': [props.major, props.minor],
                        'total_memory_bytes': props.total_memory})
    return {
        'python': platform.python_version(), 'python_executable': sys.executable,
        'platform': platform.platform(), 'packages': versions,
        'cuda_build': torch.version.cuda, 'cudnn': torch.backends.cudnn.version(),
        'cuda_available': torch.cuda.is_available(), 'gpus': gpu,
        'dtype': str(dtype) if dtype is not None else None,
        'torch_initial_seed_at_recording': torch.initial_seed(),
        'deterministic_algorithms_at_recording': torch.are_deterministic_algorithms_enabled(),
        'deterministic_warn_only_at_recording': torch.is_deterministic_algorithms_warn_only_enabled(),
        'cudnn_benchmark_at_recording': torch.backends.cudnn.benchmark,
        'cudnn_deterministic_at_recording': torch.backends.cudnn.deterministic,
        'cuda_matmul_allow_tf32_at_recording': torch.backends.cuda.matmul.allow_tf32,
        'cudnn_allow_tf32_at_recording': torch.backends.cudnn.allow_tf32,
        'torch_num_threads_at_recording': torch.get_num_threads(),
        'attention_implementation': 'sdpa',
        # Keep automatic SDPA dispatch rather than forcing the math backend.
        # Enabled flags indicate allowed backends, not which backend each forward uses.
        'sdpa_backend_enabled': {
            'flash': torch.backends.cuda.flash_sdp_enabled(),
            'memory_efficient': torch.backends.cuda.mem_efficient_sdp_enabled(),
            'math': torch.backends.cuda.math_sdp_enabled(),
            'cudnn': torch.backends.cuda.cudnn_sdp_enabled(),
        },
        'sdpa_backend_note': 'Allowed backends; actual dispatch depends on PyTorch, hardware, dtype, and tensor shapes.',
    }

