"""Validate LoRA merging in IEEE FP32 and recover completed adapter evaluations."""
import hashlib
import math
import random
import time

import torch
from peft import PeftModel

import qa_smol135_control as core


def checked_merge(model, rows, device, destination):
    model.gradient_checkpointing_disable()
    model.eval()
    x, mask, _ = core.batch(rows, device, True)
    cuda = device == 'cuda'
    previous = torch.backends.cuda.matmul.allow_tf32 if cuda else None
    previous_cudnn = torch.backends.cudnn.allow_tf32 if cuda else None
    audit = dict(tolerance=0.002, check_precision='IEEE FP32, autocast disabled',
                 original_allow_tf32=previous)
    try:
        with torch.no_grad(), torch.autocast(device, enabled=False):
            if cuda:
                torch.backends.cuda.matmul.allow_tf32 = True
                approximate_before = model(input_ids=x, attention_mask=mask, use_cache=False).logits.detach()
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
            before = model(input_ids=x, attention_mask=mask, use_cache=False).logits.detach()
            merged = model.merge_and_unload(safe_merge=True)
            after = merged(input_ids=x, attention_mask=mask, use_cache=False).logits.detach()
            audit['ieee_fp32_max_abs'] = float((before - after).abs().max())
            if cuda:
                torch.backends.cuda.matmul.allow_tf32 = True
                approximate_after = merged(input_ids=x, attention_mask=mask, use_cache=False).logits.detach()
                audit['tf32_max_abs'] = float((approximate_before - approximate_after).abs().max())
    finally:
        if cuda:
            torch.backends.cuda.matmul.allow_tf32 = previous
            torch.backends.cudnn.allow_tf32 = previous_cudnn
    audit['passed'] = math.isfinite(audit['ieee_fp32_max_abs']) and audit['ieee_fp32_max_abs'] < audit['tolerance']
    core.save(destination / 'merge_validation.json', audit)
    assert audit['passed'], f'LoRA merge differs even in IEEE FP32: {audit}'
    return merged, audit


def recover_evaluation(source, label, seed, device):
    dest = core.OUT / 'qa' / label / f'seed{seed}'
    protocol = core.load(dest / 'protocol.json')
    data = core.load(core.OUT / 'qa_data.json')
    history = core.load(dest / 'history.json')
    hp = core.DEFAULT_TRAINING
    steps = hp['epochs'] * math.ceil(len(data['train']) / 16)
    assert protocol['seed'] == seed and protocol['label'] == label
    assert protocol['team_hparams'] == hp
    assert protocol['qa_sha256'] == core.sha(core.OUT / 'qa_data.json')
    assert history[-1]['step'] == steps == protocol['planned_steps']
    source_path = core.MODEL / 'model.safetensors' if source == 'official' else source
    assert protocol['source_sha256'] == core.sha(source_path)
    start = time.perf_counter()
    model = PeftModel.from_pretrained(core.build(source, device), dest / 'adapter', is_trainable=True)
    assert core.tensor_hash(model, True) == protocol['frozen_base_before']
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == protocol['trainable_parameters']
    adapter_hash = core.sha(dest / 'adapter' / 'adapter_model.safetensors')
    core.event('recover_qa_evaluation', model=label, seed=seed, trained_steps=steps)
    merged, audit = checked_merge(model, data['dev'][:2], device, dest)
    targets = 0
    orderhash = hashlib.sha256()
    for epoch in range(hp['epochs']):
        order = list(range(len(data['train'])))
        random.Random(seed + epoch).shuffle(order)
        for off in range(0, len(order), 16):
            rr = [data['train'][i] for i in order[off:off + 16]]
            targets += sum(len(r['answer']) for r in rr)
            orderhash.update('|'.join(r['qid'] for r in rr).encode())
    result = dict(dev=core.evaluate(merged, data['dev'], device, dest / 'dev.json'),
                  train128=core.evaluate(merged, data['train'][:128], device, dest / 'train128.json'),
                  frozen_base_unchanged=True, merge_max_abs=audit['ieee_fp32_max_abs'],
                  merge_validation=audit, seed=seed, model=label, steps=steps,
                  supervised_tokens=targets, order_sha256=orderhash.hexdigest(),
                  seconds=history[-1]['seconds'] + time.perf_counter() - start,
                  recovered_completed_adapter=True, adapter_sha256=adapter_hash,
                  recovery_evaluation_seconds=time.perf_counter() - start)
    assert adapter_hash == core.sha(dest / 'adapter' / 'adapter_model.safetensors')
    core.save(dest / 'result.json', result)
    core.report()
    del model, merged
    core.clear(device)
    return result
