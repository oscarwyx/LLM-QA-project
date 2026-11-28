"""Prepare a new WikiText pool and a nested small pool; never reads QA answers.

Use the already downloaded pinned first WikiText train shard. Exclude all old
training titles, LM validation titles, all SQuAD training titles/13-grams, and
13-word overlap with the actual old Wikipedia pool. Both new pools consist of
full 254-target rows, giving equal targets per update in the later comparison.
"""
import array
import collections
import hashlib
import json
import math
import pathlib
import random
import re
import time
import unicodedata

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

ROOT = pathlib.Path(__file__).resolve().parents[1]
STUDY = ROOT / 'output/colab/pretrain_factor_study'
OUT = STUDY / 'natural_diversity'
SOURCE = ROOT / 'output/experiments/wikitext103_natural_20261117'
OLD = ROOT / 'output/experiments/pretrain_68m_natural_20261117'
HEADING = re.compile(r'^\s*=\s*([^=\n]+?)\s*=\s*$')
WORDS = re.compile(r'[^\W_]+')

def load(p):
    return json.loads(p.read_text())

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8388608), b''):
            h.update(b)
    return h.hexdigest()

def normalize(s):
    return unicodedata.normalize('NFKC', s).casefold()

def title_norm(s):
    return ''.join(c for c in normalize(s) if c.isalnum())

def clean(s):
    s = unicodedata.normalize('NFKC', s).replace(' @-@ ', '-').replace(' @,@ ', ',').replace(' @.@ ', '.')
    return re.sub(r'\s+([.,!?;:%])', r'\1', s).strip()

def grams(text):
    w = WORDS.findall(normalize(text))
    return (int.from_bytes(hashlib.blake2b(' '.join(w[i:i + 13]).encode(), digest_size=8).digest(), 'little')
            for i in range(len(w) - 12))

def articles(path, keep_last=False):
    title, parts = None, []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=8192, columns=['text']):
        for s in batch.column(0).to_pylist():
            m = HEADING.match(s)
            if m:
                if title is not None:
                    yield title, '\n'.join(parts)
                title, parts = m.group(1).strip(), []
            elif title is not None and s.strip():
                parts.append(s.strip())
    if title is not None and keep_last:
        yield title, '\n'.join(parts)

def main():
    started = time.time()
    OUT.mkdir(exist_ok=True)
    assert not (OUT / 'complete.json').exists(), 'Existing preparation is immutable; use a new version for changes.'
    source_manifest = load(SOURCE / 'provenance.json')
    for f in source_manifest['downloaded_files']:
        assert sha(SOURCE / f['name']) == f['sha256']
    old = load(OLD / 'data_manifest.json')
    raw = np.load(STUDY / 'corpus.npz')
    assert sha(STUDY / 'corpus.npz') == load(STUDY / 'checksums.json')['corpus.npz']
    tok = Tokenizer.from_file(str(ROOT / 'output/colab/tiny_smol_matched/tiny_smol_matched_bundle/tokenizer.json'))
    bos, unk = tok.token_to_id('<bos>'), tok.token_to_id('<unk>')
    parent_titles = {title_norm(s) for s in old['train_titles']}
    valid_titles = {title_norm(t) for t, _ in articles(SOURCE / 'validation-00000-of-00001.parquet', True)}
    qa = load(ROOT / 'output/experiments/squad_posttraining_data/train-v1.1.json')
    qa_titles = {title_norm(a['title']) for a in qa['data']}
    qa_grams = set()
    for a in qa['data']:
        for par in a['paragraphs']:
            qa_grams.update(grams(par['context']))
    del qa
    print('QA exclusion grams', len(qa_grams), flush=True)

    # A compact sorted64-bit set avoids storing millions of Python strings.
    parent_hash_path = OUT / 'old_wiki_13gram64.npy'
    if parent_hash_path.exists():
        parent_grams = np.load(parent_hash_path)
    else:
        values = array.array('Q')
        ids, offsets = raw['wiki_ids'], raw['wiki_offsets']
        title, pieces = None, []
        for start in range(0, len(offsets) - 1, 512):
            seqs = [ids[offsets[i]:offsets[i + 1]].tolist() for i in range(start, min(start + 512, len(offsets) - 1))]
            for i, text in enumerate(tok.decode_batch(seqs, skip_special_tokens=True), start):
                this_title = old['training_window_ids'][i]['title']
                if title is not None and this_title != title:
                    values.extend(grams(''.join(pieces)))
                    pieces = []
                title = this_title
                pieces.append(text)
        values.extend(grams(''.join(pieces)))
        parent_grams = np.unique(np.frombuffer(values, dtype=np.uint64))
        np.save(parent_hash_path, parent_grams)
        del values
    print('Old Wikipedia exclusion grams', len(parent_grams), flush=True)

    flat = array.array('H')
    offsets = array.array('Q', [0])
    metadata = []
    seen_articles, seen_windows = set(), set()
    stats = collections.Counter()
    target_rows = math.ceil(32000000 / 254)
    for title, text in articles(SOURCE / 'train-00000-of-00002.parquet'):
        nt = title_norm(title)
        if nt in parent_titles:
            stats['old_title_removed'] += 1
            continue
        if nt in valid_titles or nt in qa_titles:
            stats['qa_or_validation_title_removed'] += 1
            continue
        h = hashlib.sha256(normalize(text).encode()).hexdigest()
        if h in seen_articles:
            stats['duplicate_article_removed'] += 1
            continue
        seen_articles.add(h)
        gs = np.fromiter(grams(clean(text)), dtype=np.uint64)
        if any(int(g) in qa_grams for g in gs):
            stats['qa_13word_article_removed'] += 1
            continue
        pos = np.searchsorted(parent_grams, gs)
        valid = pos < len(parent_grams)
        if np.any(parent_grams[pos[valid]] == gs[valid]):
            stats['old_pool_13word_article_removed'] += 1
            continue
        encoded = tok.encode(clean(text)).ids
        added = False
        for offset in range(0, len(encoded) - 253, 254):
            part = encoded[offset:offset + 254]
            if unk in part:
                stats['unk_window_removed'] += 1
                continue
            window_hash = hashlib.sha256(np.asarray(part, dtype=np.uint16).tobytes()).hexdigest()
            if window_hash in seen_windows:
                stats['duplicate_window_removed'] += 1
                continue
            seen_windows.add(window_hash)
            flat.extend([bos] + part)
            offsets.append(len(flat))
            metadata.append(dict(title=title, offset=offset, sha256=window_hash))
            added = True
            if len(metadata) >= target_rows:
                break
        if added:
            stats['articles_used'] += 1
        if added and stats['articles_used'] % 200 == 0:
            print('NEW_POOL', stats['articles_used'], 'articles', len(metadata) * 254, 'targets', flush=True)
        if len(metadata) >= target_rows:
            break
    assert len(metadata) >= target_rows, f'Only {len(metadata)*254} eligible tokens; inspect before changing target or source.'
    large_ids = np.asarray(flat, dtype=np.uint16)
    large_offsets = np.asarray(offsets, dtype=np.uint64)
    small_indices = np.random.default_rng(26112603).permutation(len(metadata))[:math.ceil(2000000 / 254)]
    small_rows = large_ids.reshape(-1, 255)[small_indices]
    arrays = dict(wiki_large_ids=large_ids, wiki_large_offsets=large_offsets,
                  wiki_small_ids=small_rows.reshape(-1), wiki_small_offsets=np.arange(len(small_rows) + 1, dtype=np.uint64) * 255)
    for name in ['wiki_validation_ids', 'wiki_validation_offsets', 'story_validation_ids', 'story_validation_offsets']:
        arrays[name] = raw[name]
    corpus = OUT / 'new_wiki_diversity.npz'
    np.savez_compressed(corpus, **arrays)
    assert np.array_equal(arrays['wiki_small_ids'].reshape(-1, 255), arrays['wiki_large_ids'].reshape(-1, 255)[small_indices])
    info = dict(status='prepared_not_trained', source=source_manifest, large_rows=len(metadata),
                large_unique_targets=len(metadata) * 254, small_rows=len(small_rows), small_unique_targets=len(small_rows) * 254,
                small_subset_seed=26112603, small_indices=small_indices.tolist(), rows=metadata,
                exclusions=dict(stats), parent_13gram_count=len(parent_grams), qa_13gram_count=len(qa_grams),
                corpus_sha256=sha(corpus), tokenizer_sha256=sha(ROOT / 'output/colab/tiny_smol_matched/tiny_smol_matched_bundle/tokenizer.json'),
                limitations=['Pinned WikiText first shard only; no claim of broad web diversity.',
                             'Exact13-word exclusion is conservative and cannot eliminate semantic or shorter overlap.',
                             'WikiText heading parser matches the original preparation; formula-like headings can be treated as boundaries.',
                             'Both pools omit short trailing fragments to fix each row at254 targets.',
                             'Nested small versus large pool changes repeat rate and coverage together; report the actual unique counts.'])
    (OUT / 'manifest.json').write_text(json.dumps(info, ensure_ascii=False, indent=2))
    compact = {k: v for k, v in info.items() if k not in ['rows', 'small_indices']}
    compact['seconds'] = time.time() - started
    (OUT / 'complete.json').write_text(json.dumps(compact, ensure_ascii=False, indent=2))
    print(json.dumps(compact, ensure_ascii=False, indent=2), flush=True)

if __name__ == '__main__':
    main()
