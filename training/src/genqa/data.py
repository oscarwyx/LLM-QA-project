"""Rebuild SQuAD 1.1 splits from four public source files.

Training-sample selection occurs later. Paths are relative to the package root.
Outputs use UTF-8/LF; manifests omit timestamps and machine-specific paths.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import string
import tempfile
import unicodedata
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[2]
SPLIT_PRIORITY = {'squad_test': 0, 'validation': 1, 'train': 2}


def sha256_file(path):
    """Hash large files in chunks."""
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def _sha(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def _path(path):
    path = Path(path)
    return path.resolve() if path.is_absolute() else (REPO_ROOT/path).resolve()


def _words(text):
    return re.findall(r'\w+', unicodedata.normalize('NFKC', text).casefold())


def normalize_text(text):
    """Normalize for deduplication; preserve original model inputs."""
    return ' '.join(_words(text))


def _answer_norm(text):
    text = ''.join(character for character in text.lower() if character not in string.punctuation)
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', text).split())


def _rank(seed, scope, value):
    return _sha(f'article-study:{seed}:{scope}:{value}')


def _test_rank(seed, scope, value):
    return _sha(f'public-squad:{seed}:{scope}:{value}')


def _fivegrams(text):
    words = _words(text)
    return {tuple(words[i:i+5]) for i in range(max(0, len(words)-4))}


def _near(a_len, b_len, common):
    if not common:
        return False
    return common/(a_len+b_len-common) >= .5 or (common >= 20 and common/min(a_len,b_len) >= .5)


def near_duplicate_components(contexts):
    """Find lexical near-duplicates with an exact inverted index and union-find.

    Merge if 5-gram Jaccard >= 0.5, or containment >= 0.5 with >= 20 shared
    5-grams. Also merge identical normalized short texts. Return components
    and qualifying edge counts; reference answers do not determine representatives.
    """
    contexts = list(contexts)
    grams = [_fivegrams(text) for text in contexts]
    inverted, exact = defaultdict(list), defaultdict(list)
    for i, (text, values) in enumerate(zip(contexts, grams)):
        exact[normalize_text(text)].append(i)
        for value in values:
            inverted[value].append(i)
    parent = list(range(len(contexts)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        x, y = find(a), find(b)
        if x != y:
            parent[max(x,y)] = min(x,y)

    edge_count = 0
    for i, values in enumerate(grams):
        candidates = Counter(j for value in values for j in inverted[value] if j < i)
        for j, common in candidates.items():
            if _near(len(values), len(grams[j]), common):
                union(i, j)
                edge_count += 1
        for j in exact[normalize_text(contexts[i])]:
            if j < i:
                union(i, j)
    groups = defaultdict(list)
    for i in range(len(contexts)):
        groups[find(i)].append(i)
    return list(groups.values()), edge_count


def _download_sources(raw_dir, download):
    config_path = REPO_ROOT/'configs/data_sources.json'
    config = json.loads(config_path.read_text(encoding='utf-8'))
    sources = config['sources']
    required = {'squad_train','squad_test','original_train','original_dev'}
    if set(sources) != required:
        raise ValueError('Source config must contain exactly four public MRQA/SQuAD files')
    raw_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, info in sources.items():
        path = raw_dir/info['filename']
        if not path.exists():
            if not download:
                raise FileNotFoundError(f'Missing source file in offline mode: {path}')
            temporary = path.with_name(path.name+'.part')
            request = urllib.request.Request(info['url'],headers={'User-Agent':'LLM-project-data/1.0'})
            with urllib.request.urlopen(request,timeout=180) as response, temporary.open('wb') as stream:
                shutil.copyfileobj(response,stream)
            if temporary.stat().st_size != info['bytes'] or sha256_file(temporary) != info['sha256']:
                raise ValueError(f'Download checksum failed; .part retained: {name}')
            temporary.replace(path)
        if path.stat().st_size != info['bytes'] or sha256_file(path) != info['sha256']:
            raise ValueError(f'Source version mismatch; cache unchanged: {path}')
        paths[name] = path
    return paths, sources, sha256_file(config_path)


def _article_map(path):
    payload = json.loads(path.read_text(encoding='utf-8'))
    result = {}
    for article in payload['data']:
        for paragraph in article['paragraphs']:
            for qa in paragraph['qas']:
                if qa['id'] in result:
                    raise ValueError(f'Duplicate original SQuAD ID: {qa["id"]}')
                result[qa['id']] = {'article_title':article['title'],'question':qa['question']}
    return result


def load_mrqa(path, source_split, articles, expected_examples=None):
    """Use MRQA qid as the run ID; original SQuAD IDs align articles only."""
    rows, seen = [], set()
    with gzip.open(path,'rt',encoding='utf-8') as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            if 'header' in record:
                continue
            context = record.get('context')
            if not isinstance(context,str) or not context.strip():
                raise ValueError('MRQA context is empty or invalid')
            context_hash = _sha(' '.join(context.split()))
            normalized_context = _answer_norm(context)
            for qa in record['qas']:
                qid, original_id = qa['qid'], qa['id']
                if not isinstance(qid,str) or not qid or qid in seen:
                    raise ValueError(f'Invalid or duplicate MRQA qid: {qid}')
                seen.add(qid)
                question, answers = qa['question'], qa['answers']
                if not isinstance(question,str) or not question.strip():
                    raise ValueError(f'Empty question: {qid}')
                if not isinstance(answers,list) or not answers or any(not isinstance(a,str) or not a.strip() for a in answers):
                    raise ValueError(f'SQuAD 1.1 requires valid reference answers: {qid}')
                original = articles.get(original_id)
                if original is None or normalize_text(question) != normalize_text(original['question']):
                    raise ValueError(f'MRQA/original SQuAD question ID mismatch: {qid}')
                rows.append({'id':qid,'qid':qid,'dataset':'SQuAD','source_split':source_split,
                             'context':context,'question':question,'answers':list(answers),
                             'context_hash':context_hash,
                             'question_context_hash':_sha(context_hash+'\n'+' '.join(question.split())),
                             'gold_present_in_raw_context_normalized':any(_answer_norm(a) and _answer_norm(a) in normalized_context for a in answers),
                             'article_title':original['article_title'],'source_original_id':original_id})
    if expected_examples is not None and len(rows) != expected_examples:
        raise ValueError(f'MRQA row count {len(rows)} != expected {expected_examples}')
    return rows


def _merge_question_context(rows):
    """Merge references for duplicate question/context pairs; keep the first qid."""
    unique, removed = {}, 0
    for row in rows:
        key = row['question_context_hash']
        if key in unique:
            first = unique[key]
            first['answers'] = list(dict.fromkeys(first['answers']+row['answers']))
            first.setdefault('merged_source_ids',[first['id']]).append(row['id'])
            removed += 1
        else:
            unique[key] = {**row,'answers':list(row['answers'])}
    return list(unique.values()), removed


def _summary(rows):
    return {'n':len(rows),'articles':len({row['article_title'] for row in rows}),
            'contexts':len({row['context_hash'] for row in rows}),
            'article_titles':sorted({row['article_title'] for row in rows})}


def build_splits(train_rows, dev_rows, seed=42, validation_size=256, test_articles=45, test_per_article=20):
    """Split articles, then remove cross-split context/question overlap.

    Resolve conflicts in order: public dev, validation, training. Select test
    articles and questions by hash after cleaning, without answers or model scores.
    """
    if type(seed) is not int or any(type(value) is not int or value < 1 for value in (validation_size,test_articles,test_per_article)):
        raise ValueError('seed must be an integer and sample counts positive integers')
    source_ids = [row['id'] for row in train_rows+dev_rows]
    if len(source_ids) != len(set(source_ids)):
        raise ValueError('Duplicate run IDs across public train/dev')
    train, merged_train = _merge_question_context(train_rows)
    dev, merged_dev = _merge_question_context(dev_rows)
    dev_titles = {row['article_title'] for row in dev}
    source_train_titles = {row['article_title'] for row in train}
    shared_titles = source_train_titles & dev_titles
    removed_shared_articles = sum(row['article_title'] in shared_titles for row in train)
    train = [row for row in train if row['article_title'] not in shared_titles]
    titles = sorted({row['article_title'] for row in train}, key=lambda title:(_rank(seed,'article-fold',title),title))
    if len(titles) < 2:
        raise ValueError('At least two training-source articles are required for train/validation splitting')
    validation_titles = set(titles[:max(1,round(.1*len(titles)))])
    assigned = [{**row,'split':'validation' if row['article_title'] in validation_titles else 'train'} for row in train]
    assigned += [{**row,'split':'squad_test'} for row in dev]
    contexts = sorted({row['context'] for row in assigned})
    positions = {text:i for i,text in enumerate(contexts)}
    grouped_rows = defaultdict(list)
    for row in assigned:
        grouped_rows[positions[row['context']]].append(row)
    components, edge_count = near_duplicate_components(contexts)
    owners = {}
    for component in components:
        priority = min(SPLIT_PRIORITY[row['split']] for i in component for row in grouped_rows[i])
        eligible = [i for i in component if any(SPLIT_PRIORITY[row['split']] == priority for row in grouped_rows[i])]
        chosen = min(eligible,key=lambda i:(_rank(seed,'context-canonical',contexts[i]),contexts[i]))
        eligible_rows = [row for row in grouped_rows[chosen] if SPLIT_PRIORITY[row['split']] == priority]
        title = min({row['article_title'] for row in eligible_rows},key=lambda title:(_rank(seed,'context-article-owner',title),title))
        owner = (chosen,eligible_rows[0]['split'],title,_sha('public-near-component:'+normalize_text(contexts[chosen])))
        for i in component:
            owners[i] = owner
    after_context, removals = defaultdict(list), Counter()
    for row in assigned:
        i = positions[row['context']]
        chosen, split, title, component_id = owners[i]
        if i != chosen or row['split'] != split or row['article_title'] != title:
            removals[row['split']] += 1
            continue
        after_context[split].append({**row,'group_id':'article:'+title,'near_component_id':component_id})
    cleaned, seen_questions, removed_questions = {}, set(), {}
    for split in SPLIT_PRIORITY:
        result = []
        for row in sorted(after_context[split],key=lambda row:(_rank(seed,'question-canonical',row['id']),row['id'])):
            question = normalize_text(row['question'])
            if question in seen_questions:
                continue
            seen_questions.add(question)
            result.append(row)
        cleaned[split] = result
        removed_questions[split] = len(after_context[split])-len(result)
    if not cleaned['train'] or len(cleaned['validation']) < validation_size:
        raise ValueError('Cleaning left no training data or too few validation questions')
    validation = sorted(cleaned['validation'],key=lambda row:(_rank(seed,'validation-sample',row['id']),row['id']))[:validation_size]
    test_by_article = defaultdict(list)
    for row in cleaned['squad_test']:
        test_by_article[row['article_title']].append(row)
    eligible_titles = [title for title, group in test_by_article.items() if len(group) >= test_per_article]
    if len(eligible_titles) < test_articles:
        raise ValueError(f'Test articles with >= {test_per_article} questions: {len(eligible_titles)} available; {test_articles} requested')
    chosen_titles = sorted(eligible_titles,key=lambda title:(_test_rank(seed,'article',title),title))[:test_articles]
    test = []
    for title in chosen_titles:
        test.extend(sorted(test_by_article[title],key=lambda row:(_test_rank(seed,'question:'+title,row['id']),row['id']))[:test_per_article])
    splits = {'train':cleaned['train'],'validation_full':cleaned['validation'],'validation':validation,
              'test_full':cleaned['squad_test'],'squad_test':test}
    # Check isolation across full candidate pools, not only sampled questions.
    fields = {'id':lambda row:row['id'],'article':lambda row:row['article_title'],
              'context':lambda row:normalize_text(row['context']),'question':lambda row:normalize_text(row['question']),
              'near_component':lambda row:row['near_component_id']}
    checks = {}
    for a,b in [('train','validation_full'),('train','test_full'),('validation_full','test_full')]:
        counts = {name:len({get(row) for row in splits[a]} & {get(row) for row in splits[b]}) for name,get in fields.items()}
        if any(counts.values()):
            raise AssertionError(f'Split isolation failed: {a}/{b}: {counts}')
        checks[a+'__'+b] = counts
    stats = {'source_train_n':len(train_rows),'source_dev_n':len(dev_rows),
             'merged_duplicate_question_context_rows':{'train':merged_train,'dev':merged_dev},
             'train_articles_also_in_dev_removed':sorted(shared_titles),'train_rows_removed_for_shared_dev_article':removed_shared_articles,
             'assigned_train_article_count':len(titles)-len(validation_titles),'assigned_validation_article_count':len(validation_titles),
             'source_contexts':len(contexts),'near_components':len(components),'near_edges':edge_count,
             'noncanonical_contexts':len(contexts)-len(components),'context_rows_removed_by_split':dict(removals),
             'normalized_question_rows_removed_by_split':removed_questions,
             'eligible_test_articles':len(eligible_titles),'selected_test_article_titles':chosen_titles,
             'excluded_undersized_test_articles':{title:len(group) for title,group in sorted(test_by_article.items()) if len(group) < test_per_article},
             'cross_split_checks':checks,'split_counts':{key:_summary(value) for key,value in splits.items()}}
    return splits, stats


def _write_bytes(path, content):
    """Atomically replace this function's outputs only; preserve other files."""
    with tempfile.NamedTemporaryFile(dir=path.parent,prefix=path.name+'.',suffix='.tmp',delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(content)
    try:
        os.replace(temporary,path)
    finally:
        if temporary.exists():
            temporary.unlink()


def prepare_data(raw_dir, output_dir, seed=42, validation_size=256, test_articles=45, test_per_article=20, download=True):
    """Download/verify sources and write deterministic article-separated splits.

    download=False uses cached sources offline. Keep the full training pool;
    select 2,048 fine-tuning samples after tokenization. Re-evaluate new test
    splits rather than reusing scores from different questions.
    """
    raw_dir, output_dir = _path(raw_dir), _path(output_dir)
    paths, sources, config_hash = _download_sources(raw_dir,download)
    train = load_mrqa(paths['squad_train'],'train',_article_map(paths['original_train']),sources['squad_train']['expected_examples'])
    dev = load_mrqa(paths['squad_test'],'dev',_article_map(paths['original_dev']),sources['squad_test']['expected_examples'])
    splits, stats = build_splits(train,dev,seed,validation_size,test_articles,test_per_article)
    output_dir.mkdir(parents=True,exist_ok=True)
    filenames = {'train':'train.jsonl','validation_full':'validation.full.jsonl','validation':'validation.jsonl',
                 'test_full':'test.full.jsonl','squad_test':'squad_test.jsonl'}
    files = {}
    for name, rows in splits.items():
        path = output_dir/filenames[name]
        content = ''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in rows).encode('utf-8')
        _write_bytes(path,content)
        files[name] = {'path':filenames[name],'sha256':sha256_file(path),'bytes':path.stat().st_size,'n':len(rows)}
    preparation_config = {'seed':seed,'validation_fraction':.1,'validation_size':validation_size,
                          'test_articles':test_articles,'test_per_article':test_per_article}
    manifest = {'schema_version':1,'complete':True,'dataset':'MRQA 2019 SQuAD / SQuAD 1.1',
                'config':preparation_config,
                'preparation_config_sha256':_sha(json.dumps(preparation_config,sort_keys=True,separators=(',',':'))),
                'sources':sources,'data_sources_config_sha256':config_hash,'preparation_code_sha256':sha256_file(Path(__file__)),
                'files':files,'statistics':stats,
                'method':{'normalization':'Unicode NFKC/casefold/word tokens; raw inputs unchanged',
                          'near_duplicate':'5-word Jaccard>=0.5 OR smaller-set containment>=0.5 with >=20 shared; normalized exact also merged',
                          'ownership_priority':['official_dev','validation','train'],
                          'article_split':'SHA256(article-study:seed:article-fold:title), first rounded 10% validation',
                          'test_selection':'Eligible public dev articles ranked by SHA256(public-squad:seed:article:title); questions by SHA256(public-squad:seed:question:title:id)',
                          'history_files_accessed':False,'model_scores_used':False,'output_encoding':'UTF-8 LF'},
                'notes_zh':['Splits are rebuilt from public sources without previous snapshots, predictions, scores, or exclusion lists.',
                            'New test questions require fresh model evaluation; previous scores are not current results.',
                            'Project test questions come from public dev, not the hidden official test; pretraining exposure is unknown.',
                            'Lexical deduplication cannot remove all paraphrases; test.full is the cleaned public pool, not a new unused holdout.']}
    encoded = (json.dumps(manifest,ensure_ascii=False,indent=2)+'\n').encode('utf-8')
    _write_bytes(output_dir/'manifest.json',encoded)
    return manifest
