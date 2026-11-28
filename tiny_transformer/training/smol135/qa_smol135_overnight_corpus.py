"""Prepare a bounded, pinned FineWeb-Edu pool on a CPU batch node."""
import argparse
import collections
import concurrent.futures
import hashlib
import json
import os
import random
import time
from pathlib import Path
os.environ['TOKENIZERS_PARALLELISM']='false'
os.environ['HF_HUB_DISABLE_XET']='1'
os.environ['USE_TF']='0'
os.environ.pop('HF_HUB_OFFLINE',None)
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer
from qa_prepare_natural_diversity import grams

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/experiments/smol135_overnight_20261127/fresh_data'
OLD=ROOT/'output/experiments/smol135_nersc_20261126'
BLOCKED=None
TOK=None

def init_worker():
    global BLOCKED,TOK
    BLOCKED=set(np.load(OUT/'blocked_13grams.npy').tolist())
    TOK=Tokenizer.from_file(str(ROOT/'output/models/SmolLM2-135M/tokenizer.json'))

def process(chunk):
    result=[];stats=collections.Counter()
    for r in chunk:
        text=r['text']
        if len(text)<200 or len(text)>200000:stats['length_excluded']+=1;continue
        if r.get('int_score',3)<3:stats['score_excluded']+=1;continue
        if any(g in BLOCKED for g in grams(text)):stats['13gram_excluded']+=1;continue
        ids=TOK.encode(text,add_special_tokens=False).ids+[0]
        result.append((ids,hashlib.sha256(text.encode()).hexdigest(),r.get('id'),r.get('url')))
    return result,dict(stats)

def save(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2));tmp.replace(path)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--tokens',type=int,default=1_500_000_000);ap.add_argument('--workers',type=int,default=16);a=ap.parse_args()
    ready=OUT/'web_data_ready.json'
    if ready.exists():print('WEB_DATA_ALREADY_READY',ready.read_text());return
    source=json.loads((OUT/'fineweb_source.json').read_text());files=list(source['files']);random.Random(8).shuffle(files)
    out=np.lib.format.open_memmap(OUT/'fineweb_edu.npy',mode='w+',dtype=np.uint16,shape=(a.tokens+1,))
    count=0;docs=0;seen={json.loads(line)['text_sha256'] for line in (OLD/'web_documents.jsonl').open()};previous_documents=len(seen);stats=collections.Counter();used=[];started=time.time()
    with (OUT/'web_documents.jsonl').open('w') as metadata,concurrent.futures.ProcessPoolExecutor(max_workers=a.workers,initializer=init_worker) as pool:
        for name in files:
            path=Path(hf_hub_download(source['repo'],name,repo_type='dataset',revision=source['revision'],cache_dir=ROOT/'data_cache'))
            with path.open('rb') as f:source_sha=hashlib.file_digest(f,'sha256').hexdigest()
            used.append(dict(file=name,sha256=source_sha,bytes=path.stat().st_size))
            print('DOWNLOADED',name,path.stat().st_size,flush=True)
            reader=pq.ParquetFile(path);cols=[x for x in ['text','id','url','int_score'] if x in reader.schema.names]
            for batch in reader.iter_batches(batch_size=512,columns=cols):
                rr=batch.to_pylist();chunks=[rr[i:i+32] for i in range(0,len(rr),32)]
                for records,removed in pool.map(process,chunks):
                    stats.update(removed)
                    for ids,h,docid,url in records:
                        if h in seen:stats['duplicates']+=1;continue
                        seen.add(h);take=min(len(ids),len(out)-count)
                        if take<=0:break
                        out[count:count+take]=ids[:take]
                        metadata.write(json.dumps(dict(id=docid,url=url,text_sha256=h,start=count,end=count+take,truncated=take<len(ids)))+'\n')
                        count+=take;docs+=1
                    if count==len(out):break
                if docs%1000<512:
                    out.flush();info=dict(tokens=count,documents=docs,seconds=time.time()-started,excluded=dict(stats))
                    save(OUT/'web_data_progress.json',info);print('PREPARE',json.dumps(info),flush=True)
                if count==len(out):break
            if count==len(out):break
    assert count==len(out),(count,len(out))
    out.flush();del out
    with (OUT/'fineweb_edu.npy').open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
    manifest=dict(source=source,used_files=used,target_tokens=count-1,documents=docs,sha256=digest,excluded_previous_corpus_documents=previous_documents,previous_corpus_sha256=json.loads((OLD/'web_data_ready.json').read_text())['sha256'],
        tokenizer='Official SmolLM2-135M tokenizer',excluded=dict(stats),seconds=time.time()-started,
        recipe='FineWeb-Edu sample-10BT, native score>=3, exact13-word QA/LM-validation exclusion, exact-text dedup, document EOS packing.',
        caveats=['One educational-web component, not the complete official SmolLM2 data mixture.',
                 'Exact13-word filtering does not rule out shorter or semantic overlap.',
                 'The final document may be truncated at the fixed token cap.'])
    save(ready,manifest);print('WEB_DATA_READY',json.dumps({k:manifest[k] for k in ['target_tokens','documents','sha256','seconds']}),flush=True)

if __name__=='__main__':main()
