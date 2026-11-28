"""Optional next language-only diagnostic: more unique stories, same 8-layer model.
Run only after reviewing the capacity-stage development generations. No LoRA/QA.
"""
assert story_model.config.n_layer==8
assert story_tokens>=80000000
previous_eight_layer_model=story_model
assert attention_probe["loss_error"] < 1e-5 and attention_probe["causal_prefix_invariant"]
story_model=fast_story_model  # identical weights; verified SDPA implementation, no optimizer updates in the probe
previous_story_dir=STORY
previous_story_model_tokens=story_tokens
STORY=BASE/'tiny_qa_lora_runs'/(time.strftime('%Y%m%d_%H%M%S')+'_story_more_data')
STORY.mkdir(exist_ok=False)
shutil.copy2(BASE/'qa_story_diversity_iteration.py',STORY/'experiment.py')
shutil.copy2(BASE/'qa_attention_speed_probe_v2.py',STORY/'attention_speed_probe_v2.py')
# Keep prior documents and add unique documents from the remaining official training shards.
old_story_n=len(story_train)
training_paths=sorted(p for p in story_paths if '/train/' in p and p.endswith('.parquet'))
for shard_index in range(len(training_paths)):
    if len(story_train)>=300000:break
    texts=story_load('train',shard_index)
    shard_order=np.random.default_rng(7231+shard_index).permutation(len(texts))
    for j in shard_order:
        t=texts[int(j)];key=paragraph_key(t)
        if key in story_seen or key in story_val_hashes:continue
        ids=tokenizer.encode(t).ids
        if not 50<=len(ids)<=253 or PT_UNK in ids:continue
        story_seen.add(key)
        story_train.append(dict(index=int(j),source_shard=shard_index,ids=[BOS]+ids+[EOS],hash=key))
        if len(story_train)%25000==0:print('MORE_DATA_PREP',len(story_train),flush=True)
        if len(story_train)>=300000:break
    del texts
assert len(story_train)>old_story_n*1.5
story_unique_tokens=sum(len(r['ids'])-1 for r in story_train)
more_cfg=dict(token_budget=120000000,batch_size=32,lr=2e-4,min_lr=5e-5,warmup_steps=150,
              weight_decay=.01,seed=7240,old_documents=old_story_n,training_documents=len(story_train),
              parent=str(previous_story_dir),parent_stage_tokens=previous_story_model_tokens,
              parameters=story_model.num_parameters(),no_lora=True,attention_implementation="sdpa",attention_probe=attention_probe)
story_cfg=more_cfg
story_metadata=dict(config=more_cfg,model=asdict(story_model.config),sources=story_sources,revision=story_revision,
                    unique_training_documents=len(story_train),unique_training_target_tokens=story_unique_tokens,
                    limitations=['Adds distinct documents, compute and a new optimizer schedule; not an isolated data ablation.',
                                 'Short-story continuation, not QA. Exact validation duplicates excluded; near duplicates not audited.'])
(STORY/'manifest.json').write_text(json.dumps(story_metadata,indent=2))
(STORY/'training_manifest.json').write_text(json.dumps([dict(index=r['index'],source_shard=r.get('source_shard',0),hash=r['hash']) for r in story_train]))
(STORY/'development_probes.json').write_text(json.dumps(story_probe,ensure_ascii=False))
(STORY/'sealed_audit_prompts.json').write_text(json.dumps(story_audit,ensure_ascii=False))
tokenizer.save(str(STORY/'tokenizer.json'))
print('MORE_DATA_READY',len(story_train),story_unique_tokens,STORY,flush=True)
story_train_loader=DataLoader(story_train,batch_size=more_cfg['batch_size'],shuffle=True,num_workers=0,
                              collate_fn=story_collate,generator=torch.Generator().manual_seed(7240))
story_optimizer=story_model.configure_optimizer(more_cfg['lr'],more_cfg['weight_decay'])
amp_scaler=torch.amp.GradScaler('cuda',init_scale=4096)
story_tokens=story_step=story_epoch=0;story_history=[];story_generations=[];story_began=time.perf_counter()
next_snapshot=40000000;running_loss=0.;running_count=0;more_skips=0
story_snapshot()
while story_tokens<more_cfg['token_budget']:
    story_epoch+=1
    for x,y in story_train_loader:
        x,y=x.to(device),y.to(device)
        progress=min(1.,story_tokens/more_cfg['token_budget'])
        lr=more_cfg['min_lr']+(more_cfg['lr']-more_cfg['min_lr'])*.5*(1+math.cos(math.pi*progress))
        lr*=min(1.,(story_step+1)/more_cfg['warmup_steps'])
        for group in story_optimizer.param_groups:group['lr']=lr
        story_model.train();story_optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16):_,loss=story_model(x,y)
        if not torch.isfinite(loss):raise FloatingPointError('more data loss')
        amp_scaler.scale(loss).backward();amp_scaler.unscale_(story_optimizer)
        grad=torch.nn.utils.clip_grad_norm_(story_model.parameters(),1.)
        before=amp_scaler.get_scale();amp_scaler.step(story_optimizer);amp_scaler.update()
        if amp_scaler.get_scale()<before:
            more_skips+=1
            if more_skips>30:raise RuntimeError('too many AMP overflows')
            continue
        if not torch.isfinite(grad):raise FloatingPointError('successful gradient')
        story_step+=1;count=int((y!=-100).sum());story_tokens+=count
        running_loss+=float(loss.detach())*count;running_count+=count
        if story_step%1000==0:
            print('MORE_DATA_TRAIN',story_step,story_tokens,running_loss/running_count,round(time.perf_counter()-story_began,1),flush=True)
            running_loss=0.;running_count=0
        if story_tokens>=next_snapshot:
            story_snapshot();next_snapshot+=40000000
            (STORY/'amp_state.json').write_text(json.dumps(dict(skipped_updates=more_skips,scaler=amp_scaler.state_dict())))
        if story_tokens>=more_cfg['token_budget']:break
story_export_report()
(STORY/'inspection_bundle.json').write_text(json.dumps(dict(history=story_history,generations=story_generations,manifest=story_metadata),ensure_ascii=False))
print('MORE_DATA_COMPLETE',STORY,flush=True)
