"""Continue language training after reviewing the more-data development outputs.
Retain the learned weights and AdamW moments; no LoRA or QA labels.
"""
assert story_tokens>=120000000 and len(story_train)==300000
assert story_model.config.n_layer==8
consolidation_parent=STORY
consolidation_parent_tokens=story_tokens
STORY=BASE/'tiny_qa_lora_runs'/(time.strftime('%Y%m%d_%H%M%S')+'_story_consolidation')
STORY.mkdir(exist_ok=False)
shutil.copy2(BASE/'qa_story_consolidation.py',STORY/'experiment.py')
consolidation_cfg=dict(token_budget=200000000,batch_size=32,lr=1.5e-4,min_lr=4e-5,
                       warmup_steps=100,seed=8240,parent=str(consolidation_parent),
                       parent_stage_tokens=consolidation_parent_tokens,optimizer_moments_retained=True,
                       parameters=story_model.num_parameters(),no_lora=True,attention_implementation='sdpa')
story_cfg=consolidation_cfg
story_metadata=dict(config=story_cfg,model=asdict(story_model.config),sources=story_sources,revision=story_revision,
                    unique_training_documents=len(story_train),unique_training_target_tokens=story_unique_tokens,
                    limitations=['Continues training with a new LR schedule; not a controlled causal ablation.',
                                 'Short-story continuation, not QA. Exact validation duplicates excluded; near duplicates not audited.'])
(STORY/'manifest.json').write_text(json.dumps(story_metadata,indent=2))
for name in ['training_manifest.json','development_probes.json','sealed_audit_prompts.json','tokenizer.json','attention_speed_probe_v2.py']:
    shutil.copy2(consolidation_parent/name,STORY/name)
story_train_loader=DataLoader(story_train,batch_size=story_cfg['batch_size'],shuffle=True,num_workers=0,
                             collate_fn=story_collate,generator=torch.Generator().manual_seed(story_cfg['seed']))
story_tokens=story_step=story_epoch=0;story_history=[];story_generations=[];story_began=time.perf_counter()
next_snapshot=50000000;running_loss=0.;running_count=0;consolidation_skips=0
story_snapshot()
while story_tokens<story_cfg['token_budget']:
    story_epoch+=1
    for x,y in story_train_loader:
        x,y=x.to(device),y.to(device)
        progress=min(1.,story_tokens/story_cfg['token_budget'])
        scheduled=story_cfg['min_lr']+(story_cfg['lr']-story_cfg['min_lr'])*.5*(1+math.cos(math.pi*progress))
        warmup=min(1.,(story_step+1)/story_cfg['warmup_steps'])
        lr=5e-5+(scheduled-5e-5)*warmup
        for group in story_optimizer.param_groups:group['lr']=lr
        story_model.train();story_optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16):_,loss=story_model(x,y)
        if not torch.isfinite(loss):raise FloatingPointError('consolidation loss')
        amp_scaler.scale(loss).backward();amp_scaler.unscale_(story_optimizer)
        grad=torch.nn.utils.clip_grad_norm_(story_model.parameters(),1.)
        before=amp_scaler.get_scale();amp_scaler.step(story_optimizer);amp_scaler.update()
        if amp_scaler.get_scale()<before:
            consolidation_skips+=1
            if consolidation_skips>30:raise RuntimeError('too many AMP overflows')
            continue
        if not torch.isfinite(grad):raise FloatingPointError('successful gradient')
        story_step+=1;count=int((y!=-100).sum());story_tokens+=count
        running_loss+=float(loss.detach())*count;running_count+=count
        if story_step%500==0:
            print('CONSOLIDATION_TRAIN',story_step,story_tokens,running_loss/running_count,round(time.perf_counter()-story_began,1),flush=True)
            running_loss=0.;running_count=0
        if story_tokens>=next_snapshot:
            story_snapshot();next_snapshot+=50000000
            (STORY/'amp_state.json').write_text(json.dumps(dict(skipped_updates=consolidation_skips,scaler=amp_scaler.state_dict())))
        if story_tokens>=story_cfg['token_budget']:break
story_export_report()
(STORY/'inspection_bundle.json').write_text(json.dumps(dict(history=story_history,generations=story_generations,manifest=story_metadata),ensure_ascii=False))
print('CONSOLIDATION_COMPLETE',STORY,flush=True)
