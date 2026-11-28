"""Full-parameter language-only continuation with identity-initialized depth growth.
8 layers, same width/tokenizer/context. No external pretrained weights or LoRA.
Mixed precision validated separately; all recorded validation/generation uses FP32.
"""
small_story_model=story_model
capacity_parent_dir=STORY
capacity_parent_tokens=story_tokens
STORY=BASE/'tiny_qa_lora_runs'/(time.strftime('%Y%m%d_%H%M%S')+'_story_capacity8')
STORY.mkdir(exist_ok=False)
capacity_script=BASE/'qa_story_capacity_iteration.py'
if capacity_script.exists():shutil.copy2(capacity_script,STORY/'experiment.py')
story_model=capacity_model
story_model.zero_grad(set_to_none=True)
capacity_cfg=dict(additional_target_tokens=80000000,batch_size=32,lr=3e-4,min_lr=1e-4,
                   warmup_steps=200,weight_decay=.01,mixed_precision='float16',seed=6221,
                   original_parameters=small_story_model.num_parameters(),parameters=story_model.num_parameters(),
                   source_parent=str(capacity_parent_dir),source_parent_story_tokens=capacity_parent_tokens,
                   initializer='Copy old four layers; append four blocks with zero attention/MLP output projections.',
                   reset_optimizer=True)
story_cfg=capacity_cfg.copy()
story_metadata=dict(config=capacity_cfg,model=asdict(story_model.config),sources=story_sources,
                    revision=story_revision,unique_training_documents=len(story_train),
                    unique_training_target_tokens=story_unique_tokens,
                    tokenizer_sha256=hashlib.sha256((START/'tokenizer.json').read_bytes()).hexdigest(),
                    capacity_probe=capacity_probe,
                    limitations=['Adds capacity, compute, new optimizer schedule and mixed precision together; not an isolated size ablation.',
                                 'Same training stories; short-story fluency is not QA competence.',
                                 'All final validation and generation use float32; manual coherence review required.'])
(STORY/'manifest.json').write_text(json.dumps(story_metadata,indent=2))
(STORY/'development_probes.json').write_text(json.dumps(story_probe,ensure_ascii=False,indent=2))
(STORY/'sealed_audit_prompts.json').write_text(json.dumps(story_audit,ensure_ascii=False,indent=2))
tokenizer.save(str(STORY/'tokenizer.json'))
story_train_loader=DataLoader(story_train,batch_size=capacity_cfg['batch_size'],shuffle=True,num_workers=0,
                              collate_fn=story_collate,generator=torch.Generator().manual_seed(6221))
story_optimizer=story_model.configure_optimizer(capacity_cfg['lr'],capacity_cfg['weight_decay'])
amp_scaler=torch.amp.GradScaler('cuda',init_scale=4096)
story_history=[];story_generations=[];story_tokens=0;story_step=0;story_epoch=0
story_began=time.perf_counter();capacity_skips=0;capacity_attempts=0
capacity_loss=0.;capacity_count=0;next_snapshot=20000000
story_snapshot()
while story_tokens<capacity_cfg['additional_target_tokens']:
    story_epoch+=1
    for x,y in story_train_loader:
        capacity_attempts+=1;x,y=x.to(device),y.to(device)
        progress=min(1.,story_tokens/capacity_cfg['additional_target_tokens'])
        lr=capacity_cfg['min_lr']+(capacity_cfg['lr']-capacity_cfg['min_lr'])*.5*(1+math.cos(math.pi*progress))
        lr*=min(1.,(story_step+1)/capacity_cfg['warmup_steps'])
        for group in story_optimizer.param_groups:group['lr']=lr
        story_model.train();story_optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type='cuda',dtype=torch.float16):
            _,loss=story_model(x,y)
        if not torch.isfinite(loss):raise FloatingPointError('capacity loss')
        amp_scaler.scale(loss).backward();amp_scaler.unscale_(story_optimizer)
        grad=torch.nn.utils.clip_grad_norm_(story_model.parameters(),1.)
        before=amp_scaler.get_scale();amp_scaler.step(story_optimizer);amp_scaler.update()
        if amp_scaler.get_scale()<before:
            capacity_skips+=1
            print('AMP_OVERFLOW_SKIPPED',capacity_skips,'scale',amp_scaler.get_scale(),flush=True)
            if capacity_skips>30:raise RuntimeError('Excessive AMP overflows')
            continue
        if not torch.isfinite(grad):raise FloatingPointError('nonfinite successful gradient')
        story_step+=1;count=int((y!=-100).sum());story_tokens+=count
        capacity_loss+=float(loss.detach())*count;capacity_count+=count
        if story_step%500==0:
            print('CAPACITY_TRAIN',story_step,story_tokens,capacity_loss/capacity_count,
                  'seconds',round(time.perf_counter()-story_began,1),flush=True)
            capacity_loss=0.;capacity_count=0
        if story_tokens>=next_snapshot:
            story_snapshot()
            (STORY/'amp_state.json').write_text(json.dumps(dict(skipped_updates=capacity_skips,attempts=capacity_attempts,
                                                               scaler=amp_scaler.state_dict())))
            next_snapshot+=20000000
        if story_tokens>=capacity_cfg['additional_target_tokens']:break
story_export_report()
(STORY/'inspection_bundle.json').write_text(json.dumps(dict(history=story_history,generations=story_generations,manifest=story_metadata),ensure_ascii=False))
print('CAPACITY_ITERATION_COMPLETE',STORY,flush=True)
# Download manually from Files panel; browser blocks automatic multiple downloads.
