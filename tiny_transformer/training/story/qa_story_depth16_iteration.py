"""Language-only depth test after plateau in development coherence.
Preserve the 8-layer checkpoint, append eight identity-initialized blocks.
Same tokenizer and 300k documents. New capacity + additional training, not causal isolation.
"""
import types,gc
assert story_model.config.n_layer==8 and story_tokens>=200000000
old_depth_model=story_model
old_depth_dir=STORY
old_depth_tokens=story_tokens
torch.manual_seed(9250);torch.cuda.manual_seed_all(9250)
new_depth_config=copy.deepcopy(story_model.config);new_depth_config.n_layer=16
new_depth_model=GPT(new_depth_config).to(device)
missing,unexpected=new_depth_model.load_state_dict(story_model.state_dict(),strict=False)
assert not unexpected and all(any(f'blocks.{i}.' in k for i in range(8,16)) for k in missing)
with torch.no_grad():
    for b in new_depth_model.transformer.blocks[8:]:
        b.attn.c_proj.weight.zero_();b.mlp.c_proj.weight.zero_()
for b in new_depth_model.transformer.blocks:b.attn.forward=types.MethodType(sdpa_course_forward,b.attn)
old_depth_model.eval();new_depth_model.eval()
xx,yy=story_collate(story_dev[:8]);xx,yy=xx.to(device),yy.to(device)
with torch.no_grad():
    la,ea=old_depth_model(xx,yy);lb,eb=new_depth_model(xx,yy)
    torch.testing.assert_close(la,lb,rtol=1e-5,atol=1e-5)
    identity_error=float((la-lb).abs().max())
assert all(p.requires_grad for p in new_depth_model.parameters())
STORY=BASE/'tiny_qa_lora_runs'/(time.strftime('%Y%m%d_%H%M%S')+'_story_depth16')
STORY.mkdir(exist_ok=False)
shutil.copy2(BASE/'qa_story_depth16_iteration.py',STORY/'experiment.py')
for name in ['training_manifest.json','development_probes.json','sealed_audit_prompts.json','tokenizer.json','attention_speed_probe_v2.py']:
    shutil.copy2(old_depth_dir/name,STORY/name)
story_model=new_depth_model
story_cfg=dict(token_budget=240000000,batch_size=32,lr=2e-4,min_lr=4e-5,warmup_steps=300,
               seed=9250,parent=str(old_depth_dir),parent_stage_tokens=old_depth_tokens,
               parameters=story_model.num_parameters(),initializer='Append eight zero-output residual blocks',
               initial_logits_max_error=identity_error,no_lora=True,weight_decay=.01)
story_metadata=dict(config=story_cfg,model=asdict(story_model.config),sources=story_sources,revision=story_revision,
                    unique_training_documents=len(story_train),unique_training_target_tokens=story_unique_tokens,
                    limitations=['Adds depth, training and optimizer reset together; not a controlled causal ablation.',
                                 'Development-only; sealed audit not accessed. Short-story fluency is not QA competence.'])
(STORY/'manifest.json').write_text(json.dumps(story_metadata,indent=2))
story_optimizer=story_model.configure_optimizer(story_cfg['lr'],story_cfg['weight_decay'])
assert {id(p) for g in story_optimizer.param_groups for p in g['params']}=={id(p) for p in story_model.parameters()}
amp_scaler=torch.amp.GradScaler('cuda',init_scale=4096)
story_train_loader=DataLoader(story_train,batch_size=32,shuffle=True,num_workers=0,collate_fn=story_collate,
                             generator=torch.Generator().manual_seed(9251))
story_tokens=story_step=story_epoch=0;story_history=[];story_generations=[];story_began=time.perf_counter()
next_snapshot=60000000;running_loss=0.;running_count=0;depth_skips=0
print('DEPTH16_READY',json.dumps(story_cfg),flush=True)
story_snapshot()
while story_tokens<story_cfg['token_budget']:
    story_epoch+=1
    for x,y in story_train_loader:
        x,y=x.to(device),y.to(device)
        progress=min(1.,story_tokens/story_cfg['token_budget'])
        lr=story_cfg['min_lr']+(story_cfg['lr']-story_cfg['min_lr'])*.5*(1+math.cos(math.pi*progress))
        lr*=min(1.,(story_step+1)/story_cfg['warmup_steps'])
        for group in story_optimizer.param_groups:group['lr']=lr
        story_model.train();story_optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16):_,loss=story_model(x,y)
        if not torch.isfinite(loss):raise FloatingPointError('depth loss')
        amp_scaler.scale(loss).backward();amp_scaler.unscale_(story_optimizer)
        grad=torch.nn.utils.clip_grad_norm_(story_model.parameters(),1.)
        before=amp_scaler.get_scale();amp_scaler.step(story_optimizer);amp_scaler.update()
        if amp_scaler.get_scale()<before:
            depth_skips+=1
            if depth_skips>30:raise RuntimeError('too many AMP overflows')
            continue
        if not torch.isfinite(grad):raise FloatingPointError('successful gradient')
        story_step+=1;count=int((y!=-100).sum());story_tokens+=count
        running_loss+=float(loss.detach())*count;running_count+=count
        if story_step%1000==0:
            print('DEPTH_TRAIN',story_step,story_tokens,running_loss/running_count,round(time.perf_counter()-story_began,1),flush=True)
            running_loss=0.;running_count=0
        if story_tokens>=next_snapshot:
            story_snapshot();next_snapshot+=60000000
            (STORY/'amp_state.json').write_text(json.dumps(dict(skipped_updates=depth_skips,scaler=amp_scaler.state_dict())))
        if story_tokens>=story_cfg['token_budget']:break
story_export_report()
(STORY/'inspection_bundle.json').write_text(json.dumps(dict(history=story_history,generations=story_generations,manifest=story_metadata),ensure_ascii=False))
exec(compile((BASE/'qa_story_decoding_check.py').read_text(),'qa_story_decoding_check.py','exec'),globals())
for name in ['qa_story_decoding_check.py','qa_language_final_audit.py']:shutil.copy2(BASE/name,STORY/name)
export_zip=STORY.parent/(STORY.name+'_final.zip')
with zipfile.ZipFile(export_zip,'w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(STORY.iterdir()):
        if p.is_file() and (p.suffix!='.pt' or p.name==f'checkpoint_{story_tokens}.pt'):z.write(p,STORY.name+'/'+p.name)
print('DEPTH16_COMPLETE',STORY,json.dumps(story_history[-1]),str(export_zip),flush=True)
