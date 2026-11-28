"""Continue the same story model and AdamW state; no QA/LoRA.
Invoked only if development generations are still insufficient at 20M tokens.
"""
assert 20000000<=story_tokens<21000000
stage_begin_tokens=story_tokens
stage_budget=40000000
stage_end_tokens=stage_begin_tokens+stage_budget
stage_cfg=dict(start_target_tokens=stage_begin_tokens,additional_target_tokens=stage_budget,
                peak_lr=3e-4,min_lr=1e-4,warmup_steps=100,same_optimizer=True,
                same_corpus=True,reason='Development samples still contain substantial semantic errors at 20M.')
story_metadata['continuation_stage']=stage_cfg
(STORY/'manifest.json').write_text(json.dumps(story_metadata,indent=2))
stage_script=BASE/'qa_story_continue.py'
if stage_script.exists():shutil.copy2(stage_script,STORY/'continue_experiment.py')
stage_steps=0;stage_next=stage_begin_tokens+10000000
stage_loss=0.;stage_count=0
while story_tokens<stage_end_tokens:
    story_epoch+=1
    for x,y in story_train_loader:
        stage_steps+=1;story_step+=1;x,y=x.to(device),y.to(device)
        progress=min(1.,(story_tokens-stage_begin_tokens)/stage_budget)
        lr=1e-4+(3e-4-1e-4)*.5*(1+math.cos(math.pi*progress))
        lr*=min(1.,stage_steps/100)
        for group in story_optimizer.param_groups:group['lr']=lr
        story_model.train();story_optimizer.zero_grad(set_to_none=True)
        _,loss=story_model(x,y)
        if not torch.isfinite(loss):raise FloatingPointError('story continuation loss')
        loss.backward();grad=torch.nn.utils.clip_grad_norm_(story_model.parameters(),1.)
        if not torch.isfinite(grad):raise FloatingPointError('story continuation gradient')
        story_optimizer.step();count=int((y!=-100).sum());story_tokens+=count
        stage_loss+=float(loss.detach())*count;stage_count+=count
        if stage_steps%500==0:
            print('STORY_CONTINUE',stage_steps,story_tokens,stage_loss/stage_count,flush=True)
            stage_loss=0.;stage_count=0
        if story_tokens>=stage_next or story_tokens>=stage_end_tokens:
            story_snapshot();stage_next+=10000000
        if story_tokens>=stage_end_tokens:break
story_export_report()
(STORY/'inspection_bundle_60m.json').write_text(json.dumps(dict(history=story_history,generations=story_generations,manifest=story_metadata),ensure_ascii=False))
print('STORY_CONTINUATION_COMPLETE',STORY,story_tokens,flush=True)
files.download(str(STORY/'inspection_bundle_60m.json'))
