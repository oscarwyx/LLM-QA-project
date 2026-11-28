"""Optional no-update equivalence/timing probe for PyTorch SDPA vs course attention."""
import types

def sdpa_course_forward(self,x):
    B,T,C=x.shape
    q=self.q_proj(x).view(B,T,self.n_head,self.head_dim).transpose(1,2)
    k=self.k_proj(x).view(B,T,self.n_head,self.head_dim).transpose(1,2)
    v=self.v_proj(x).view(B,T,self.n_head,self.head_dim).transpose(1,2)
    y=F.scaled_dot_product_attention(q,k,v,dropout_p=self.attn_dropout.p if self.training else 0.,is_causal=True)
    y=y.transpose(1,2).contiguous().view(B,T,C)
    return self.resid_dropout(self.c_proj(y))

fast_story_model=copy.deepcopy(story_model).to(device)
for block in fast_story_model.transformer.blocks:
    block.attn.forward=types.MethodType(sdpa_course_forward,block.attn)
x,y=story_collate(story_dev[:32]);x,y=x.to(device),y.to(device)
story_model.eval();fast_story_model.eval()
with torch.no_grad():
    original_logits,original_loss=story_model(x,y)
    fast_logits,fast_loss=fast_story_model(x,y)
    torch.testing.assert_close(original_logits,fast_logits,rtol=2e-5,atol=1e-4)
    torch.testing.assert_close(original_loss,fast_loss,rtol=1e-5,atol=1e-5)
    altered=x.clone();altered[:,80:]=torch.randint(4,story_model.config.vocab_size,altered[:,80:].shape,device=device)
    changed=fast_story_model(altered,all_logits=True)[0]
    torch.testing.assert_close(fast_logits[:,:80],changed[:,:80],rtol=2e-5,atol=1e-4)
probe_timing=[]
for name,m in [('course',story_model),('sdpa',fast_story_model)]:
    m.train()
    for _ in range(2):
        m.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16):loss=m(x,y)[1]
        loss.backward()
    torch.cuda.synchronize();began=time.perf_counter()
    for _ in range(8):
        m.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16):loss=m(x,y)[1]
        loss.backward()
    torch.cuda.synchronize()
    probe_timing.append(dict(implementation=name,seconds_per_forward_backward=(time.perf_counter()-began)/8))
    m.zero_grad(set_to_none=True);m.eval()
attention_probe=dict(max_logit_error=float((original_logits-fast_logits).abs().max()),
                     loss_error=float((original_loss-fast_loss).abs()),timings=probe_timing,
                     causal_prefix_invariant=True,no_optimizer_updates=True)
(STORY/'attention_speed_probe.json').write_text(json.dumps(attention_probe,indent=2))
print('ATTENTION_SPEED_PROBE',json.dumps(attention_probe),flush=True)
