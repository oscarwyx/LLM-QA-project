"""Fixed development-only decoding comparison; no training or audit-set access."""
@torch.inference_mode()
def language_generate(m,ids,temperature=.8,top_p=.9,budget=96,seed=9000):
    m.eval();x=torch.tensor([ids],device=device);result=[];token=None
    rng=torch.Generator(device=device).manual_seed(seed)
    for _ in range(min(budget,m.config.block_size-len(ids))):
        logits=m(x)[0][0,-1].float().clone()
        logits[PAD]=logits[BOS]=float('-inf')
        if temperature==0:token=int(logits.argmax())
        else:
            values,indices=logits.div(temperature).sort(descending=True)
            probs=values.softmax(-1);values[probs.cumsum(-1)-probs>top_p]=float('-inf')
            token=int(indices[torch.multinomial(values.softmax(-1),1,generator=rng)])
        if token==EOS:break
        result.append(token);x=torch.cat([x,x.new_tensor([[token]])],dim=1)
    return dict(output=tokenizer.decode(result),output_ids=result,stop='eos' if token==EOS else 'length_cap')

decoding_rows=[]
for temperature in [.55,.7]:
    for i,p in enumerate(story_probe[:24]):
        decoding_rows.append(dict(qid=p['qid'],kind=p['kind'],prompt=p['prompt'],temperature=temperature,
                                  top_p=.9,seed=9000+i,
                                  **language_generate(story_model,p['ids'],temperature,.9,96,9000+i)))
    print('DECODING_TEMPERATURE_COMPLETE',temperature,flush=True)
(STORY/'decoding_development.json').write_text(json.dumps(decoding_rows,ensure_ascii=False,indent=2))
print('DECODING_CHECK_COMPLETE',STORY,flush=True)
