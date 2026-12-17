"""Measure residual after block-10 attention, before norm2, vs a physically truncated model.
Report a repeat invocation with unchanged weights as a CPU numerical control; no demand for bit invariance across kernels."""
from trace514 import *
def compare(x,y):
    return dict(max_abs=float((x-y).abs().max()),relative_l2=float((x-y).norm()/x.norm()),
       min_cos=float(torch.nn.functional.cosine_similarity(x,y,dim=-1).amin()))
@torch.inference_mode()
def run():
    full=Tower(10);short=Tower(10,attention_only=True)
    assert short.nparams*2==293791392 and full.nparams*2==313639744
    assert all(torch.equal(v,full.model.state_dict()[k])for k,v in short.model.state_dict().items())
    memo={};rows=[];seen={}
    def take(_,args):memo['a']=args[0]
    def capture(_,args,kw):memo['args']=args;memo['kw']=kw
    hook=full.model.blocks[9].norm2.register_forward_pre_hook(take)
    h=full.model.blocks[9].register_forward_pre_hook(capture,with_kwargs=True)
    def check(images):
        view=memo['a']
        out=short.model.blocks[9](*memo['args'],**memo['kw'])
        check=compare(view,out)
        trimmed=packed(short(images)[10])
        full(images)
        return dict(last_block_same_input=check,trimmed_vs_full=compare(view,trimmed),
          full_repeat=compare(view,memo['a']),trimmed_vs_repeat=compare(memo['a'],trimmed))
    for n,k,im,neg,m in pairs():
        sha=hashlib.sha256(im.tobytes()+neg.tobytes()).hexdigest()
        if sha in seen:continue
        v=full([im,neg],taps=(9,))
        r=dict(scene=n,frame=k,pair_sha256=sha,b9=metric(packed(v[9]),m),a10=metric(memo['a'],m),b10=metric(packed(v[10]),m))
        if not seen:r['trim_check']=check([im,neg])
        seen[sha]=1;rows.append(r)
        print(n,k,r['b9']['peak'],r['a10']['peak'],r['b10']['peak'],r.get('trim_check',''),flush=True)
    test=cv.imread('frames/4697_4910_1043.png')
    full([test])
    err=check([test])
    hook.remove();h.remove()
    total={s:dict(peak=sum(r[s]['peak']for r in rows),share=float(np.median([r[s]['ratio']for r in rows])))for s in ('b9','a10','b10')}
    result=dict(total=total,rows=rows,trimmed_mkv=err,weights_bf16_bytes=short.nparams*2,full10_bf16_bytes=full.nparams*2)
    Path('ten_trace.json').write_text(json.dumps(result,indent=1))
    print('trim delta',err,total)
if __name__=='__main__':run()
