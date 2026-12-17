"""Intervene on the nine >.5 BF16 incoming edges into channel 514 of block 10. Hidden ROM control only."""
from causal import *
def metric(x,m):
    a,b=raster(x,2)
    d=a-b
    s=d.square().sum(-1)
    top=s.argmax().item()
    on=torch.from_numpy(m).reshape(24,8,32,8).sum((1,3))>0
    return dict(peak=bool(on.flatten()[top]),ratio=float(s[on].sum()/s.sum()),
        ch514=float(d[:,:,514].square().sum()/s.sum()),peakxy=[top%32,top//32])
@torch.inference_mode()
def main():
    t=Tower(12);k=t.model.blocks[9].mlp.linear_fc2
    v=k.weight[514];ix=(v>.5).nonzero().flatten();sel=v[ix]
    wnorm=k.weight.norm(dim=1)
    meta=dict(j=ix.tolist(),weights=sel.tolist(),energy_share=float(sel.square().sum()/v.square().sum()),
        norm=float(wnorm[514]),rank=int((wnorm>wnorm[514]).sum())+1,median_norm=float(wnorm.median()))
    print(meta)
    rows=[]
    for name,frame,im,neg,m in pairs():
        rec={}
        def tap(_,a,y):
            rec['pre']=a[0];rec['fc2']=y
        def rest(_,a,kw,out):
            rec['kw']=kw
        g=k.register_forward_hook(tap)
        h=t.model.blocks[10].register_forward_hook(rest,with_kwargs=True)
        out=t([im,neg],taps=(9,10))
        g.remove();h.remove()
        x=rec['pre'];z=rec['fc2']
        sub=x[:,ix]@sel
        diff=lambda y:(y[:768]-y[768:])
        full=diff(z[:,514]);hot=diff(sub)
        unexplained=(full-hot).square().sum()/full.square().sum()
        check=(full-diff(x)@v).abs().max()
        base=packed(out[10]);cf=base.clone();cf[:,514]-=sub
        pro=dict(block9=metric(packed(out[9]),m),block10=metric(base,m),block10_cut=metric(cf,m),
                 block12=metric(packed(out[12]),m))
        for block in t.model.blocks[10:]:
            cf=block(cf,**rec['kw'])
        pro['block12_cut']=metric(cf,m)
        rec=dict(scene=name,frame=frame,pair_sha256=hashlib.sha256(im.tobytes()+neg.tobytes()).hexdigest(),max_abs_reconstruction=float(check),residual_energy_ratio=float(unexplained),stats=pro)
        rows.append(rec)
        print(name,frame,round(float(unexplained),6),*[int(w['peak'])for w in pro.values()])
    file=dict(definition='Subtract selected FC2 contributions at block10 output channel 514 for both images, all positions; then recompute 11-12. No fitting.',weight=meta,rows=rows)
    Path('trace514.json').write_text(json.dumps(file,indent=1))
    print('unique',len(set(x['pair_sha256']for x in rows)))
    for s in pro:
        print(s,sum(int(x['stats'][s]['peak']) for x in rows),float(np.median([x['stats'][s]['ratio']for x in rows])))
    print('balance residual',np.median([x['residual_energy_ratio']for x in rows]))
if __name__=='__main__':main()
