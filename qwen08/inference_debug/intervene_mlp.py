"""Scale only the late MLP outlier channels in a live official forward pass.
The on-disk checkpoint is never changed and no training takes place.
"""
from pathlib import Path
import argparse,json
from official_direct import Official,frames,match

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path)
    p.add_argument('cache',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('samples',nargs='+',help='split:index; tests use 2x full view')
    a=p.parse_args()
    o=Official(a.model)
    # Compare untouched and two relative interventions, same prompts/pixels.
    f=o.model.model.visual.blocks[11].mlp.linear_fc2
    with a.out.open('w')as w:
        for key in a.samples:
            split,j=key.split(':')
            meta,im=frames(a.cache,split);j=int(j)
            for gain in (1.,.125,0.):
                def damp(_, _args, y):
                    y=y.clone()
                    y[..., [145,301]]*=gain
                    return y
                hook=f.register_forward_hook(damp) if gain<1 else None
                try:
                    ans=o.query(im[j],2,True)
                finally:
                    if hook is not None:hook.remove()
                row=meta[j]
                c,_=match(row['targets'],ans['pred'] if ans['valid'] else [],True)
                u,_=match(row['targets'],ans['pred'] if ans['valid'] else [],False)
                d=dict(sample=key,t=row['source_pts'],gain=gain,c=c.tolist(),place=u.tolist(),**ans)
                print(d,flush=True)
                w.write(json.dumps(d)+'\n');w.flush()

