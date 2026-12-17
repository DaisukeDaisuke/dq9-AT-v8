"""Two independent alert controls: correlations in native pixels, and one nuisance class in the frozen reference space."""
from rom_icon import icons
import cv2 as cv,numpy as np,json,time,sys
from pathlib import Path
from evaluate import read,unique,full,sample,match,truth,wire,summary
cv.setNumThreads(1)
def count(data):
    r=unique(full+sample);tp=fp=fn=0
    for w in r:
        g=[p for p in truth(w)if p[0]==3];p=[p for p in data[wire(w)]['pred']if p[0]==3]
        m=len(match(g,p,'typed_point'));tp+=m;fp+=len(p)-m;fn+=len(g)-m
    return dict(metal=[tp,fp,fn],center=summary(r,data,'typed_point'),iou=summary(r,data,'typed'))
def key(p):return [(c,b)for c,v,b in p]
def pixel():
    d=read('prefix10_footprint.json');templates,info=icons()
    changes={};out={};hits=[]
    for k,r in d.items():
        im=cv.imread('frames/'+k+'.png');matches=[]
        for name,(b,m)in templates.items():
            res=cv.matchTemplate(im,b,cv.TM_CCOEFF_NORMED,mask=m.astype('uint8'))
            for y,x in zip(*np.where(np.isfinite(res)&(res>=.8)&(res<=1.0001))):
                matches.append([float(res[y,x]),name,int(x),int(y)])
        matches.sort(reverse=True)
        if matches:hits.append([k,*matches[0]])
        pred=[]
        for p in r['pred']:
            l,u,rgt,bot=p[2];x,y=int((l+rgt)/2),int((u+bot)/2)
            if not any(0<=x-xx<24 and 0<=y-yy<24 and templates[name][1][y-yy,x-xx] for _,name,xx,yy in matches):pred.append(p)
        out[k]=dict(pred=pred)
        if key(pred)!=key(r['pred']):changes[k]=dict(before=r['pred'],after=pred,matches=matches[:4])
    Path('icon_pixel.json').write_text(json.dumps(out))
    stats=dict(files=info,hits=hits,changes=changes,base=count(d),alt=count(out))
    Path('icon_pixel_stats.json').write_text(json.dumps(stats,indent=1))
    print('pixel',len(hits),changes,stats['alt']['metal'],flush=True)
def vectors():
    from gallery10 import Tower,index,Coverage,predict,desc,torch
    with torch.inference_mode():
        t=Tower(10);ix=index(t);rule=Coverage();items,info=icons()
        # First two negative galleries in their published order. Placements are fixed, not drawn from a query image.
        empty=[k for k,v in read('ref.json').items()if not v]
        tensors=[]
        for n,bg in enumerate(empty[:2]):
            im=cv.imread('refs/'+bg+'.png');mask=np.zeros(im.shape[:2],np.bool_)
            for i,(b,m)in enumerate(items.values()):
                x=64+128*(i%2)+4*n-12;y=48+96*(i//2)+4*n-12
                im[y:y+24,x:x+24][m]=b[m]
                mask[y:y+24,x:x+24]=m
            active=mask.reshape(24,8,32,8).sum((1,3))>=20
            f=desc(t([im])[10][0].half().float())
            tensors.append(f[active])
        bank=torch.cat(tensors);print('nuisance',bank.shape,flush=True)
        audit=read('ten_audit.json')
        fp={r['key']:r for r in audit['extra']}
        base=read('prefix10_footprint.json');order=list(fp)+[r['key']for r in audit['targets']]+[k for k,q in base.items()if q['pred']]
        order=list(dict.fromkeys(order))
        # Also re-evaluate originally negative screens: suppressing bridging cells may reveal another component.
        order+=list(k for k in base if k not in order)
        changes={};out={};voters={};s=time.perf_counter()
        for i,k in enumerate(order):
            z=t([cv.imread('frames/'+k+'.png')])[10][0]
            pred,q=predict(ix,rule,z);assert key(pred)==key(base[k]['pred']),k
            icon=(desc(z.half().float())@bank.T).amax(-1).numpy()
            # A winning non-enemy reference takes its cell out of monster voting.
            wins=icon>q['s']
            if k in fp:
                rows=[]
                for cell in fp[k]['voters']:
                    x,y=(a//8 for a in cell['xy'])
                    rows.append(dict(xy=cell['xy'],sid=cell['sid'],monster=float(q['s'][y,x]),icon=float(icon[y,x]),removed=bool(wins[y,x])))
                voters[k]=rows
            q['m'][wins]=-1
            alt=rule.apply(q)[2];out[k]=dict(pred=alt)
            if key(alt)!=key(pred):changes[k]=dict(before=pred,after=alt)
            if i in (4,13)or i%25==0:
                print(i,k,'changed',len(changes),'seconds',round(time.perf_counter()-s,2),flush=True)
                Path('icon10_progress.json').write_text(json.dumps(dict(voters=voters,changes=changes),indent=1))
        Path('icon_vectors.json').write_text(json.dumps(out))
        stats=dict(files=info,n_vectors=len(bank),changes=changes,voters=voters,base=count(base),alt=count(out))
        Path('icon_vectors_stats.json').write_text(json.dumps(stats,indent=1))
        print('result',len(out),len(changes),stats['alt']['metal'],flush=True)
if __name__=='__main__':
    if '--vectors' in sys.argv:vectors()
    else:pixel()
