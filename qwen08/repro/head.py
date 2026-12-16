"""Fit one spatial detector to development samples. No map, names, IDs or previous frames.
Calibration: out-of-clip predictions for the two development clips, not the 93 test frames.
"""
from common import *
import sys
def raw(k,layer,scale):
    if layer==0:
        _,imgs=get(k)
        x=imgs.reshape(-1,12,16,16,16,3).transpose(0,1,3,2,4,5)
        return x.reshape(len(x),12,16,768).astype('f')
    return np.load(f'vit{scale}_{k}_{layer}.npy',mmap_mode='r').astype('f')
def norm(x):
    x=x/(np.linalg.norm(x,axis=-1,keepdims=True)+1.e-7)
    return x
def labels(meta,h,w,offset=11):
    cells=np.stack(np.meshgrid(np.arange(w),np.arange(h)),axis=-1)
    pt=(cells+.5)*np.array([256/w,192/h])+np.array([0.,offset])
    delta=np.full((len(meta),h,w),1.e6,dtype='f')
    for i,r in enumerate(meta):
        for _,x,y in r['targets']:
            delta[i]=np.minimum(delta[i],np.linalg.norm(pt-[x,y],axis=-1))
    target=np.exp(-.5*(delta/9.)**2)
    weight=1+target*11
    return target.ravel(),weight.ravel()
def fit(raw,meta,offset):
    n,h,w,c=raw.shape
    a=norm(raw.reshape(-1,c))
    mu=a.mean(0)
    scale=np.maximum(a.std(0),1e-5)
    a=norm((a-mu)/scale)
    b,wt=labels(meta,h,w,offset)
    avg=np.average(b,weights=wt)
    gram=a.T@(a*wt[:,None])
    rhs=a.T@((b-avg)*wt)
    bias=avg
    gram.flat[::c+1]+=np.float32(2.5)
    coef=np.linalg.solve(gram,rhs)
    return (mu,scale,coef,bias)
def score(raw,model):
    mu,scale,coef,bias=model
    return norm((norm(raw)-mu)/scale)@coef+bias
def peaks(s,offset=11):
    h,w=s.shape;step=256/w
    keep=np.argwhere((cv2.dilate(s,np.ones((3,3),'uint8'))==s)&(s>.04))
    keep=sorted(keep,key=lambda pair:-s[tuple(pair)])[:14]
    res=[]
    for y,x in keep:
        u=max(0,x-1);v=max(0,y-1)
        sub=s[v:y+2,u:x+2]
        wt=np.maximum(sub,0.)**2
        iy,ix=np.indices(wt.shape)
        x1=step*(u+.5+(wt*ix).sum()/wt.sum())
        y1=step*(v+.5+(wt*iy).sum()/wt.sum())+offset
        xy=[round(float(x1),3),round(min(191.,float(y1)),3)]
        if not any(math.dist(p,xy)<23 for q,p in res):
            res.append((float(s[y,x]),xy))
    return res
def cv(dev,x,offset):
    out=np.zeros(x.shape[:-1],dtype='f')
    for clip in sorted(set(r['clip']for r in dev)):
        ii=np.array([r['clip']==clip for r in dev])
        model=fit(x[~ii],[r for r in dev if r['clip']!=clip],offset)
        out[ii]=score(x[ii],model)
    return out
def pred(pp,th):return [[xy for sc,xy in p if sc>=th]for p in pp]
def develop(by,offset):
    p=[peaks(s,offset)for s in by]
    rows=[]
    for t in np.arange(.05,.75,.01):
        tp,fp,fn=report('dev',pred(p,t))['tpfpfn']
        rows.append((tp-1.5*fp,tp,-fp,round(float(t),3),[tp,fp,fn]))
    return max(rows)
def evaluate(layers,scale,offset,keys):
    dev,_=get('dev')
    models={}
    cvd={}
    for l in layers:
        x=raw('dev',l,scale)
        cvd[l]=cv(dev,x,offset)
        models[l]=fit(x,dev,offset)
        print('Fitted',l,flush=True)
    groups=[(l,)for l in layers]
    if 4 in layers and 8 in layers:groups+=[(4,8)]
    if 12 in layers and 8 in layers:groups+=[(8,12),(4,8,12)]
    ranked=[]
    for g in groups:
        criterion=develop(np.mean([cvd[l]for l in g],0),offset)
        print('cv',g,criterion,flush=True)
        ranked.append((criterion[0],-max(g),-len(g),g,criterion[3],criterion[4]))
    ranked.sort(reverse=True)
    primary=ranked[0][3]
    print('Selected',primary,flush=True)
    result={'primary':primary,'dev_cv':ranked,'results':{}}
    for k in keys:
        forms={}
        for l in layers:forms[l]=score(raw(k,l,scale),models[l])
        for _,_,_,g,t,c in ranked:
            ss=np.mean([forms[l]for l in g],0)
            p=[peaks(s,offset)for s in ss]
            q=pred(p,t)
            r=report(k,q)
            print(k,g,t,r,flush=True)
            r.update(peaks=p,threshold=t,detail=report(k,q,details=True)['details'])
            result['results'].setdefault(k,{})[str(g)]=r
    (out/f'head_{scale}_{offset}.json').write_text(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':evaluate(tuple(map(int,sys.argv[2].split(','))),int(sys.argv[1]),int(sys.argv[3]),sys.argv[4:])

