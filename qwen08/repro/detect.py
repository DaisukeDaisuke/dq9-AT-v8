"""MMproj-only detector; current full frame, no hints. Fits local coefficient file or tests an existing one."""
from head import *
from vit import Vis
import argparse
def build(cfg,layers,scale,t,offset):
    meta,_=get('dev')
    arrays=dict(layers=layers,scale=scale,threshold=t,offset=offset)
    for l in layers:
        model=fit(raw('dev',l,scale),meta,offset)
        for j,v in enumerate(model):arrays[f'{l}_{j}']=v
    np.savez(cfg,**arrays)
class Detector:
    def __init__(self,cfg):
        a=np.load(cfg,allow_pickle=False)
        self.layers=tuple(map(int,a['layers']))
        self.scale=int(a['scale']);self.t=float(a['threshold']);self.offset=float(a['offset'])
        self.weights=[[a[f'{l}_{j}']for j in range(4)]for l in self.layers]
        self.vis=Vis(layers=self.layers,scale=self.scale)
    def predict(self,bgr):
        if bgr.shape!=(192,256,3) or bgr.dtype!=np.uint8:raise ValueError('need the 256x192 BGR uint8 field screen')
        y=self.vis(bgr[None])
        v=[score(q.half().float().numpy()[0],m)for q,m in zip(y,self.weights)]
        return [{'xy':pt,'score':round(s,6)}for s,pt in peaks(np.mean(v,0),self.offset)if s>=self.t]
def bench(det,k,n):
    meta,imgs=get(k)
    n=min(n or len(imgs),len(imgs))
    for i in range(3):det.predict(imgs[i])
    times=[];rows=[]
    for pix in imgs[:n]:
        t=time.perf_counter();p=det.predict(pix)
        times.append((time.perf_counter()-t)*1000)
        rows.append(p)
    d=dict(n=n,scale=det.scale,layers=det.layers,threshold=det.t,ms=stats(times),over100=sum(t>=100 for t in times),over67=sum(t>1000/15 for t in times),ms_all=times,predictions=rows)
    if n==len(imgs):d['grade']=report(k,[[x['xy']for x in row]for row in rows])
    prefix='bench_int8' if os.environ.get('VIT_INT8')=='1' else 'bench'
    if os.environ.get('VIT_BF16')=='1':prefix='bench_bf16'
    fo=out/((prefix+'_%s_%d_%s.json')%(k,det.scale,'-'.join(map(str,det.layers))))
    fo.write_text(json.dumps(d,indent=1))
    print(fo,d['ms'],d['over100'],d['over67'],d.get('grade'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--head',type=Path,required=True)
    p.add_argument('--fit',type=Path,help='out/head_SCALE_11.json, calibration results from head.py')
    p.add_argument('--layers',help='optional comma-separated subset from the development comparison')
    p.add_argument('--bench',choices=['real','events','fresh'])
    p.add_argument('--n',default=0,type=int)
    p.add_argument('--image',type=Path)
    a=p.parse_args()
    if a.fit:
        z=json.loads(a.fit.read_text())
        ls=tuple(map(int,a.layers.split(',')))if a.layers else tuple(z['primary'])
        scale,offset=map(int,a.fit.stem.split('_')[1:])
        threshold=next(r[4]for r in z['dev_cv']if tuple(r[3])==ls)
        build(a.head,ls,scale,threshold,offset)
    if a.image or a.bench:
        d=Detector(a.head)
        if a.bench:bench(d,a.bench,a.n)
        if a.image:print(json.dumps(d.predict(cv2.imread(str(a.image)))))

