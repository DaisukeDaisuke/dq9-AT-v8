"""Private post-event inspection: erase the winning reference body and score nearby frames independently.
Positive time offsets diagnose the event ONLY; they are not inputs to the causal/history comparison."""
from gallery10 import *
from evaluate import read
from history import rows,load4
@torch.inference_mode()
def run():
    fp=read('ten_audit.json')['extra']
    er=read('witness/erased.json')
    t=Tower(10);ix=index(t);rule=Coverage()
    def f(im):return t([im])[10][0].half().float()
    state={};details={}
    for k in sorted({z['pos'][0]for r in fp for z in r['voters']if z['sid']==3}):
        a=cv.imread('refs/'+k+'.png');b=cv.imread('witness/'+k+'-off.png')
        assert sha256(a.tobytes()+b.tobytes()).hexdigest()==er[k]['sha256']
        mask=np.any(a!=b,axis=-1)
        assert int(mask.sum())==er[k]['pixels']
        state[k]=desc(f(a)),desc(f(b)),mask
    for i,k in enumerate(rows()[:5],1):
        im=load4(k)[-1];query=desc(f(im))
        records=[]
        for z in next(r['voters']for r in fp if r['key']==k):
            if z['sid']!=3:continue
            name,u,v=z['pos'];x,y=z['xy'];a,b,m=state[name];vec=query[y//8,x//8]
            pos=float(a[v//8,u//8]@vec);neg=float(b[v//8,u//8]@vec)
            assert abs(pos-z['s'])<.00001
            records.append(dict(xy=[x,y],ref=z['pos'],changed=int(m[v-4:v+4,u-4:u+4].sum()),on=pos,off=neg,drop=pos-neg,other_negative=z['n']))
        context={}
        assert np.array_equal(im,cv.imread(f'context10/{i}_0.png'))
        for dt in (-6,-3,0,3,6,12,20):
            a=cv.imread(f'context10/{i}_{dt}.png')
            p,q=predict(ix,rule,f(a))
            context[dt]=p
        details[k]=dict(erasure=records,context=context)
        print(i,k,[round(r['drop'],4)for r in records],dict((dt,[(c,int((b[0]+b[2])/2),int((b[1]+b[3])/2))for c,v,b in p])for dt,p in context.items()),flush=True)
        Path('diagnose10.json').write_text(json.dumps(details,indent=1))
if __name__=='__main__':run()
