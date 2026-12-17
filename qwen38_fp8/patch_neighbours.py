"""Apply the locked model copy with an unchanged baseline on adjacent MKV fields.
No labels are read until after inference. The private annotations are only for the visible metal target."""
from patch_copy import *
from history import rows,load4
from hashlib import sha256
import collections,time
def score(records):
    from evaluate import match
    gt=get('patch_new_truth.json')
    scores=collections.defaultdict(lambda:np.zeros(3,dtype=int))
    for key,r in records.items():
        box=gt[r['id']]
        if box is None:continue
        g=[[3,box]]if box else []
        for name in ('base','copy'):
            p=[v for v in r[name]if v[0]==3]
            for mode in ('typed_point','typed'):
                h=len(match(g,p,mode))
                for group in ('all', 'vicinity' if r['near'] else 'others'):
                    scores[group+'_'+name+'_'+mode]+=[h,len(p)-h,len(g)-h]
    return {k:v.tolist()for k,v in scores.items()}
@torch.inference_mode()
def run():
    t0=time.monotonic()
    base=Confirm('vectors');copy1=CopyDetector(cached=True)
    print('ready',time.monotonic()-t0,flush=True)
    prior=get('patch_confirmed.json');old=get('gate10.json')['native_and_icon']['predictions']
    checkkeys=[recipe()['key']]+rows()[:5]
    for k in checkkeys:
        im=load4(k)[-2:]
        a=base.run(*im);b=copy1.run(*im)
        assert normalize(a)==normalize(old[k]['pred']),k
        assert normalize(b)==normalize(prior[k]['pred']),k
        print('control',k,normalize(a),normalize(b),flush=True)
    seen={sha256(cv.imread('frames/'+k+'.png').tobytes()).hexdigest()for k in prior}
    new=set();records={}
    for r in get('patch_new/schedule.json'):
        k=r['key'];id='%02d'%r['index']
        a,b=[cv.imread('patch_new/'+id+'_'+s+'.png')for s in ('old','now')]
        assert sha256(a.tobytes()+b.tobytes()).hexdigest()==r['hash']
        digest=sha256(b.tobytes()).hexdigest()
        record=dict(id=id,near=r['origin']==recipe()['key'],repeat_existing=digest in seen,repeat_new=digest in new,
                    base=base.run(a,b),copy=copy1.run(a,b))
        record['changed']=normalize(record['base'])!=normalize(record['copy'])
        records[k]=record
        new.add(digest)
        print(id,k,round(time.monotonic()-t0,2),normalize(record['base']),normalize(record['copy']),flush=True)
    result=dict(controls=len(checkkeys),novel_pixels=len(new-seen),changed=sum(q['changed']for q in records.values()),records=records,scores=score(records))
    Path('patch_neighbours.json').write_text(json.dumps(result,indent=1))
    print('finished',result['novel_pixels'],result['changed'],result['scores'])
if __name__=='__main__':run()
