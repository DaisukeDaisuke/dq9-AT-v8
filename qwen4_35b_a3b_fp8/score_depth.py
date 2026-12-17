"""Score frozen candidate layers on exactly the prior 220 fields.
Layer-selection regions and comparison-only clips are kept distinct. The existing
visual annotations are provisional. This script does not import the network.
"""
import argparse,hashlib,json,math
from pathlib import Path
from score4 import unique,full,sample,truth,wire,match,group,triple

SPLIT=set(('4697_4910','7121_7419'))
BASE={'4':'q4_fields.json','38':'q38_fields.json'}
def read(p):return json.loads(Path(p).read_bytes())
def label(model,j):
    pre='4'if model=='4'else '3.8'
    return pre+'/'+str(j-100)+'A' if j>100 else pre+'/'+str(j)
def near(b,pp):
    x,y=[(b[z]+b[z+2])/2 for z in range(2)]
    weights=[(math.hypot((bb[0]+bb[2])/2-x,(bb[1]+bb[3])/2-y),i)for i,(_,_,bb)in enumerate(pp)]
    if not weights:return None
    d,i=min(weights)
    return dict(distance=round(d,3),sid=pp[i][0],box=pp[i][2])
def output(d,p):
    Path(p).write_text(json.dumps(d,separators=(',',':'),allow_nan=False)+'\n')
def rects(c):
    return sorted((s,tuple(b))for s,v,b in c)
def all_records(args):
    lock=read(args.choice)
    for tag,file in (('4',args.trace4),('38',args.trace38)):
        assert hashlib.sha256(Path(file).read_bytes()).hexdigest()==lock['fingerprints'][tag]
    out={}
    for tag,f in (('4',args.infer4),('38',args.infer38)):
        d=read(f);base=read(BASE[tag])
        assert len(d)==len(base)==226 and set(d)==set(base)
        present=set(next(iter(d.values())))
        wanted={str(j)for j in lock['aligned']}
        assert present<=wanted and wanted-present<={'10','20'}
        assert all(set(v)==present for v in d.values())
        for k,v in d.items():
            for j in wanted-present:v[j]=base[k][j]
        out[tag]=d
        lock.setdefault('frozen_baselines_reused',{})[tag]=sorted(int(j)for j in wanted-present)
    return lock,out
def score(lock,records):
    rr=unique(full+sample)
    assert len(rr)==220 and sum(len(truth(w))for w in rr)==130
    sp={'all220':rr,'discovery120':[w for w in rr if w['clip'] in SPLIT],
                    'comparison100':[w for w in rr if w['clip'] not in SPLIT]}
    assert len(sp['discovery120'])==120 and len(sp['comparison100'])==100
    variants={};sanity={}
    for tag,d in records.items():
        base=read(BASE[tag])
        for j in lock['aligned']:
            name=label(tag,j)
            variants[name]={}
            for mode in ('raw','icon','confirmed'):
                v={k:dict(pred=x[str(j)][mode])for k,x in d.items()}
                variants[name][mode]={k:group(ww,v)for k,ww in sp.items()}
                if j in (10,20):
                    bad=[k for k,x in v.items()if rects(x['pred'])!=rects(base[k][str(j)][mode])]
                    sanity[name+' '+mode]=len(bad)
                    if bad:print('previous prediction/geometry differences',name,mode,bad,flush=True)
            print(name,*[(tag0,triple(g0['center']),g0['metal'])for tag0,g0 in variants[name]['confirmed'].items()],flush=True)
    return dict(aligned=lock['aligned'],candidates=lock['by_model'],discovery_region_counts=lock['discovery_counts'],scores=variants,
                geometry_differences_from_frozen_baseline=sanity,frozen_baselines_reused=lock['frozen_baselines_reused'],manual_review_pending=True)
def misses(lock,records):
    ans=[]
    for w in unique(full+sample):
        k=wire(w);g=truth(w)
        total=[dict(key=k,clip=w['clip'],tick=w['tick'],sid=s,box=b,gidx=i,split=w['split'],window=int(w['clip'] in SPLIT),runs={})
               for i,(s,b)in enumerate(g)]
        for tag,d in records.items():
            for j in lock['aligned']:
                a=d[k][str(j)]
                modes={k:{i:p for i,p in match(g,a[k],'typed_point')}for k in ('raw','icon','confirmed')}
                for i,v in enumerate(total):
                    q=dict(raw=i in modes['raw'],icon=i in modes['icon'],confirmed=i in modes['confirmed'])
                    q['nearest']=near(v['box'],a['confirmed'])
                    q['raw_nearest']=near(v['box'],a['raw'])
                    q['match_box']=a['confirmed'][modes['confirmed'][i]][2]if q['confirmed']else None
                    v['runs'][label(tag,j)]=q
        ans+= [v for v in total if any(not q['confirmed'] for q in v['runs'].values())]
    ans.sort(key=lambda c:(c['sid']!=3,c['key']!='4697_4910_1165',c['clip'],c['tick'],c['gidx']))
    for i,c in enumerate(ans,1):c['case']=i
    return ans
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('choice','trace4','trace38','infer4','infer38','scores','misses'):
        default={'choice':'depth_choice','trace4':'depth4_trace','trace38':'depth38_trace','infer4':'depth4_fields',
             'infer38':'depth38_fields','scores':'depth_scores','misses':'depth_miss_review'}[k]+'.json'
        p.add_argument('--'+k,default=default)
    a=p.parse_args()
    lock,d=all_records(a)
    output(score(lock,d),a.scores)
    m=misses(lock,d)
    output(m,a.misses)
    print('manual-review candidates',len(m),'metal',sum(c['sid']==3 for c in m))
if __name__=='__main__':main()

