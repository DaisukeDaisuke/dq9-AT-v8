"""Paired point-in-box comparison on equal PTS. No use of old max in Qwen inference. No re-fitting."""
from evaluate import *
import hashlib,zipfile
def rebuild(previous,rescore):
    sha=lambda x:hashlib.sha256(Path(x).read_bytes()).hexdigest()
    assert sha(previous)=='3d106a17e9d95fe16955f944ef39b891da329433fa9df51b43ae85b2e018bbf7'
    assert sha(rescore)=='bb179d3a9415e5244b460740ae59e1414ec8fda91b422f7a33da3eff3a9140ce'
    a=zipfile.ZipFile(previous);b=zipfile.ZipFile(rescore)
    rec=json.loads(b.read('recovered.json'))
    assert json.loads(b.read('visual_db.json'))=={k:v for k,v in gt.items()if k!='multi'}
    out={}
    for name in ('real','fresh','extra'):
        rows=json.loads(a.read('evidence/'+name+'.json'))['rows']['three_way']
        for r in rows:
            k=wire(r)
            hits=r['output']+rec.get(name,{}).get('three_way',{}).get(str(r['index']),[])
            assert any(w['split']==name and w['index']==r['index']and wire(w)==k for w in full)
            assert k not in out
            out[k]=dict(pred=[[h['species'],h['score'],h['foot']*2]for h in hits])
    assert set(out)=={wire(w)for w in full}and len(out)==209
    Path('max209.json').write_text(json.dumps(out));a.close();b.close()
def compare(rows,d,metal=False,location=False):
    q=collections.Counter()
    for w in rows:
        k=wire(w)
        p=[a for a in d[k]['pred']if (not metal or a[0]==3)and(location or a[0]is not None)]
        g=[a for a in truth(w)if not metal or a[0]==3]
        tp=len(match(g,p,'loc_point'if location else 'typed_point'))
        q.update(dict(tp=tp,fp=len(p)-tp,fn=len(g)-tp,empty_alarmed=int(not truth(w)and bool(p)),
            screens_with_every_target_and_no_extra=int(tp==len(p)==len(g)and len(g)>0)))
    return dict(q)
def main():
    if len(sys.argv)==3:rebuild(sys.argv[1],sys.argv[2])
    allres={}
    for tag in ('max209','prefix10_footprint','prefix12_footprint','metal_transfer10'):
        if not Path(tag+'.json').exists():continue
        d=read(tag+'.json')
        assert all(wire(w)in d for w in full)
        out={}
        for name in ('real','fresh','extra','all'):
            rows=[w for w in full if name=='all'or w['split']==name]
            out[name]=dict(ticks=len(rows),targets=sum(len(truth(w))for w in rows),
               typed=compare(rows,d),metal=compare(rows,d,metal=True),location=compare(rows,d,location=True),
               untyped=sum(c is None for w in rows for c,*_ in d[wire(w)]['pred']))
        print(tag,out['all']);allres[tag]=out
    Path('paired_scores.json').write_text(json.dumps(allres,indent=1))
if __name__=='__main__':main()
