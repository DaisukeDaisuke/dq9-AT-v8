"""Re-score saved model replies and detector outputs with the fixed radius."""
import re,sys
from common import *
from chat import decode
def readout(d):
    for key,g in d['results'].items():
        r=g[str(tuple(d['primary']))]
        ans=[w['pred']for w in r['detail']]
        rep=report(key,ans)
        assert rep['tpfpfn']==r['tpfpfn']
        print('primary',d['primary'],key,rep)
        if key=='events':
            print('far',[(w['source_pts'],w['targets'],w['pred'],w['pair'])for w in r['detail'][25:31]])
            continue
        prior=json.load(open(recipe/f'prior_{key}.json'))
        both=[[p for p in a if any(math.dist(p,q)<=18 for q in b)]for a,b in zip(prior,ans)]
        union=[a+[q for q in b if not any(math.dist(p,q)<=18 for p in a)]for a,b in zip(prior,ans)]
        prior_s=report(key,prior,details=True)
        counts=Counter()
        for old,new in zip(prior_s['details'],r['detail']):
            for i in range(len(old['targets'])):
                o=any(q[0]==i for q in old['pair'])
                n=any(q[0]==i for q in new['pair'])
                counts[o,n]+=1
        print('prior',prior_s['tpfpfn'],'both',report(key,both)['tpfpfn'],'union',report(key,union)['tpfpfn'],'overlap',counts)
def text_scores(f):
    rows=[json.loads(s)for s in f.read_text().splitlines()if s.strip()]
    if not rows:return
    k='real' if 'real' in f.name else ('events' if 'events'in f.name else 'dev')
    meta=annotations(k)
    s=[];relaxed=[]
    for row in rows:
        gt=meta[row['index']]['targets']
        p,v=decode(row['text'],'point')
        assert (p,v)==(row['pred'],row['valid'])
        s.append(grade(p,gt)[0])
        if not v:
            p=[]
            for item in re.findall(r'\[\s*\d+(?:\.\d+)?\s*(?:,\s*\d+(?:\.\d+)?\s*){3}\]',row['text']):
                p+=decode('['+item+']','box')[0]
        relaxed.append(grade(p,gt)[0])
    print(f.name,'N',len(rows),'valid',sum(r['valid']for r in rows),'strict',np.sum(s,0),'recover complete',np.sum(relaxed,0),'wall ms',stats([x['ms']for x in rows]))
if __name__=='__main__':
    path=Path(sys.argv[1]) if len(sys.argv)>1 else out
    for f in sorted(path.glob('*.jsonl')):text_scores(f)
    for f in sorted(path.glob('head_*.json')):readout(json.loads(f.read_text()))

