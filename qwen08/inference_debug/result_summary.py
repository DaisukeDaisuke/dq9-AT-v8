"""Assemble metrics from saved private numerical results; no model loading."""
import json,sys
from pathlib import Path
import re
import numpy as np
from scipy.optimize import linear_sum_assignment

def read(p,name):
    return json.loads((p/name).read_text())

def rows(p,name):
    return [json.loads(x)for x in (p/name).read_text().splitlines()if x.strip()]

def tup(x):
    return '／'.join(map(str,x))

def metric(doc,key,method,mode='typed'):
    z=doc['splits'][key][method]
    return tuple(tup(z[str(r)][mode])for r in (18,26))

def beforeafter(doc,key,name='with_qwen'):
    return tuple(tup(doc[name][str(r)][key])for r in (18,26))

def label_groups(p, split, name):
    d=read(p,name)
    eval_=[x for x in d if x['index'] in range(25,31)]
    negative=[x for x in d if x['index'] in (0,15,31)]
    return dict(pos=len(eval_),neg=len(negative),pos_position=np.sum([x['direct_position']for x in eval_],axis=0).tolist(),
                pos_typed=np.sum([x['typed']for x in eval_],axis=0).tolist(),
                neg_position=np.sum([x['direct_position']for x in negative],axis=0).tolist() if negative else None,
                neg_typed=np.sum([x['typed']for x in negative],axis=0).tolist() if negative else None)

def main(p):
    s=read(p,'selected-scored.json')
    a=read(p,'ablation-scored.json')
    f=read(p,'fusion-scored.json')
    best=s['order'][0]
    abl=a['order'][0]
    print('BEST',best,'ABL',abl,'DEV_RULE',s['dev'][best],a['dev'][abl])
    for split in ('real','fresh','events'):
        if split not in s['splits']:continue
        print('---',split)
        for k in (best,'4-angle+8-angle','8-angle','baseline','baseline_plus_qwen'):
            if k in s['splits'][split]:
                print(k,'typed',metric(s,split,k),'pos',metric(s,split,k,'position'))
        if split in a['splits']:
            for k in a['order']:
                print('ablation',k,'typed',metric(a,split,k),'pos',metric(a,split,k,'position'))
    print('CORROBORATION',f['development'],beforeafter(f,'typed'),beforeafter(f,'position'))
    print('FAR',label_groups(p,'events','rescue-official-full.json'))
    hybrid=read(p,'atlas-max-fixed.json')
    print('ATLAS_HYBRID candidates',len(hybrid['candidates']), 'adds',sum(x['approve']for x in hybrid['candidates']))
    for r in ('18','26'):
        print('ATLAS_HYBRID',r,hybrid['before'][r]['typed'],hybrid['after'][r]['typed'],hybrid['after'][r]['position'])
    if (p/'atlas-null-calibrated.json').exists():
        null=read(p,'atlas-null-calibrated.json')
        print('ATLAS_NULL_CALIBRATED',len(null['accepted']),[null['hybrid'][r]['typed']for r in ('18','26')])
    for record in rows(p,'atlas-full.jsonl'):
        print('ATLAS',record['split'],record['index'],record['time'],record['typed'],record['correct'])
    for k in ('official-direct.jsonl','official-far-extra.jsonl','intervention-private.jsonl'):
        for v in rows(p,k):
            print(k,v.get('key',v.get('sample')), v.get('gain'),v['valid'],v['ms'],v['pred'])
    l=read(p,'lang-trace-verified.json')
    for x in l:
        print('LANG',x['body_pixels'],x['scale'],x['manual_cos'],[(k,v['first'],v['final'])for k,v in x['language'].items()])

if __name__=='__main__':main(Path(sys.argv[1] if len(sys.argv)>1 else '.'))

