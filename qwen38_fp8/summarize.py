"""Frozen readout comparison. No dependencies on images/weights. Writes a compact CSV and paired comparisons."""
import csv
from position import *
from itertools import combinations
def per_target(rows,d,mode='typed',th=.3,sid=None):
    g=set();q=set();n=0
    for w in rows:
        k=wire(w);t=truth(w);p=d[k]['pred']
        n+=sum(sid is None or c==sid for c,*_ in p)
        g.update((k,j,c) for j,(c,b) in enumerate(t) if sid is None or c==sid)
        q.update((k,j,t[j][0]) for j,_ in match(t,p,mode,th) if sid is None or t[j][0]==sid)
    return q,n-len(q),len(g-q)
def bboxes(d):
    return {k:[(c,b) for c,v,b in r['pred']] for k,r in d.items()}
def run():
    r=unique(full+sample)
    assert len(r)==220 and len(unique(sample))==46
    rows={'dev17':sample[:17],'dev29':sample[:29],'dev47rows':sample,'dev46':unique(sample),
        'all209':full,'original93':[w for w in full if w['split']=='real'],'held174':read('held.json'),'combined220':r}
    keys=['prefix9','attention10','prefix10','prefix12','edgecut12','project514','prefix12_support','metal_drop3']
    same=['prefix9_footprint','attention10_footprint','prefix10_footprint','prefix12_footprint']
    if Path('metal_transfer10.json').exists():keys.append('metal_transfer10')
    records=[];db={};detail={}
    for name in keys+same:
        d=read(name+'.json');db[name]=d
        assert len(d)==226
        detail[name]={}
        far=focus(d);assert len(far)==6
        for label,seq in rows.items():
            z=summary(seq,d)
            vals={a:b for a,b in z.items() if a!='class_tp_fp_fn'}
            t=dict(name=name,group=label,**vals)
            for mode,th,key in [('typed',.5,'iou50'),('typed_point',.3,'center'),('loc',.3,'loc'),('loc_point',.3,'loc_center')]:
                tmp=summary(seq,d,mode,th)
                for field in ('tp','fp','fn','complete'):t[key+'_'+field]=tmp[field]
            for mode,key in [('typed','m3'),('typed_point','m3_center')]:
                q,fp,fn=per_target(seq,d,mode=mode,sid=3)
                t[key+'_tp']=len(q);t[key+'_fp']=fp;t[key+'_fn']=fn
            t['supplementary_far6']=sum(a['typed']for a in far)
            records.append(t)
            detail[name][label]=dict(typed=z,decomposition=report(d,seq))
            if label in ['dev47rows','held174','combined220']:
                print(name,label,*[t[k]for k in ('tp','fp','fn','complete','multi_complete','empty_with_fp','center_tp','loc_tp','iou50_tp','m3_tp','m3_fp','m3_center_tp','supplementary_far6')])
    with open('comparison_scores.csv','w',newline='')as f:
        w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
    pairs={}
    for a,b in list(combinations(same,2))+[('prefix12','edgecut12'),('prefix12','project514'),('prefix12_footprint','metal_drop3')]:
        u,_,_=per_target(r,db[a]);v,_,_=per_target(r,db[b])
        pairs[a+' vs '+b]=dict(only_first=sorted(u-v),only_second=sorted(v-u),both=len(u&v))
    comp=bboxes(read('shared9.json'));base=bboxes(db['prefix9'])
    assert len(comp)==len(base)
    diff=[k for k in comp if comp[k]!=base[k]]
    print('Independent passes at 9: different IDs or boxes',len(diff),diff[:4])
    Path('summary.json').write_text(json.dumps(dict(metrics=detail,paired=pairs,shared9_different_boxes=diff),indent=1))
if __name__=='__main__':run()
