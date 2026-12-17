"""Private evaluation. Count detections, not individuals. No model or fitting libraries required."""
from evaluate import *
def unpack(fields,depth,kind):
    return {k:dict(pred=v[str(depth)][kind])for k,v in fields.items()}
def triple(n):return [n[k]for k in ('tp','fp','fn')]
def process(gt0,p,mode='typed_point'):
    t=len(match(gt0,p,mode))
    return np.array([t,len(p)-t,len(gt0)-t],int)
def met(rows,d,mode='typed_point'):
    val=np.zeros(3,int)
    for w in rows:
        g=[x for x in truth(w)if x[0]==3];p=[x for x in d[wire(w)]['pred']if x[0]==3]
        val+=process(g,p,mode)
    return val.tolist()
def compare(rows,d,other):
    gains=losses=new_false=cleared=0
    for w in rows:
        g=truth(w);p=d[wire(w)]['pred'];q=other[wire(w)]['pred']
        m=match(g,p,'typed_point');n=match(g,q,'typed_point')
        old={i for i,j in m};new={i for i,j in n}
        gains+=len(new-old);losses+=len(old-new)
        extra=(len(q)-len(n))-(len(p)-len(m))
        new_false+=max(extra,0);cleared+=max(-extra,0)
    return dict(new_true=gains,lost_true=losses,added_fp_count_by_screen=new_false,removed_fp_count_by_screen=cleared)
def group(rows,d):
    return dict(center=summary(rows,d,'typed_point'),location_only=triple(summary(rows,d,'loc_point')),
                iou03=summary(rows,d,'typed'),metal=met(rows,d),metal_iou03=met(rows,d,'typed'))
def cases(rows,d):
    out={}
    for w in rows:
        k=wire(w);g=truth(w);p=d[k]['pred'];m=match(g,p,'typed_point')
        gt3=[q for q in g if q[0]==3];p3=[q for q in p if q[0]==3]
        if gt3 or p3 or len(m)!=len(g) or len(m)!=len(p):
            out[k]=dict(score=[len(m),len(p)-len(m),len(g)-len(m)],metal=process(gt3,p3).tolist(),
                        correct_target_indices=[i for i,j in m])
    return out
def check_prior(r,d):
    def ids(row):return [(c,b)for c,s,b in row['pred']]
    return sum(ids(v)!=ids(d[k])for k,v in r.items())
def transitions(rows,base,other):
    def events(d):
        errors={};truth_hits=set()
        for w in rows:
            k=wire(w);p=[a for a in d[k]['pred']if a[0]==3];g=[a for a in truth(w)if a[0]==3]
            t=match(g,p,'typed_point')
            truth_hits.update((k,i)for i,j in t)
            if len(p)>len(t):errors[k]=len(p)-len(t)
        return errors,truth_hits
    a,x=events(base);b,y=events(other)
    return dict(old_error_times=len(a),new_error_times=len(b),common_error_times=len(set(a)&set(b)),
        vanished_error_times=len(set(a)-set(b)),introduced_error_times=len(set(b)-set(a)),
        lost_metal=len(x-y),recovered_metal=len(y-x))
def adjacent(path):
    values=read(path)
    first=read('previous/patch_new_truth.json');corrected=read('previous/patch_review_truth.json')
    sch=read('patch_new/schedule.json');assert set(values)=={r['key']for r in sch}and len(values)==22
    extra_path=path.with_name(path.name.replace('_neighbours','_support_neighbours'))
    if extra_path.exists():
        supported=read(extra_path)
        for k in values:values[k]['20']['supported']=supported[k]['pred']
    out={}
    for view in ('all_review','excluding_two','initial'):
        for layer in (10,20):
            for mode in ('raw','confirmed','supported'):
                if mode not in next(iter(values.values()))[str(layer)]:continue
                s=np.zeros(3,int)
                for row in sch:
                    q='%02d'%row['index']
                    if view=='excluding_two' and first[q]!=corrected[q]:continue
                    b=(first if view=='initial'else corrected)[q]
                    p=[a for a in values[row['key']][str(layer)][mode]if a[0]==3]
                    s+=process([[3,b]],p)
                out[f'{view}_{layer}_{mode}']=s.tolist()
    return out
def run():
    rr=unique(full+sample);assert len(rr)==220 and sum(len(truth(w))for w in rr)==130
    old=read('baseline10.json')
    groups={'published_38_10_'+k:v for k,v in old.items()}
    side={};results={};private={}
    for name in ('q4','q38'):
        path=Path(name+'_fields.json')
        if not path.exists():continue
        fields=read(path);assert len(fields)==226
        for j in (10,20):
            for mode in ('raw','icon','confirmed'):
                if mode not in next(iter(fields.values()))[str(j)]:continue
                key=f'{name}_{j}_{mode}';groups[key]=unpack(fields,j,mode)
                if name=='q38' and j==10:
                    side['prior_differences_'+mode]=check_prior(old[mode],groups[key])
        ad=Path(name+'_neighbours.json')
        if ad.exists():side[name+'_adjacent_metal']=adjacent(ad)
    for version in ('q4','q38'):
        if Path(version+'_support.json').is_file():
            groups[version+'_20_supported']=read(version+'_support.json')
    for k,d in groups.items():
        results[k]=dict(combined220=group(rr,d),paired209=group(full,d))
        private[k]=cases(rr,d)
        results[k]['metal_vs_old_raw']=transitions(rr,old['raw'],d)
        results[k]['metal_vs_old_confirmed']=transitions(rr,old['confirmed'],d)
        r=results[k]['combined220']
        print(k,'center',triple(r['center']),'metal',r['metal'],'IoU',triple(r['iou03']),'location',r['location_only'])
    for mode in ('raw','confirmed'):
        for left,right in [('published_38_10','q4_10'),('published_38_10','q4_20'),('q38_20','q4_20'),('q4_10','q4_20'),('q38_10','q38_20')]:
            a,b=left+'_'+mode,right+'_'+mode
            if a in groups and b in groups:side[a+'_to_'+b]=compare(rr,groups[a],groups[b])
    if 'q38_20_supported' in groups and 'q4_20_supported' in groups:
        side['supported_38_vs_4']=compare(rr,groups['q38_20_supported'],groups['q4_20_supported'])
    if 'q4_20_supported' in groups:
        side['q4_20_confirmation_to_support']=compare(rr,groups['q4_20_confirmed'],groups['q4_20_supported'])
    Path('q4_scores.json').write_text(json.dumps(dict(all=results,checks=side),indent=1))
    Path('private_cases.json').write_text(json.dumps(private,indent=1))
if __name__=='__main__':run()
