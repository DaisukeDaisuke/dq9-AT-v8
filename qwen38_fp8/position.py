"""Post-detection diagnostics only. Supplementary far boxes marked on original frames, not used at inference."""
from evaluate import *
boxes=json.loads(Path('far_boxes.json').read_bytes())
def focus(d):
    data=[]
    for j,b in zip(range(6972,6988,3),boxes):
        k='7534_8253_'+str(j)
        if k not in d:continue
        p=d[k]['pred']
        data.append(dict(tick=j,far=b,all_outputs=p,loc=bool(match([[88,b]],p,'loc')),typed=bool(match([[88,b]],p)),point=bool(match([[88,b]],p,'typed_point'))))
    return data
def report(d,rr):
    stats=collections.Counter()
    for w in rr:
        p=d[wire(w)]['pred'];g=truth(w)
        a=match(g,p);b=match(g,p,'typed_point');c=match(g,p,'loc')
        stats.update(typed=len(a),point=len(b),loc=len(c),n=len(g))
        for j,(sid,bb)in enumerate(g):
            if any(u==j for u,_ in a):continue
            if any(u==j for u,_ in b):stats['center_in_box_but_iou_failed']+=1
            elif any(u==j for u,_ in c):stats['localized_wrong_id']+=1
            elif any(iou(bb,x[2])>0 for x in p):stats['partial_overlap']+=1
            else:stats['no_overlap']+=1
    return dict(stats)
if __name__=='__main__':
    for f in sys.argv[1:]:
        d=read(f);out={'far':focus(d)}
        for tag,rr in [('sample',sample),('full',full),('unique',unique(full+sample))]:
            if all(wire(w)in d for w in rr):out[tag]=report(d,rr)
        Path(Path(f).stem+'_position.json').write_text(json.dumps(out,indent=2))
        print(f,out)
