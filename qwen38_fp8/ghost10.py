"""Check if the temporal output coincides with the previous-only output. A spatial coincidence is not proof of identity.
Record the component assignment, as opposed to single-patch margins, for every metal reference location."""
from gallery10 import *
from history import rows,load4
from evaluate import read,truth,match,unique,full,sample
from gate10 import corroborated
@torch.inference_mode()
def run():
    t=Tower(10);ix=index(t);rule=Coverage()
    g={wire(w):truth(w)for w in unique(full+sample)}
    temporal=read('temporal10.json')['records']
    assert len(temporal)==14
    data={}
    for k in rows():
        prev,cur=load4(k)[-2:]
        a,b=t([prev,cur])[10]
        before,_=predict(ix,rule,a)
        now,q=predict(ix,rule,b)
        out=temporal[k]['native']
        extras=[]
        hits=match(g[k],out,'typed_point')
        for j,(sid,score,box)in enumerate(out):
            if any(qj==j for qi,qj in hits):continue
            x,y=(box[0]+box[2])/2,(box[1]+box[3])/2
            prev_same=any(c==sid and l<=x<=r and u<=y<=bot for c,v,(l,u,r,bot)in before)
            extras.append(dict(cls=sid,center=[x,y],same_previous=prev_same))
        m=q['m'];s=q['s'];sid=rule.ids[q['ix']]
        active=((m>=.075)&(s>=.35))
        n,cc,stat,_=cv.connectedComponentsWithStats(active.astype(np.uint8),8)
        patches=[]
        for c,(x0,y0,x1,y1)in g[k]:
            if c!=3:continue
            for y,x in zip(*np.where(active&(sid==3))):
                if not(x0<=x*8+4<=x1 and y0<=y*8+4<=y1):continue
                mask=cc==cc[y,x];votes=np.bincount(sid[mask],weights=m[mask])
                patches.append(dict(xy=[int(x*8+4),int(y*8+4)],component=int(cc[y,x]),cells=int(mask.sum()),m=float(m[y,x]),peak=float(m[mask].max()),
                     votes={str(j):float(votes[j])for j in np.flatnonzero(votes)},winner=int(votes.argmax())))
        data[k]=dict(previous=before,current=now,unmatched_video=extras,patches=patches)
        print(k,[(c,[round((b[0]+b[2])/2),round((b[1]+b[3])/2)])for c,v,b in before],extras,flush=True)
    Path('ghost10.json').write_text(json.dumps(data,indent=1))
if __name__=='__main__':run()
