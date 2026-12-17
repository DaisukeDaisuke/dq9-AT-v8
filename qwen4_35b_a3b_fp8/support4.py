"""Post-hoc, non-fitted cross-depth check; not part of the frozen baseline or model.
Only an ID 3 candidate that already passed 20-block confirmation can be removed. No detections are added.
Reuse a weak, same-class, pre-component response of block 10 in its box. No new thresholds or learned parameters."""
from detect4 import *
def accept(rule,q10,confirmed20):
    y,x=np.indices(q10['ix'].shape)
    x=8*x+4;y=8*y+4
    # Exact pre-component thresholds used in Coverage.apply, with the same icon filter and no isolated-cell cutoff.
    active=(rule.ids[q10['ix']]==3)&(q10['m']>=.075)&(q10['s']>=.35)
    pred=[];votes=[]
    for a in confirmed20:
        c,score,(l,u,r,b)=a
        if c!=3:pred.append(a);continue
        n=int(((x>=l)&(x<=r)&(y>=u)&(y<=b)&active).sum())
        votes.append(n)
        if n:pred.append(a)
    return dict(pred=pred,supporting_cells=votes)
class Supported(Detector):
    @torch.inference_mode()
    def run(self,current,history=None):
        self.q10=None
        out=super().run(current,history)
        v=accept(self.rule,self.q10,out[20]['confirmed'])
        # q10 belongs to the first (current-only) call. Detector.run has already applied icon competition in-place.
        out[20]['supported']=v['pred'];out[20]['supporting_cells']=v['supporting_cells']
        return out
    def match(self,j,z):
        p,q=super().match(j,z)
        if j==10 and self.q10 is None:self.q10=q
        return p,q
@torch.inference_mode()
def replay(d,records,files):
    output={};differences=[]
    for key,row in records.items():
        chosen=row['20']['confirmed']
        if not any(q[0]==3 for q in chosen):
            output[key]=dict(pred=chosen,supporting_cells=[]);continue
        im=cv.imread(str(files[key]));z=d.v(im)[10]
        pred,q=d.match(10,z)
        if [(c,b)for c,score,b in pred]!=[(c,b)for c,score,b in row['10']['raw']]:differences.append(key)
        sim=(desc(z.half().float())@d.bank[10].T).amax(-1).numpy()
        q['m'][sim>q['s']]=-1
        output[key]=accept(d.rule,q,chosen)
        print(key,output[key]['supporting_cells'],flush=True)
    if differences:raise RuntimeError('10-layer standalone replay mismatch: '+str(differences))
    return output
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path);p.add_argument('--neighbours',action='store_true')
    p.add_argument('--fields',nargs=2,type=Path,metavar=('OLD','CURRENT'))
    p.add_argument('--out',type=Path,default=Path('supported_inference.json'))
    a=p.parse_args()
    if a.fields:
        t=Supported((10,20),True,cache=a.cache,expected=Path('fingerprint20.json'))
        old,now=[cv.imread(str(f))for f in a.fields]
        a.out.write_text(json.dumps(t.run(now,old),indent=1));return
    d=Detector((10,),True,cache=a.cache,expected=Path('fingerprint20.json'))
    fields=read('q4_fields.json');require(len(fields)==226,'incomplete')
    out=replay(d,fields,{key:'frames/'+key+'.png'for key in fields})
    Path('q4_support.json').write_text(json.dumps(out))
    if a.neighbours:
        fields=read('q4_neighbours.json');require(len(fields)==22,'incomplete')
        files={r['key']:'patch_new/%02d_now.png'%r['index']for r in read('patch_new/schedule.json')}
        out=replay(d,fields,files)
        Path('q4_support_neighbours.json').write_text(json.dumps(out))
if __name__=='__main__':main()
