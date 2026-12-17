"""Reconcile the first visual annotation with a separately preserved post-inference pixel review.
No predictions, model weights or pre-inference labels are modified."""
from evaluate import *
def run():
    boxes=read('patch_new_truth.json')
    reviewed=read('patch_review_truth.json')
    log=read('patch_neighbours.json')
    assert set(reviewed)==set(boxes)
    diffs=[k for k in boxes if boxes[k]!=reviewed[k]]
    out={'changed_boxes':len(diffs),'scores':{}}
    for source in ('first','rechecked','discard_disputed'):
        table=boxes if source!='rechecked' else reviewed
        scores=collections.defaultdict(lambda:np.zeros(3,dtype=int))
        for r in log['records'].values():
            if source=='discard_disputed' and r['id']in diffs:continue
            g=[[3,table[r['id']]]]
            for name in ('base','copy'):
                p=[q for q in r[name]if q[0]==3]
                for mode in ('typed_point','typed'):
                    n=len(match(g,p,mode))
                    for group in ('all','vicinity'if r['near']else'others'):
                        scores[group+'_'+name+'_'+mode]+=[n,len(p)-n,len(g)-n]
        out['scores'][source]={k:v.tolist()for k,v in scores.items()}
        if source=='first':assert out['scores'][source]==log['scores']
        print(source,[(k,v.tolist())for k,v in scores.items()if k.startswith('all_')])
    Path('patch_review.json').write_text(json.dumps(out,indent=1))
if __name__=='__main__':run()
