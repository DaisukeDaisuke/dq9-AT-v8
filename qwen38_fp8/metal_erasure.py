"""Direct negative control: the SAME exact ROM reference coordinates, same state, enemy body erased.
Only measurements at the actual ID-3 attribution pivots; no fitting, no changes to inference."""
from retrieval import *
from tower import Tower
@torch.inference_mode()
def run():
    a=json.loads(Path('metal_paths.json').read_text())
    need={w['positive_ref'][0]for w in a}
    import hashlib
    folder=Path('witness')
    meta=json.loads((folder/'erased.json').read_bytes())
    t=Tower(12);erased={}
    for k in sorted(need,key=lambda s:int(s.split('@')[1])):
        org=cv.imread('refs/'+k+'.png')
        neg=cv.imread(str(folder/(k+'-off.png')))
        assert hashlib.sha256(org.tobytes()+neg.tobytes()).hexdigest()==meta[k]['sha256']
        changed=np.any(org!=neg,axis=-1)
        assert int(changed.sum())==meta[k]['pixels']
        z=desc(t([neg])[12][0].half().float())
        erased[k]=(z,changed)
        print(k,int(changed.sum()))
    out=[]
    for r in a:
        k,x,y=r['positive_ref'];cx,cy=r['xy']
        v=desc(load(r['key'],12))[cy//8,cx//8]
        score=float(desc(load(k,12))[y//8,x//8]@v)
        assert abs(r['score_positive']-score)<.00001
        z,changed=erased[k]
        off=float(z[y//8,x//8]@v)
        delta=int(changed[y-4:y+4,x-4:x+4].sum())
        rec=dict(key=r['key'],group=r['group'],query=r['xy'],reference=r['positive_ref'],changed_cell_pixels=delta,with_enemy=score,erased=off,
              margin_body=score-off,old_negative=r['score_negative'])
        out.append(rec)
        print(rec['key'],rec['group'],round(rec['with_enemy'],4),round(rec['erased'],4),round(rec['margin_body'],4))
    Path('metal_erasure.json').write_text(json.dumps(out,indent=1))
if __name__=='__main__':run()
