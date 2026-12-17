"""Post-hoc *external* confirmation of existing ID-3 outputs. No new detections are added.
Because every such output in 220 images is covered, rejection-only scores can use 220; direct video models were run on only 14."""
from evaluate import *
from icon10 import count,key
from compare_max import compare
def corroborated(box,temporal):
    x=(box[0]+box[2])/2;y=(box[1]+box[3])/2
    return any(c==3 and a<=x<=b and t<=y<=u for c,v,(a,t,b,u)in temporal)
def run():
    base=read('prefix10_footprint.json');pixel=read('icon_pixel.json')
    video=read('temporal10.json')['records'];linked=read('cross4.json')['records']
    assert len(video)==len(linked)==14 and video.keys()==linked.keys()
    out={}
    all_keys={wire(w)for w in unique(full+sample)}
    for m,r in [('native',video),('linked10',video),('linked4',linked)]:
        for apply_pixel in (False,True):
            src=pixel if apply_pixel else base
            predictions={};rejected=[]
            for k in sorted(all_keys):
                row=src[k]['pred'];p=[]
                for det in row:
                    c,v,b=det
                    if c==3:
                        assert k in r and key(base[k]['pred'])==key(r[k]['single'])
                        if not corroborated(b,r[k][m]):rejected.append(k);continue
                    p.append(det)
                predictions[k]=dict(pred=p)
            tag=m+('_and_icon'if apply_pixel else '')
            out[tag]=dict(rejected=rejected,scores=count(predictions),predictions=predictions)
            print(tag,out[tag]['scores']['metal'],out[tag]['scores']['center']['tp'],out[tag]['scores']['center']['fp'],rejected)
    best=out['native_and_icon']['predictions']
    paired=dict(typed=compare(full,best),metal=compare(full,best,metal=True),location=compare(full,best,location=True),ticks=len(full),targets=sum(len(truth(w))for w in full))
    Path('confirmed_scores209.json').write_text(json.dumps(paired,indent=1))
    if Path('icon_vectors.json').exists():
        assert all(key(readout['pred'])==key(pixel[k]['pred'])for k,readout in read('icon_vectors.json').items())
    if Path('confirmed14.json').exists():
        actual=read('confirmed14.json');assert len(actual)==14
        assert all(key(readout['pred'])==key(best[k]['pred'])for k,readout in actual.items())
    Path('gate10.json').write_text(json.dumps(out))
if __name__=='__main__':run()
