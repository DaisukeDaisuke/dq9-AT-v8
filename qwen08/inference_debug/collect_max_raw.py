"""Optional comparison adapter: read pre-existing Max detector, no retraining.
Supply the local comparison source itself on PYTHONPATH; no AT/DAG calls.
"""
import argparse
import json
from pathlib import Path
import cv2 as cv
import torch
from bench import open_cache,predict
from fast_refiner import FastRefiner

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('rom','bank','models','body','rule','cache','out'):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    cv.setNumThreads(1);torch.set_num_threads(1)
    bench,x=open_cache(a.cache)
    mode=json.loads(a.rule.read_text())['variant']
    # predict() passes pixels, prior map and time context, never annotations.
    rr,ms=predict(FastRefiner(a.rom,a.bank,a.models,a.body,mode),bench,x)
    idx=[dict(clip=w['clip'],tick=w['tick'],index=w['index'])for w in bench['windows']]
    a.out.write_text(json.dumps(dict(rows=idx,raw=rr,ms=ms)))
    print(len(rr),'rows of private pre-admission signals')

