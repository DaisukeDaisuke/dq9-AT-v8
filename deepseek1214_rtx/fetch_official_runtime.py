#!/usr/bin/env python3
"""Fetch pinned, small official runtime Python/config files, with exact hashes.
This script never runs downloaded code. Vision loading performs a second check.
"""
import argparse,hashlib
from pathlib import Path
from urllib.request import Request,urlopen
from fetch_1214_vision import BASE,KNOWN
PINS={
    'config.json':KNOWN['config.json'],
    'inference/vision.py':'5d49edc196a4ef22384abe76d35a40098cbe1e74b586c8f66a2edff4f076b26c',
    'inference/image_processor.py':'a7879f4e2459d35f23f6aa61d6eaa8d287e8a7c501bfe304864237b18ed2efe6',
    'LICENSE':'f2c6c602815669d292889e5be8c802f2ed950653b77999b1584e8e6aed25d040'}
def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--out',type=Path,default=Path('official'))
    p=a.parse_args()
    for n,d in PINS.items():
        dest=p.out/n
        if not dest.exists():
            q=Request(BASE+n,headers={'User-Agent':'dq9-frozen-vision-source/1','Accept-Encoding':'identity'})
            with urlopen(q,timeout=45)as r:
                if r.status!=200 or not r.geturl().startswith('https://'):raise RuntimeError('bad response '+n)
                b=r.read(128*1024+1)
            if not b or len(b)>128*1024 or hashlib.sha256(b).hexdigest()!=d:
                raise RuntimeError('source hash mismatch '+n)
            dest.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
            with dest.open('xb')as f:f.write(b)
        if hashlib.sha256(dest.read_bytes()).hexdigest()!=d:raise RuntimeError('existing file changed '+n)
        print(n,d)
if __name__=='__main__':main()

