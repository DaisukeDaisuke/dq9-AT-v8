"""Exclude untrustworthy replays from vision-pair diagnostics without rerendering."""
import argparse,json,statistics
from pathlib import Path
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('trace',type=Path);p.add_argument('pair_root',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--period',type=int,default=4)
    a=p.parse_args()
    raw=json.loads(a.trace.read_text())
    oracle={s:[json.loads(l)for l in (a.pair_root/s/'oracle.jsonl').open()]for s in {r['scene']for r in raw}}
    good=[];bad=[]
    for x in raw:
        f=(x['tick']+1)*a.period
        row=oracle[x['scene']][f]
        reject=(row.get('frame')!=f or not row.get('logic_agrees') or row.get('top_mismatch') or row.get('restore_warmup')
                or x['body_pixels']!=row.get('changed_bottom_pixels'))
        (bad if reject else good).append(x)
    a.out.write_text(json.dumps(dict(retained=good,excluded=bad),indent=1))
    for s in sorted({v['scale']for v in good}):
        for j in ('8','12','merged'):
            rows=[v['data'][j]['relative']for v in good if v['scale']==s]
            print(s,j,sum(r['top_hits']for r in rows),len(rows),statistics.median(r['inside_energy']))
    print('Excluded per scale:',{s:sum(v['scale']==s for v in bad)for s in {v['scale']for v in bad}})
if __name__=='__main__':main()
