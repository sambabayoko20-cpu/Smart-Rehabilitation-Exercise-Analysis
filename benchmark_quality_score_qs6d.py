"""Historical numerical regression; does not validate physical accuracy."""
import csv
from pathlib import Path
from collections import defaultdict
from statistics import mean
import argparse
import quality_score_v4 as v4
import quality_score_v5 as v5
from benchmark_quality_score_qs5 import SESSIONS

def read(path):
    with path.open(newline='') as f: return list(csv.DictReader(f))

def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=Path('.')); root=p.parse_args().root
    refs=defaultdict(list)
    for row in read(root/'QS5Final'/'repetitions.csv'):
        if row['candidate']=='Q3-D1': refs[row['session']].append(row)
    counts=[7,10,10,5,10,5,1,4]; output=[]
    for (session,key),count in zip(SESSIONS.items(),counts):
        files=list(root.glob('knee_quality_scores*'+key+'*.csv'))
        if len(files)!=1: raise RuntimeError(f'{session}: expected one CSV, got {files}')
        rows=read(files[0]); assert len(rows)==len(refs[session])==count
        group=[]
        for row,ref in zip(rows,refs[session]):
            a,t,r=(float(row[k]) for k in ('max_angle','duration_seconds','tracking_ratio'))
            assert (a,t,r)==tuple(float(ref[k]) for k in ('angle','duration','tracking'))
            assert float(row['total_score'])==float(ref['recorded_v4'])
            old=v4.calculate_quality_score(a,t,r); new=v5.calculate_quality_score(a,t,r)
            assert old is not None and new is not None
            assert row['score_version']==v4.SCORE_VERSION and new['score_version']==v5.SCORE_VERSION
            old_err=max(abs(old[k]-float(row[k])) for k in old)
            # Independent piecewise reference for Q3-D1 components.
            amp=10 if a>=175 else (a-150)*.4
            dur=0 if t<=.5 or t>=7 else (t-.5)*22.5 if t<2.5 else 45 if t<=4 else (7-t)*15
            track=45*r
            comp_err=max(abs(new[k]-val) for k,val in zip(('amplitude_score','duration_score','tracking_score'),(amp,dur,track)))
            ges_err=abs(new['total_score']-float(ref['ges'])); mqs_err=abs(new['movement_quality_score']-float(ref['mqs']))
            assert abs(new['tracking_validity_percent']-100*r)<=.005000001
            passed=old_err<=.010000001 and max(comp_err,ges_err,mqs_err)<=.005000001
            group.append(dict(session=session,repetition=row['repetition'],angle=a,duration=t,tracking=r,recorded_v4=row['total_score'],recomputed_v4=old['total_score'],**new,old_max_error=old_err,component_max_error=comp_err,ges_error=ges_err,mqs_error=mqs_err,result='PASS' if passed else 'FAIL'))
        output.extend(group)
        print(session,len(group),sum(x['result']=='PASS' for x in group),f"V4={mean(float(x['recorded_v4']) for x in group):.2f}",f"GES={mean(x['total_score'] for x in group):.2f}",f"MQS={mean(x['movement_quality_score'] for x in group):.2f}")
    out=root/'QS6DFinal'; out.mkdir(exist_ok=True)
    with (out/'regression.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(output[0])); w.writeheader(); w.writerows(output)
    passed=sum(x['result']=='PASS' for x in output)
    for k in ('old_max_error','component_max_error','ges_error','mqs_error'): print(k,f'{max(x[k] for x in output):.6f}')
    print(f'PASS {passed}/{len(output)}'); print('Saved:',out/'regression.csv')
    if passed!=len(output): raise SystemExit(1)
if __name__=='__main__': main()
