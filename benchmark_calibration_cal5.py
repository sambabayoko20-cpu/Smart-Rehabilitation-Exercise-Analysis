import csv, statistics, argparse
from pathlib import Path
from quality_score_v5 import calculate_quality_score as old
from quality_score_v5_calibrated import calculate_quality_score as new

def main():
    p=argparse.ArgumentParser(); p.add_argument('--input',default='knee_quality_scores_profile_v45g_20261213_214115.csv'); p.add_argument('--output',default='CAL5Final'); a=p.parse_args()
    with open(a.input,newline='',encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    assert len(rows)==10 and all(r['score_version']=='V5.0-precalibration' for r in rows)
    results=[]
    for r in rows:
        args=[float(r[k]) for k in ('max_angle','duration_seconds','tracking_ratio')]; x,y=old(*args),new(*args)
        assert x and y
        for k in ('amplitude_score','tracking_score','tracking_validity_percent'): assert x[k]==y[k]
        for k in ('total_score','movement_quality_score','duration_score'): assert abs(x[k]-float(r[k]))<=.011 and y[k]>=x[k]
        results.append(dict(repetition=r['repetition'],old_ges=x['total_score'],new_ges=y['total_score'],old_mqs=x['movement_quality_score'],new_mqs=y['movement_quality_score'],old_duration=x['duration_score'],new_duration=y['duration_score']))
    out=Path(a.output); out.mkdir(exist_ok=True)
    with (out/'scores.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=results[0]); w.writeheader(); w.writerows(results)
    for k in list(results[0])[1:]: print(k,round(statistics.mean(r[k] for r in results),4))
    print('PASS: 10/10 calibration rows')
if __name__=='__main__': main()
