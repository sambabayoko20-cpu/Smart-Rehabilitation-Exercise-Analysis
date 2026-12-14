"""QS5 offline score comparison. No clinical validation or calibration."""
import csv, statistics as st, argparse
from pathlib import Path
from quality_score_v4 import calculate_quality_score
SESSIONS={'C1':'v45d_20261207_152154','C2':'v45d_20261207_153727','C3':'v45d_20261207_160428','C4':'v45d_20261207_161710','E4-E':'v45e_20261211_184212','Good':'v41_20261130_201040','Shallow':'v41_20261130_201751','Rushed':'v41_20261130_202411'}
WEIGHTS=[(20,50,30),(10,60,30),(10,45,45),(10,40,50),(5,55,40)]
DUR=[(1,2.5,4,6),(.5,2.5,4,7),(.5,2,4.5,7)]
def clamp(x): return max(0,min(1,x))
def score(a,t,r,w,p,old=False):
    l,b,c,h=p
    x=w[0]*(.6+.4*clamp((a-165)/10) if old else clamp((a-150)/25))
    y=w[1]*clamp(min((t-l)/(b-l),(h-t)/(h-c)))
    return x+y+w[2]*r,100*(x+y)/(w[0]+w[1])
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=Path('.')); args=ap.parse_args(); root=args.root
    data=[]
    for s,key in SESSIONS.items():
        files=sorted(root.glob('knee_quality_scores*'+key+'*.csv'))
        if len(files)!=1: raise RuntimeError(f'{s}: expected one file, found {files}')
        with files[0].open(newline='') as f:
            for row in csv.DictReader(f):
                a,t,r=map(float,[row['max_angle'],row['duration_seconds'],row['tracking_ratio']]); ref=calculate_quality_score(a,t,r)
                if ref is None: raise ValueError(row)
                data.append((s,a,t,r,float(row['total_score'])))
    assert len(data)==52
    configs=[('Q0-D0',(50,30,20),DUR[0],True)]+[(f'Q{i}-D{j}',w,p,False) for i,w in enumerate(WEIGHTS,1) for j,p in enumerate(DUR)]
    out=root/'QS5Final'; out.mkdir(exist_ok=True); results=[]; detail=[]
    for name,w,p,old in configs:
        groups={}; perturb_a=[]; perturb_t=[]; perturb_m=[]
        for s,a,t,r,recorded in data:
            g,m=score(a,t,r,w,p,old); groups.setdefault(s,[]).append(g)
            detail.append(dict(candidate=name,session=s,angle=a,duration=t,tracking=r,recorded_v4=recorded,ges=g,mqs=m))
            if s in list(SESSIONS)[:5]:
                for sign in [-1,1]:
                    ga,ma=score(max(0,min(180,a+sign*10.81)),t,r,w,p,old); gt,_=score(a,max(0,t+sign*.235),r,w,p,old)
                    perturb_a.append(abs(ga-g)); perturb_m.append(abs(ma-m)); perturb_t.append(abs(gt-g))
        mainvals=[v for s in list(SESSIONS)[:5] for v in groups[s]]
        slope=2 if old else w[0]/25
        row=dict(candidate=name,mean=st.mean(mainvals),sd=st.pstdev(mainvals),saturated=sum(v>=99.999999 for v in mainvals),angular_slope=slope,angular_linear=slope*10.81,mqs_angular_linear=slope*10.81*100/(w[0]+w[1]),angular_stress=st.mean(perturb_a),mqs_angular_stress=st.mean(perturb_m),time_stress=st.mean(perturb_t),time_linear=max(w[1]/(p[1]-p[0]),w[1]/(p[3]-p[2]))*.235,tracking_drop_30=w[2]*.3,**{s:st.mean(v) for s,v in groups.items()})
        results.append(row); print(name,*(f'{row[k]:.2f}' for k in ['mean','sd','angular_stress','time_stress','Good','Rushed']),row['saturated'])
    for filename,rows in [('summary.csv',results),('repetitions.csv',detail)]:
        with (out/filename).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print('Saved:',out,'rows:',len(detail))
if __name__=='__main__': main()
