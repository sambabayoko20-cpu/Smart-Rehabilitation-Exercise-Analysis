import csv, math, statistics, argparse
from pathlib import Path
FILES={'T1':'20261206_052612','T2':'20261206_183343','T3':'20261206_185229','T4':'20261206_191440','T4-B':'20261207_004839','S1':'20261207_013007','S2':'20261207_014622','S3':'20261207_015443'}
def quantile(a,p):
    a=sorted(a); i=(len(a)-1)*p; j=int(i); return a[j]+(a[min(j+1,len(a)-1)]-a[j])*(i-j)
def num(r,k):
    try:
        v=float(r[k]); return v if math.isfinite(v) else None
    except (KeyError,ValueError,TypeError): return None
def run(root):
    out=root/'PlausibilityBenchmark'; out.mkdir(exist_ok=True); pairs=[]; summary=[]
    for name,stamp in FILES.items():
        setup=name.startswith('S'); prefix='knee_pose_diagnostics_v45a_' if setup else 'knee_diagnostic_profile_v44_'
        with (root/(prefix+stamp+'.csv')).open(newline='') as f: rows=list(csv.DictReader(f))
        prev=None; local=[]
        for r in rows:
            t=num(r,'session_seconds' if setup else 'time_seconds'); a=num(r,'raw_angle'); valid=a is not None and (r['status']=='TRACKING_OK' if setup else r['landmarks_visible'].lower()=='true')
            pts=[(num(r,j+'_x'),num(r,j+'_y')) for j in ('hip','knee','ankle')] if setup else []
            pts=[(x*640,y*480) for x,y in pts] if pts and all(x is not None and y is not None for x,y in pts) else None
            if not valid or t is None: prev=None; continue
            if prev:
                pt,pa,pp=prev; dt=t-pt
                if 0<dt<=0.5:
                    d={'test':name,'time':t,'dt':dt,'angular_speed':abs(a-pa)/dt}
                    if pts and pp:
                        for j,x,y in zip(('hip','knee','ankle'),pts,pp): d[j+'_speed']=math.dist(x,y)/dt
                        for j,i in [('thigh',0),('shin',1)]:
                            old=math.dist(pp[i],pp[i+1]); new=math.dist(pts[i],pts[i+1]); d[j+'_change_pct']=100*abs(new-old)/old if old>0 else None
                    local.append(d)
            prev=(t,a,pts)
        pairs.extend(local)
        for metric in ['angular_speed','hip_speed','knee_speed','ankle_speed','thigh_change_pct','shin_change_pct']:
            vals=[d[metric] for d in local if d.get(metric) is not None]
            if vals: summary.append(dict(test=name,metric=metric,n=len(vals),median=quantile(vals,.5),p95=quantile(vals,.95),p99=quantile(vals,.99),maximum=max(vals)))
    for filename,data in [('pairs.csv',pairs),('summary.csv',summary)]:
        with (out/filename).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in data for k in r))); w.writeheader(); w.writerows(data)
    for r in summary:
        print(r['test'],r['metric'],r['n'],*(round(r[k],2) for k in ('median','p95','p99','maximum')))
    normal=[r['angular_speed'] for r in pairs if r['test'] in ('T1','T2','T3')]; print('NORMAL pooled',len(normal),quantile(normal,.95),quantile(normal,.99),max(normal))
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent); run(p.parse_args().root)
