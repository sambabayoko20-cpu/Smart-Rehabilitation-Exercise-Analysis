import ast,csv,math,argparse
from pathlib import Path
from collections import Counter
from benchmark_landmark_plausibility import FILES,num

def run(root):
    tree=ast.parse((root/'knee_extension_profile_v45c.py').read_text(encoding='utf-8'))
    node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='PlausibilityMonitor')
    ns={'math':math}; exec(compile(ast.Module(body=[node],type_ignores=[]),'<monitor>','exec'),ns)
    Monitor=ns['PlausibilityMonitor']; out=root/'PlausibilityV45C'; out.mkdir(exist_ok=True)
    summaries=[]; traces=[]
    for test,stamp in FILES.items():
        setup=test.startswith('S'); prefix='knee_pose_diagnostics_v45a_' if setup else 'knee_diagnostic_profile_v44_'
        with (root/(prefix+stamp+'.csv')).open(newline='') as f: rows=list(csv.DictReader(f))
        monitor=Monitor(); counts=Counter(); flags=Counter(); evaluated=0
        for r in rows:
            t=num(r,'session_seconds' if setup else 'time_seconds'); a=num(r,'raw_angle'); valid=a is not None and (r['status']=='TRACKING_OK' if setup else r['landmarks_visible'].lower()=='true')
            # Fixed dummy geometry only for angular-only replay; geometry outputs are suppressed.
            coords=[num(r,j+'_'+k) for j in ('hip','knee','ankle') for k in ('x','y','visibility')] if setup else [.2,.2,1,.4,.4,1,.6,.6,1]
            if any(v is None for v in coords): valid=False
            if t is None: raise ValueError('Missing timestamp')
            result=monitor.update(t,(r.get('phase'),r.get('leg')),a if valid else None,coords,640,480)
            status,flag,streak,dt,*values=result
            if not setup: values[1:]=[None]*5
            counts[status]+=1; flags.update(flag.split(';') if flag else []); evaluated+=values[0] is not None
            traces.append(dict(test=test,time=t,mode='full' if setup else 'angular_only',status=status,flags=flag,stable_streak=streak,dt=dt,**dict(zip(Monitor.fields,values))))
        summary=dict(test=test,mode='full' if setup else 'angular_only',observations=len(rows),evaluated=evaluated,**{k:counts[k] for k in ('TRACKING_INVALID','PLAUSIBILITY_PENDING','PLAUSIBILITY_OK','PLAUSIBILITY_WARNING')},**{k:flags[k] for k in (*Monitor.warnings,'RECOVERY_STABILIZING','INSUFFICIENT_HISTORY')})
        summaries.append(summary); print(summary)
    for name,data in [('summary.csv',summaries),('trace.csv',traces)]:
        with (out/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    for r in traces:
        if r['test']=='T4-B' and r['flags'] and 23<=r['time']<=32 and 'HIGH_ANGULAR' in r['flags']: print('T4-B warning',r['time'],r['angular_speed'])
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent); run(p.parse_args().root)
