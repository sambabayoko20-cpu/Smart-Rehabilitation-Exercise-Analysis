"""D5 synthetic burst benchmark; standard library only."""
import csv
import hashlib
import itertools
import statistics
import time
from pathlib import Path
from contextlib import ExitStack
from async_csv_logger import AsyncCSVLogger

HEADERS = {
'pose': 'session_seconds,phase,armed,leg,model,resolution,pose_count,status,reasons,raw_angle,hip_x,hip_y,hip_visibility,knee_x,knee_y,knee_visibility,ankle_x,ankle_y,ankle_visibility,plausibility_status,plausibility_flags,stable_streak,comparison_dt,angular_speed,thigh_change_pct,shin_change_pct,hip_speed,knee_speed,ankle_speed'.split(','),
'diagnostic': 'time_seconds,selected_leg,raw_angle,smoothed_angle,landmarks_visible,stage,repetitions,rep_completed,rep_duration_seconds,tracking_gap_seconds,events,quality_score,rep_max_angle,rep_tracking_ratio,score_version,hip_visibility,knee_visibility,ankle_visibility,live_fps,adaptive_gap_limit_seconds'.split(','),
'quality': 'time_seconds,leg,repetition,max_angle,duration_seconds,tracking_ratio,amplitude_score,duration_score,tracking_score,total_score,total_frames,valid_frames,score_version'.split(',')}

def workload(n):
    for i in range(n):
        t=i/4; a=90+(i%20)*4; done=i%12==11
        rows=[('pose',(t,'MEASURING',True,'RIGHT','Full','320x240',1,'TRACKING_OK','',a,.5,.4,.99,.6,.6,.98,.7,.8,.97,'PLAUSIBILITY_OK','',3,.25,16,1,1,5,8,10)),('diagnostic',(t,'RIGHT',a,a,True,'EXTENDING',i//12,done,3 if done else '',0,'REPETITION_COMPLETED' if done else '',90 if done else '',175 if done else '',1 if done else '','V4.0',.99,.98,.97,4,.75))]
        if done: rows.append(('quality',(t,'RIGHT',i//12+1,175,3,1,50,20,20,90,12,12,'V4.0')))
        yield rows

def percentile(xs,p):
    s=sorted(xs); k=(len(s)-1)*p; lo=int(k); return s[lo]+(s[min(lo+1,len(s)-1)]-s[lo])*(k-lo)

def run(method, folder, data):
    folder.mkdir(parents=True,exist_ok=True)
    streams={k:(folder/(k+'.csv'),h) for k,h in HEADERS.items()}
    start=time.perf_counter(); lat=[]; last=time.monotonic()
    with ExitStack() as stack:
        if method=='C':
            logger=stack.enter_context(AsyncCSVLogger(streams,capacity=4096,batch_size=32,flush_interval=1.0)); write=logger.write
        else:
            files={k:stack.enter_context(open(p,'w',newline='',encoding='utf-8',buffering=1 if method=='A' else -1)) for k,(p,h) in streams.items()}
            writers={k:csv.writer(f) for k,f in files.items()}
            for k,w in writers.items(): w.writerow(HEADERS[k])
            def write(k,row): writers[k].writerow(row)
        for rows in data:
            t=time.perf_counter_ns()
            for k,row in rows: write(k,row)
            if method=='B' and time.monotonic()-last>=1:
                for f in files.values(): f.flush()
                last=time.monotonic()
            lat.append((time.perf_counter_ns()-t)/1000)
        close_start=time.perf_counter()
    end=time.perf_counter()
    hashes={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,(p,h) in streams.items()}
    return dict(method=method,mean_us=statistics.mean(lat),median_us=statistics.median(lat),p95_us=percentile(lat,.95),p99_us=percentile(lat,.99),max_us=max(lat),close_ms=(end-close_start)*1000,total_ms=(end-start)*1000),hashes

def main():
    root=Path('LoggingBenchmark'); root.mkdir(exist_ok=True)
    data=list(workload(10000)); reference=None; results=[]
    for trial,order in enumerate(['ABC','BCA','CAB','ACB','BAC'],1):
        for method in order:
            result,hashes=run(method,root/f'trial_{trial}_{method}',data)
            if reference is None: reference=hashes
            result.update(trial=trial,integrity=hashes==reference)
            results.append(result); print(result)
            if not result['integrity']: raise RuntimeError('CSV mismatch')
    with (root/'summary.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0])); w.writeheader(); w.writerows(results)
    print('\nMEDIAN OF FIVE RUNS (latencies us, close/total ms)')
    for m in 'ABC':
        rows=[r for r in results if r['method']==m]; print(m,{k:round(statistics.median(r[k] for r in rows),3) for k in ('mean_us','median_us','p95_us','p99_us','max_us','close_ms','total_ms')})
    print('Integrity: 15/15 runs; 20833 data rows per run. Saved:',root/'summary.csv')

if __name__=='__main__': main()
