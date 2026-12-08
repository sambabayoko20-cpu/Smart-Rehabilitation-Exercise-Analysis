"""D5-B paced synthetic logging benchmark. Python standard library only."""
import argparse
import csv
import hashlib
import statistics
import time
from contextlib import ExitStack
from pathlib import Path
from benchmark_async_csv_logger import HEADERS, workload, percentile
from async_csv_logger import AsyncCSVLogger


def run(method, folder, fps, seconds):
    n = round(fps * seconds)
    data = []
    rep_frames = 3 * fps
    for i, rows in enumerate(workload(n)):
        pose, diag = list(rows[0][1]), list(rows[1][1])
        done = (i+1) % rep_frames == 0
        pose[0], pose[22], pose[23] = i/fps, 1/fps, 4*fps
        diag[0], diag[6], diag[7], diag[8] = i/fps, i//rep_frames+int(done), done, 3 if done else ''
        diag[10:14] = ['REPETITION_COMPLETED',90,175,1] if done else ['', '', '', '']
        diag[18:20] = [fps, max(.5,3/fps)]
        batch = [('pose',pose),('diagnostic',diag)]
        if done:
            batch.append(('quality',(i/fps,'RIGHT',(i+1)//rep_frames,175,3,1,50,20,20,90,rep_frames,rep_frames,'V4.0')))
        data.append(batch)
    folder.mkdir(parents=True,exist_ok=False)
    streams = {k:(folder/(k+'.csv'),h) for k,h in HEADERS.items()}
    lat, late = [], []
    queue_peak = 0
    missed = 0
    with ExitStack() as stack:
        if method == 'C':
            logger = stack.enter_context(AsyncCSVLogger(streams,capacity=4096,batch_size=32,flush_interval=1.0))
            write = logger.write
        else:
            files = {k:stack.enter_context(open(p,'w',newline='',encoding='utf-8',buffering=1 if method=='A' else -1)) for k,(p,h) in streams.items()}
            writers = {k:csv.writer(f) for k,f in files.items()}
            for k,w in writers.items(): w.writerow(HEADERS[k])
            def write(k,row): writers[k].writerow(row)
        start = last = time.perf_counter()
        for i, rows in enumerate(data):
            target = start+i/fps
            delay = target-time.perf_counter()
            if delay > 0: time.sleep(delay)
            t = time.perf_counter()
            late.append(max(0,t-target)*1000)
            for k,row in rows:
                write(k,row)
                if method=='C': queue_peak=max(queue_peak,logger.queue.qsize())
            if method=='B' and time.perf_counter()-last>=1:
                for f in files.values(): f.flush()
                last=time.perf_counter()
            end=time.perf_counter()
            lat.append((end-t)*1000)
            missed += int(end>target+1/fps)
        remaining=start+seconds-time.perf_counter()
        if remaining>0: time.sleep(remaining)
        close_start=time.perf_counter()
    end=time.perf_counter()
    hashes={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,(p,h) in streams.items()}
    counts={}
    for k,(p,h) in streams.items():
        with p.open(newline='',encoding='utf-8') as f:
            reader=csv.reader(f)
            if next(reader)!=h: raise RuntimeError('Header mismatch')
            counts[k]=sum(1 for _ in reader)
    if counts != {'pose':n,'diagnostic':n,'quality':n//rep_frames}: raise RuntimeError(f'Row count mismatch: {counts}')
    return dict(method=method,fps=fps,observations=n,rows=sum(counts.values()),mean_ms=statistics.mean(lat),median_ms=statistics.median(lat),p95_ms=percentile(lat,.95),p99_ms=percentile(lat,.99),max_ms=max(lat),start_late_p95_ms=percentile(late,.95),deadline_misses=missed,queue_peak_sampled=queue_peak if method=='C' else '',close_ms=(end-close_start)*1000,total_ms=(end-start)*1000),hashes


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds',type=int,default=60)
    parser.add_argument('--trials',type=int,choices=(1,2,3),default=3)
    parser.add_argument('--fps',type=int,nargs='+',choices=(4,7,10),default=[4,7,10])
    args=parser.parse_args()
    if args.seconds<1: parser.error('seconds must be positive')
    root=Path('LoggingRealisticBenchmark')/time.strftime('%Y%m%d_%H%M%S')
    root.mkdir(parents=True,exist_ok=False)
    results=[]
    for fps in args.fps:
        reference=None
        for trial,order in enumerate(('ABC','BCA','CAB')[:args.trials],1):
            for method in order:
                print(f'Running {fps} FPS, trial {trial}, method {method}...',flush=True)
                r,h=run(method,root/f'{fps}fps_{trial}_{method}',fps,args.seconds)
                if reference is None: reference=h
                r.update(trial=trial,integrity=h==reference)
                results.append(r)
                with (root/'summary.csv').open('w',newline='',encoding='utf-8') as f:
                    w=csv.DictWriter(f,fieldnames=list(r)); w.writeheader(); w.writerows(results)
                print(r,flush=True)
                if not r['integrity']: raise RuntimeError('CSV hash mismatch')
    print('\nMEDIANS BY FPS AND METHOD (ms)')
    for fps in args.fps:
        for method in 'ABC':
            rr=[r for r in results if r['fps']==fps and r['method']==method]
            print(fps,method,{k:round(statistics.median(r[k] for r in rr),4) for k in ('mean_ms','median_ms','p95_ms','p99_ms','max_ms','close_ms')},'worst_ms',round(max(r['max_ms'] for r in rr),4),'misses',sum(r['deadline_misses'] for r in rr))
    print(f'Integrity: {sum(r["integrity"] for r in results)}/{len(results)}; Saved: {root / "summary.csv"}')

if __name__=='__main__': main()
