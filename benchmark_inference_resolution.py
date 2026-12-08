"""Offline paired benchmark. Source timestamps, not processing wall time, drive scoring."""
import argparse, csv, math, time, statistics
from pathlib import Path
from collections import deque, Counter
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from quality_score_v4 import calculate_quality_score


def write_csv(path, rows, fields=None):
    with path.open('w', newline='') as f:
        w=csv.DictWriter(f, fieldnames=fields or list(rows[0])); w.writeheader(); w.writerows(rows)


def angle(points):
    a,b,c=points
    u=((a.x-b.x)*640,(a.y-b.y)*480); v=((c.x-b.x)*640,(c.y-b.y)*480)
    m=math.hypot(*u)*math.hypot(*v)
    return math.degrees(math.acos(max(-1,min(1,sum(x*y for x,y in zip(u,v))/m)))) if m>1e-8 else None


def evaluate(rows, window):
    history=deque(maxlen=window); stage='WAITING'; last=None; start=None; peak=None; total=valid=0
    events=Counter(); reps=[]; trace=[]
    for r in rows:
        t=r['time_seconds']; raw=r['raw_angle']; event=[]; sm=None
        if last is not None and t-last>.5:
            if stage in ('EXTENDING','EXTENDED'): events['aborted']+=1; event.append('ABORTED')
            stage='WAITING'; history.clear(); last=None
        if raw is not None:
            last=t; history.append(raw); sm=statistics.mean(history)
        if stage in ('EXTENDING','EXTENDED'):
            total+=1
            if sm is not None: valid+=1; peak=max(peak,sm)
        if sm is not None:
            if stage=='WAITING' and sm<=115: stage='FLEXED'
            elif stage=='FLEXED' and sm>115:
                stage='EXTENDING'; start=t; peak=sm; total=valid=1; event.append('STARTED')
            elif stage=='EXTENDING':
                if sm>=165: stage='EXTENDED'; event.append('REACHED')
                elif sm<=115: stage='FLEXED'; events['incomplete']+=1; event.append('INCOMPLETE')
            elif stage=='EXTENDED' and sm<=115:
                score=calculate_quality_score(peak,t-start,valid/total)
                reps.append(dict(rep=len(reps)+1,start=start,end=t,peak_angle=peak,duration=t-start,tracking_ratio=valid/total,**score))
                stage='FLEXED'; event.append('COMPLETED')
        trace.append(dict(**r,smoothed_angle=sm,stage=stage,event=';'.join(event)))
    return reps,trace,events,int(stage in ('EXTENDING','EXTENDED'))


def main():
    p=argparse.ArgumentParser(); p.add_argument('video',type=Path); p.add_argument('--hz',type=float,default=6); p.add_argument('--leg',choices=['RIGHT','LEFT'],default='RIGHT'); a=p.parse_args()
    if not 0<a.hz<=30: p.error('hz must be in (0,30]')
    with a.video.with_suffix('.csv').open(newline='') as f: stamps=[float(r['time_seconds']) for r in csv.DictReader(f)]
    if not stamps or stamps[0]>-8 or stamps[-1]<59.5 or any(y<x for x,y in zip(stamps,stamps[1:])): raise ValueError('Incomplete or invalid timestamp recording')
    # Select the first actual captured frame at or after each target time.
    selected=set(); target=-8.0
    for i,t in enumerate(stamps):
        if t>=target and t<60:
            selected.add(i)
            while target<=t: target+=1/a.hz
    out=Path('Benchmarks')/a.video.stem; out.mkdir(parents=True,exist_ok=True)
    summary=[]; indices=(24,26,28) if a.leg=='RIGHT' else (23,25,27)
    for width,height in [(640,480),(480,360),(320,240)]:
        tag=f'{width}x{height}'; rows=[]; cap=cv2.VideoCapture(str(a.video)); i=0; last_ms=-1
        opts=vision.PoseLandmarkerOptions(base_options=python.BaseOptions(model_asset_path='pose_landmarker_lite.task'),running_mode=vision.RunningMode.VIDEO,num_poses=1)
        try:
            with vision.PoseLandmarker.create_from_options(opts) as model:
                while True:
                    ok,frame=cap.read()
                    if not ok: break
                    if i>=len(stamps): raise ValueError('Video has more frames than timestamp CSV')
                    t=stamps[i]; idx=i; i+=1
                    if idx not in selected: continue
                    if frame.shape[:2]!=(480,640): raise ValueError('Expected 640x480 source')
                    begin=time.perf_counter(); img=frame if width==640 else cv2.resize(frame,(width,height),interpolation=cv2.INTER_AREA)
                    image=mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)); mid=time.perf_counter()
                    ms=max(last_ms+1,round((t-stamps[0])*1000)); last_ms=ms
                    result=model.detect_for_video(image,ms); end=time.perf_counter()
                    if t<0: continue
                    pts=[result.pose_landmarks[0][j] for j in indices] if result.pose_landmarks else []
                    raw=angle(pts) if pts and all(q.visibility is not None and q.visibility>.5 and 0<=q.x<=1 and 0<=q.y<=1 for q in pts) else None
                    row=dict(frame_index=idx,time_seconds=t,raw_angle=raw,preprocess_ms=(mid-begin)*1000,inference_ms=(end-mid)*1000)
                    for k,name in enumerate(('hip','knee','ankle')):
                        for field in ('x','y','visibility'): row[f'{name}_{field}']=getattr(pts[k],field) if pts else None
                    rows.append(row)
        finally: cap.release()
        if i!=len(stamps) or not rows: raise ValueError('Video/timestamp mismatch or no measured frames')
        write_csv(out/f'raw_{tag}.csv',rows)
        for w in (1,3,5):
            reps,trace,events,unfinished=evaluate(rows,w)
            write_csv(out/f'trace_{tag}_w{w}.csv',trace)
            write_csv(out/f'reps_{tag}_w{w}.csv',reps,['rep','start','end','peak_angle','duration','tracking_ratio','amplitude_score','duration_score','tracking_score','total_score'])
            avg=lambda key: statistics.mean(r[key] for r in reps) if reps else None
            summary.append(dict(resolution=tag,window=w,target_hz=a.hz,actual_hz=(len(rows)-1)/(rows[-1]['time_seconds']-rows[0]['time_seconds']),frames=len(rows),valid_frames=sum(r['raw_angle'] is not None for r in rows),completed=len(reps),incomplete=events['incomplete'],aborted=events['aborted'],unfinished=unfinished,mean_peak=avg('peak_angle'),mean_duration=avg('duration'),mean_score=avg('total_score'),mean_preprocess_ms=statistics.mean(r['preprocess_ms'] for r in rows),mean_inference_ms=statistics.mean(r['inference_ms'] for r in rows)))
            print(summary[-1],flush=True)
    write_csv(out/'summary.csv',summary); print('Results:',out)

if __name__=='__main__': main()
