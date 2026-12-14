"""Offline paired benchmark; experimental, not clinical validation."""
import argparse, csv, math, statistics, time
from pathlib import Path
from datetime import datetime
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Same transition confirmation rules as V45H.
class Counter:
    def __init__(self):
        self.stage='WAITING_FOR_FLEXION'; self.key=None; self.samples=[]; self.skipped=False; self.recovering=False
        self.last=None; self.previous=None; self.intervals=[]; self.gap_reported=False; self.attempts=0; self.completed=0; self.incomplete=0; self.aborted=0
    def reset(self):
        self.key=None; self.samples=[]; self.skipped=False
    def update(self,t,a):
        gap=min(1.5,max(.5,3*statistics.median(self.intervals))) if self.intervals else .5
        if self.previous is not None:
            dt=t-self.previous
            if dt>gap: self.reset()
            if 0<dt<=gap: self.intervals=(self.intervals+[dt])[-20:]
        self.previous=t
        if self.last is not None and t-self.last>gap and not self.gap_reported:
            if self.stage in ('EXTENDING','EXTENDED'): self.aborted+=1
            self.stage='WAITING_FOR_FLEXION'; self.reset(); self.recovering=True; self.gap_reported=True
        if a is None: self.reset(); return
        self.last=t; self.gap_reported=False
        s=self.stage
        k=('FLEXION' if s=='WAITING_FOR_FLEXION' and a<=115 else 'START' if s=='FLEXED' and a>=125 else 'REACHED' if s=='EXTENDING' and a>=165 else 'INCOMPLETE' if s=='EXTENDING' and a<=115 else 'COMPLETE' if s=='EXTENDED' and a<=115 else None)
        if self.recovering and k=='FLEXION':
            self.recovering=False; self.reset(); self.stage='FLEXED'; return
        if k is None and self.key=='REACHED' and not self.skipped: self.skipped=True; return
        if k is None: self.reset(); return
        if k!=self.key: self.reset(); self.key=k
        self.samples.append(a)
        if len(self.samples)<2: return
        samples=self.samples[:]; self.reset()
        if k=='FLEXION': self.stage='FLEXED'
        elif k=='START':
            self.attempts+=1; self.stage='EXTENDING'
            if all(v>=165 for v in samples): self.stage='EXTENDED'
            elif a>=165: self.key='REACHED'; self.samples=[a]
        elif k=='REACHED': self.stage='EXTENDED'
        elif k=='INCOMPLETE': self.incomplete+=1; self.stage='FLEXED'
        elif k=='COMPLETE': self.completed+=1; self.stage='FLEXED'

def run(video, model, resolution, out, leg):
    mapping=video.with_name(video.stem+'_frames.csv')
    with mapping.open(newline='') as f: rows=list(csv.DictReader(f))
    selected={int(r['video_frame_index']):r for r in rows if r['is_duplicate']=='0'}
    if not selected or len({r['observation_id'] for r in selected.values()})!=len(selected): raise ValueError('Invalid observation mapping')
    cap=cv2.VideoCapture(str(video)); counter=Counter(); angles=[]; lat=[]; last=-1; count=0
    if not cap.isOpened(): raise RuntimeError(f'Cannot open {video}')
    options=vision.PoseLandmarkerOptions(base_options=python.BaseOptions(model_asset_path=str(model)),running_mode=vision.RunningMode.VIDEO,num_poses=1)
    path=out/f'{video.stem}_{model.stem}_{resolution[0]}x{resolution[1]}.csv'
    try:
        with vision.PoseLandmarker.create_from_options(options) as detector, path.open('w',newline='') as f:
            w=csv.writer(f); w.writerow(['observation_id','video_frame_index','capture_elapsed_s','diagnostic_elapsed_s','angle','status','inference_ms','stage','completed',*[f'{j}_{v}' for j in ('hip','knee','ankle') for v in ('x','y','visibility')]])
            i=-1
            while True:
                ok,frame=cap.read(); i+=1
                if not ok: break
                if i not in selected: continue
                r=selected[i]; t=float(r['capture_elapsed_s']); ts=max(last+1,round(t*1000)); last=ts
                h,width=frame.shape[:2]; img=cv2.resize(frame,resolution,interpolation=cv2.INTER_AREA) if (width,h)!=resolution else frame
                image=mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(img,cv2.COLOR_BGR2RGB))
                start=time.perf_counter(); result=detector.detect_for_video(image,ts); ms=(time.perf_counter()-start)*1000; lat.append(ms)
                a=None; coords=['']*9; status='NO_POSE_DETECTED'
                if result.pose_landmarks:
                    p=[result.pose_landmarks[0][j] for j in ((24,26,28) if leg=='RIGHT' else (23,25,27))]; coords=[v for q in p for v in (q.x,q.y,q.visibility)]; status='LANDMARK_REJECTED'
                    if all(q.visibility is not None and q.visibility>.5 and 0<=q.x<=1 and 0<=q.y<=1 for q in p):
                        u=((p[0].x-p[1].x)*width,(p[0].y-p[1].y)*h); v=((p[2].x-p[1].x)*width,(p[2].y-p[1].y)*h); den=math.hypot(*u)*math.hypot(*v); status='ANGLE_UNAVAILABLE'
                        if den>=1e-8: a=math.degrees(math.acos(max(-1,min(1,sum(x*y for x,y in zip(u,v))/den)))); angles.append(a); status='TRACKING_OK'
                counter.update(float(r['diagnostic_elapsed_s']),a); count+=1
                w.writerow([r['observation_id'],i,t,r['diagnostic_elapsed_s'],a,status,ms,counter.stage,counter.completed,*coords])
                if count%100==0: print(f'  {count}/{len(selected)}',flush=True)
    finally: cap.release()
    if count!=len(selected): raise RuntimeError('Video/map mismatch')
    return dict(video=video.name,model=model.stem,resolution=f'{resolution[0]}x{resolution[1]}',observations=count,valid=len(angles),tracking_pct=100*len(angles)/count,max_angle=max(angles,default=None),mean_inference_ms=statistics.mean(lat),p95_inference_ms=sorted(lat)[math.ceil(.95*count)-1],attempts=counter.attempts,completed=counter.completed,incomplete=counter.incomplete,aborted=counter.aborted,unfinished=int(counter.stage in ('EXTENDING','EXTENDED')),detail_csv=path.name)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--videos',nargs='+',required=True); p.add_argument('--models',nargs='+',choices=['lite','full','heavy'],default=['lite','full']); p.add_argument('--model-dir',type=Path,default=Path('.')); p.add_argument('--leg',choices=['RIGHT','LEFT'],default='RIGHT'); p.add_argument('--resolutions',nargs='+',choices=['320x240','480x360','640x480'],default=['320x240','480x360','640x480']); args=p.parse_args()
    models=[args.model_dir/f'pose_landmarker_{m}.task' for m in args.models]; videos=[Path(v) for v in args.videos]
    for path in models+videos+[v.with_name(v.stem+'_frames.csv') for v in videos]:
        if not path.is_file(): p.error(f'Missing file: {path}')
    out=Path('OfflineBenchmark')/datetime.now().strftime('%Y%m%d_%H%M%S'); out.mkdir(parents=True,exist_ok=False)
    summary=out/'benchmark_summary.csv'; writer=None
    with summary.open('w',newline='') as f:
        for video in videos:
            for model in models:
                for res in args.resolutions:
                    print(f'\n{video.name} | {model.stem} | {res}',flush=True)
                    row=run(video,model,tuple(map(int,res.split('x'))),out,args.leg)
                    if writer is None: writer=csv.DictWriter(f,fieldnames=list(row)); writer.writeheader()
                    writer.writerow(row); f.flush(); print(row,flush=True)
    print('Summary:',summary)
if __name__=='__main__': main()
