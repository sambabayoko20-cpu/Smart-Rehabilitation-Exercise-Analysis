"""Paired offline Full resolution benchmark; 3D errors are differences from 2D manual reference, not anatomical accuracy; run beside benchmark_inference_resolution.py."""
import argparse, csv, math, statistics as st, time, hashlib

def angle3(points):
    a,b,c=points
    u=[getattr(a,k)-getattr(b,k) for k in ("x","y","z")]
    v=[getattr(c,k)-getattr(b,k) for k in ("x","y","z")]
    m=math.sqrt(sum(x*x for x in u)*sum(x*x for x in v))
    return math.degrees(math.acos(max(-1,min(1,sum(x*y for x,y in zip(u,v))/m)))) if m>1e-8 and math.isfinite(m) else None

from pathlib import Path
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from benchmark_inference_resolution import angle, evaluate, write_csv

def read(path):
    with path.open(newline='', encoding='utf-8-sig') as f: return list(csv.DictReader(f))

def main():
    p=argparse.ArgumentParser(); p.add_argument('video',type=Path); p.add_argument('--order',nargs=3,default=['640x480','480x360','320x240'],choices=['640x480','480x360','320x240']); a=p.parse_args()
    if len(set(a.order))!=3: p.error('Use each model once')
    stamps=[float(r['time_seconds']) for r in read(a.video.with_suffix('.csv'))]
    if not stamps or stamps[0]>-8 or stamps[-1]<59.5 or any(y<x for x,y in zip(stamps,stamps[1:])): raise ValueError('Invalid timestamps')
    selected=set(); target=-8.0
    for i,t in enumerate(stamps):
        if t>=target and t<60:
            selected.add(i)
            while target<=t: target+=1/6
    measured={i for i in selected if stamps[i]>=0}
    root=Path('ManualValidation')/a.video.stem
    annotations={int(r['frame_index']):r for r in read(root/'manual_annotations.csv') if r['status']=='annotated'}
    phases={int(r['frame_index']):r['phase'] for r in read(root/'selected_frames.csv')}
    if not annotations or not set(annotations)<=measured: raise ValueError('Annotation frames do not match benchmark')
    out=Path('FullResolutionBenchmarks')/a.video.stem/('_'.join(a.order)+'_'+time.strftime('%Y%m%d_%H%M%S')); out.mkdir(parents=True)
    summary=[]; comparisons=[]
    for tag in a.order:
        width,height=map(int,tag.split('x')); path=Path('pose_landmarker_full.task'); digest=hashlib.sha256(path.read_bytes()).hexdigest()
        opts=vision.PoseLandmarkerOptions(base_options=python.BaseOptions(model_asset_path=str(path)),running_mode=vision.RunningMode.VIDEO,num_poses=1)
        cap=cv2.VideoCapture(str(a.video)); rows=[]; i=0; last_ms=-1
        print('Running',tag,flush=True)
        try:
            with vision.PoseLandmarker.create_from_options(opts) as model:
                while True:
                    ok,frame=cap.read()
                    if not ok: break
                    idx=i; i+=1
                    if idx>=len(stamps): raise ValueError('Video longer than CSV')
                    if idx not in selected: continue
                    if frame.shape[:2]!=(480,640): raise ValueError('Expected 640x480')
                    t=stamps[idx]; begin=time.perf_counter(); img=frame if width==640 else cv2.resize(frame,(width,height),interpolation=cv2.INTER_AREA); image=mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)); mid=time.perf_counter()
                    ms=max(last_ms+1,round((t-stamps[0])*1000)); last_ms=ms
                    result=model.detect_for_video(image,ms); end=time.perf_counter()
                    if t<0: continue
                    pts=[result.pose_landmarks[0][j] for j in (24,26,28)] if result.pose_landmarks else []
                    raw=angle(pts) if pts and all(q.visibility is not None and q.visibility>.5 and 0<=q.x<=1 and 0<=q.y<=1 for q in pts) else None
                    world=[result.pose_world_landmarks[0][j] for j in (24,26,28)] if result.pose_world_landmarks else []
                    raw3=angle3(world) if raw is not None and world and all(math.isfinite(getattr(q,k)) for q in world for k in ('x','y','z')) else None
                    row=dict(world_angle=raw3,frame_index=idx,time_seconds=t,raw_angle=raw,preprocess_ms=(mid-begin)*1000,inference_ms=(end-mid)*1000)
                    for k,name in enumerate(('hip','knee','ankle')):
                        for field in ('x','y','visibility'): row[f'{name}_{field}']=getattr(pts[k],field) if pts else None
                        for field in ('x','y','z','visibility'): row[f'{name}_world_{field}']=getattr(world[k],field) if world else None
                    rows.append(row)
                    if idx in annotations:
                        ref=annotations[idx]; manual=float(ref['manual_angle']); c=dict(resolution=tag,world_angle=raw3,world_minus_manual=None if raw3 is None else raw3-manual,frame_index=idx,phase=phases[idx],manual_angle=manual,automatic_angle=raw,error=None if raw is None else raw-manual)
                        for k,name in enumerate(('hip','knee','ankle')):
                            c[name+'_distance_px']=math.hypot(pts[k].x*640-float(ref[name+'_x']),pts[k].y*480-float(ref[name+'_y'])) if pts else None
                        comparisons.append(c)
        finally: cap.release()
        if i!=len(stamps) or {r['frame_index'] for r in rows}!=measured: raise ValueError('Frame mismatch')
        write_csv(out/f'raw_{tag}.csv',rows)
        cs=[c for c in comparisons if c['resolution']==tag]; errors=[c['error'] for c in cs if c['error'] is not None]; lat=[r['inference_ms'] for r in rows]
        for representation in ('2D','3D'):
          source=[dict(r,raw_angle=r['world_angle']) for r in rows] if representation=='3D' else rows
          errs=[c['world_minus_manual'] for c in cs if c['world_minus_manual'] is not None] if representation=='3D' else errors
          for w in (1,3,5):
            reps,trace,events,unfinished=evaluate(source,w)
            write_csv(out/f'trace_{tag}_{representation}_w{w}.csv',trace)
            summary.append(dict(resolution=tag,representation=representation,model_sha256=digest,window=w,frames=len(rows),valid_frames=sum(r['raw_angle'] is not None for r in source),reference_frames=len(cs),paired_valid=len(errs),MAE=st.mean(map(abs,errs)) if errs else None,RMSE=math.sqrt(st.mean(e*e for e in errs)) if errs else None,bias=st.mean(errs) if errs else None,max_error=max(map(abs,errs)) if errs else None,mean_preprocess_ms=st.mean(r["preprocess_ms"] for r in rows),mean_inference_ms=st.mean(lat),median_inference_ms=st.median(lat),p95_inference_ms=sorted(lat)[math.ceil(.95*len(lat))-1],max_inference_ms=max(lat),completed=len(reps),incomplete=events['incomplete'],aborted=events['aborted'],unfinished=unfinished))
        write_csv(out/'summary.csv',summary); write_csv(out/'comparison.csv',comparisons)
        print(summary[-6],flush=True); print(summary[-3],flush=True)
    print('Results:',out)
if __name__=='__main__': main()
