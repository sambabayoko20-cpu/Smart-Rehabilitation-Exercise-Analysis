"""Audit paired 2D landmarks and single-joint substitutions, without inference."""
import argparse,csv,math,itertools
from pathlib import Path
import cv2
import numpy as np
J=('hip','knee','ankle'); TAGS=('640x480','480x360','320x240')
def read(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def write(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def angle(p):
    u=p[0]-p[1];v=p[2]-p[1];d=np.linalg.norm(u)*np.linalg.norm(v)
    if d==0:raise ValueError('Coincident landmarks')
    return float(np.degrees(np.arccos(np.clip(np.dot(u,v)/d,-1,1))))
def points(r,scale):return np.array([[float(r[j+'_x']),float(r[j+'_y'])] for j in J])*scale
def main():
    p=argparse.ArgumentParser();p.add_argument('video',type=Path);p.add_argument('--benchmark',type=Path);p.add_argument('--manual',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    b=a.benchmark or Path('Benchmarks')/a.video.stem;m=a.manual or Path('ManualValidation')/a.video.stem;o=a.output or Path('LandmarkAudit')/a.video.stem;o.mkdir(parents=True,exist_ok=True)
    selected={int(r['frame_index']):r for r in read(m/'selected_frames.csv')};ann={int(r['frame_index']):r for r in read(m/'manual_annotations.csv') if r['status']=='annotated'};stamps=read(a.video.with_suffix('.csv'))
    raw={t:{int(r['frame_index']):r for r in read(b/f'raw_{t}.csv')} for t in TAGS};frames={};cap=cv2.VideoCapture(str(a.video));i=0
    while True:
        ok,im=cap.read()
        if not ok:break
        if i in ann:frames[i]=im
        i+=1
    cap.release()
    if i!=len(stamps) or set(frames)!=set(ann):raise ValueError('Video/frame mismatch')
    rows=[];audit=[]
    for idx,man in sorted(ann.items()):
        meta=selected[idx];im=frames[idx];h,w=im.shape[:2];mp=points(man,[1,1]);ref=angle(mp)
        if abs(ref-float(man['manual_angle']))>1e-5:raise ValueError('Manual angle mismatch')
        panels=[]
        for t in TAGS:
            r=raw[t][idx];ts=float(stamps[idx]['time_seconds'])
            if max(abs(ts-float(r['time_seconds'])),abs(ts-float(meta['time_seconds'])))>1e-6:raise ValueError('Timestamp mismatch')
            ap=points(r,[w,h]);base=angle(ap)
            if abs(base-float(r['raw_angle']))>1e-5:raise ValueError('Automatic angle mismatch')
            audit.append(dict(resolution=t,frame_index=idx,time_seconds=ts,manual_angle=ref,automatic_angle=base))
            for n in range(4):
                for subset in itertools.combinations(range(3),n):
                    q=ap.copy()
                    for j in subset:q[j]=mp[j]
                    val=angle(q);rows.append(dict(resolution=t,frame_index=idx,phase=meta['phase'],cycle=meta['cycle'],replacement='+'.join(J[j] for j in subset) or 'none',angle=val,manual_angle=ref,signed_error=val-ref,absolute_error=abs(val-ref),improvement=abs(base-ref)-abs(val-ref)))
            panel=im.copy()
            for pts,c in [(ap,(0,0,255)),(mp,(0,220,0))]:
                xy=np.rint(pts).astype(np.int32);cv2.polylines(panel,[xy],False,c,2)
                for j,(x,y) in enumerate(xy):cv2.circle(panel,(x,y),5,c,-1);cv2.putText(panel,J[j][0].upper(),(x+6,y-6),0,.5,c,1)
            panel=cv2.copyMakeBorder(panel,0,55,0,0,cv2.BORDER_CONSTANT,value=(25,25,25));cv2.putText(panel,f'{t} | manual {ref:.1f} | auto {base:.1f}',(10,h+20),0,.6,(255,255,255),1);cv2.putText(panel,f'Frame {idx} | {meta["phase"]} | green manual / red auto',(10,h+43),0,.5,(255,255,255),1);panels.append(panel)
        if not cv2.imwrite(str(o/f'frame_{idx:05d}.jpg'),np.hstack(panels)):raise IOError('Image write failed')
    summary=[]
    for t in TAGS:
        for phase in ('all','flexion','intermediate','peak'):
            for replacement in dict.fromkeys(r['replacement'] for r in rows):
                rr=[r for r in rows if r['resolution']==t and r['replacement']==replacement and (phase=='all' or r['phase']==phase)]
                if rr:summary.append(dict(resolution=t,phase=phase,replacement=replacement,n=len(rr),MAE=np.mean([r['absolute_error'] for r in rr]),bias=np.mean([r['signed_error'] for r in rr]),mean_improvement=np.mean([r['improvement'] for r in rr])))
    write(o/'alignment_audit.csv',audit);write(o/'joint_substitution.csv',rows);write(o/'joint_summary.csv',summary)
    print(f'{len(frames)} overlays; {len(audit)} paired observations; {len(rows)} substitution cases.');print('Results:',o)
if __name__=='__main__':main()
