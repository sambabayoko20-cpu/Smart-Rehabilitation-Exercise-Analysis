"""Blinded 2D annotation of paired benchmark frames. No MediaPipe needed."""
import argparse,csv,math,random,statistics
from pathlib import Path
import cv2

def read(p):
    with p.open(newline='') as f: return list(csv.DictReader(f))
def write(p,rows):
    if not rows:return
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def angle(p):
    h,k,a=p; u=[h[i]-k[i] for i in (0,1)];v=[a[i]-k[i] for i in (0,1)]
    d=math.hypot(*u)*math.hypot(*v)
    if d==0: raise ValueError('Coincident points')
    return math.degrees(math.acos(max(-1,min(1,sum(x*y for x,y in zip(u,v))/d))))
def main():
    p=argparse.ArgumentParser();p.add_argument('video',type=Path);p.add_argument('--benchmark',type=Path);p.add_argument('--prepare-only',action='store_true');a=p.parse_args()
    b=a.benchmark or Path('Benchmarks')/a.video.stem
    tags=['640x480','480x360','320x240']; data={t:{int(r['frame_index']):r for r in read(b/f'raw_{t}.csv')} for t in tags}
    base=data[tags[0]]; stamps=read(a.video.with_suffix('.csv'))
    for t in tags:
        if list(data[t])!=list(base):raise ValueError('Frame indices differ')
        for i,r in data[t].items():
            if abs(float(r['time_seconds'])-float(stamps[i]['time_seconds']))>1e-6:raise ValueError('Timestamp mismatch')
    out=Path('ManualValidation')/a.video.stem;out.mkdir(parents=True,exist_ok=True)
    manifest=out/'selected_frames.csv'; annotations=out/'manual_annotations.csv'
    if not manifest.exists():
        # One peak, preceding intermediate and preceding flexion per detected native cycle.
        trace=read(b/'trace_640x480_w1.csv');cycles=[];start=None;previous_end=0
        for j,r in enumerate(trace):
            if 'STARTED' in r['event']:start=j
            if start is not None and ('INCOMPLETE' in r['event'] or 'COMPLETED' in r['event']):
                peak=max(range(start,j+1),key=lambda k:float(trace[k]['raw_angle'] or -1))
                flex=min(range(previous_end,start+1),key=lambda k:float(trace[k]['raw_angle'] or 999))
                mid=min(range(start,peak+1),key=lambda k:abs(float(trace[k]['raw_angle'] or -999)-130))
                cycles.append((flex,mid,peak));previous_end=j;start=None
        if len(cycles)!=10:raise ValueError(f'Expected 10 detected cycles, found {len(cycles)}')
        rows=[dict(frame_index=trace[k]['frame_index'],time_seconds=trace[k]['time_seconds'],cycle=c,phase=phase) for c,ks in enumerate(cycles,1) for phase,k in zip(('flexion','intermediate','peak'),ks)]
        if len({r['frame_index'] for r in rows})!=30:raise ValueError('Duplicate selected frames')
        random.Random(42).shuffle(rows);write(manifest,rows)
    selected=read(manifest); wanted={int(r['frame_index']) for r in selected};frames={};cap=cv2.VideoCapture(str(a.video));i=0
    while True:
        ok,im=cap.read()
        if not ok:break
        if i in wanted:frames[i]=im.copy()
        i+=1
    cap.release()
    if i!=len(stamps) or set(frames)!=wanted or any(im.shape[:2]!=(480,640) for im in frames.values()):raise ValueError('Video/frame mismatch')
    print(f'{len(frames)} frames ready; {i} video frames verified.')
    if a.prepare_only:return
    done=read(annotations) if annotations.exists() else []; completed={int(r['frame_index']) for r in done}
    name='Manual validation';points=[]
    def click(event,x,y,flags,param):
        if event==cv2.EVENT_LBUTTONDOWN and len(points)<3 and 0<=x<960 and 0<=y<720:points.append((x/1.5,y/1.5))
    cv2.namedWindow(name,cv2.WINDOW_AUTOSIZE);cv2.setMouseCallback(name,click)
    try:
        for n,r in enumerate(selected,1):
            idx=int(r['frame_index'])
            if idx in completed:continue
            points.clear()
            while True:
                im=cv2.resize(frames[idx],(960,720));im=cv2.copyMakeBorder(im,0,75,0,0,cv2.BORDER_CONSTANT,value=(20,20,20))
                for j,(x,y) in enumerate(points):
                    xy=(round(x*1.5),round(y*1.5));cv2.circle(im,xy,5,(0,255,255),-1);cv2.putText(im,str(j+1),xy,0,.7,(0,255,255),2)
                nextpoint=['HIP','KNEE','ANKLE','ENTER to save'][len(points)]
                cv2.putText(im,f'{n}/30 | RIGHT leg | {nextpoint}',(10,745),0,.7,(255,255,255),2)
                cv2.putText(im,'U undo | R reset | X unidentifiable | Q save and quit',(10,777),0,.6,(255,255,255),1)
                cv2.imshow(name,im);key=cv2.waitKey(30)&255
                if key==ord('q') or cv2.getWindowProperty(name,cv2.WND_PROP_VISIBLE)<1:return
                if key==ord('u') and points:points.pop()
                if key==ord('r'):points.clear()
                if key==ord('x') or (key in (10,13) and len(points)==3):
                    row=dict(frame_index=idx,status='unidentifiable' if key==ord('x') else 'annotated',manual_angle='')
                    if key!=ord('x'):
                        try:row['manual_angle']=angle(points)
                        except ValueError:continue
                    for j,joint in enumerate(('hip','knee','ankle')):
                        for k,axis in enumerate(('x','y')):row[f'{joint}_{axis}']=points[j][k] if key!=ord('x') else ''
                    done.append(row);write(annotations,done);break
    finally:cv2.destroyAllWindows()
    comparisons=[];summary=[];meta={int(r['frame_index']):r for r in selected}
    for tag in tags:
        errors=[]
        for r in done:
            if r['status']!='annotated':continue
            idx=int(r['frame_index']);auto=data[tag][idx];manual=float(r['manual_angle']);err=float(auto['raw_angle'])-manual;errors.append(err)
            row=dict(resolution=tag,**meta[idx],manual_angle=manual,automatic_angle=auto['raw_angle'],signed_error=err,absolute_error=abs(err))
            for joint in ('hip','knee','ankle'):
                row[joint+'_distance_px']=math.hypot(float(auto[joint+'_x'])*640-float(r[joint+'_x']),float(auto[joint+'_y'])*480-float(r[joint+'_y']))
            comparisons.append(row)
        if errors:summary.append(dict(resolution=tag,annotated=len(errors),excluded=30-len(errors),MAE=statistics.mean(map(abs,errors)),RMSE=math.sqrt(statistics.mean(e*e for e in errors)),bias=statistics.mean(errors),max_error=max(map(abs,errors))))
    write(out/'comparison.csv',comparisons);write(out/'summary.csv',summary)
    for r in summary:print(r)
    print('Results:',out)
if __name__=='__main__':main()
