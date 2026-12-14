import argparse,csv,statistics
from pathlib import Path
from functools import lru_cache

def read(p):
    with open(p,newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def iou(a,b):
    return max(0,min(a[1],b[1])-max(a[0],b[0]))/(max(a[1],b[1])-min(a[0],b[0]))
def match(a,b,threshold):
    @lru_cache(None)
    def solve(i,j):
        if i==len(a) or j==len(b):return (0,0,())
        options=[solve(i+1,j),solve(i,j+1)]
        v=iou(a[i],b[j])
        if v>=threshold:
            n,s,p=solve(i+1,j+1);options.append((n+1,s+v,((i,j),)+p))
        return max(options,key=lambda x:x[:2])
    return solve(0,0)[2]
def main():
    p=argparse.ArgumentParser();p.add_argument('--annotations',default='Annotations/IA-PILOT-01.csv');p.add_argument('--diagnostic',default='knee_diagnostic_profile_v45d_20261207_160428.csv');p.add_argument('--summary',default='knee_session_summary_profile_v45d_20261207_160428.csv');p.add_argument('--output',default='IA4BFinal');args=p.parse_args()
    m=read(args.annotations);d=read(args.diagnostic);s=read(args.summary)[0];fps=float(s['video_fps']);ts=[float(r['time_seconds']) for r in d];assert int(s['video_dropped_inputs'])==0
    targets=[round((t-ts[0])*fps) for t in ts];assert all(y>x for x,y in zip(targets,targets[1:]));assert targets[-1]+1==int(s['video_frames'])
    mapping=[]
    for i,t in enumerate(targets):mapping.extend([ts[i]]*((targets[i+1] if i+1<len(ts) else t+1)-t))
    assert all(r['label']=='COMPLETE' for r in m),'Pilot only: other labels need explicit handling'
    aligned=[tuple(mapping[int(r[k+'_frame'])] for k in ('start','peak','end')) for r in m];a=[(x[0],x[2]) for x in aligned];b=[];start=end=None
    for r,t in zip(d,ts):
        ev=r['events'].split(';')
        if 'PENDING_START' in ev:start=t
        if 'PENDING_COMPLETE' in ev:end=t
        if 'REPETITION_COMPLETED' in ev:
            assert start is not None and end is not None
            assert abs(end-start-float(r['rep_duration_seconds']))<=.002
            b.append((start,end));start=end=None
    assert len(b)==int(s['completed_repetitions_all_resets'])
    for intervals in (a,b):assert all(x<y for x,y in intervals) and all(x[1]<=y[0] for x,y in zip(intervals,intervals[1:]))
    out=Path(args.output);out.mkdir(exist_ok=True);rows=[]
    for threshold in (.3,.5,.7):
        pairs=match(a,b,threshold);tp=len(pairs);fp=len(b)-tp;fn=len(a)-tp
        print(f'tIoU={threshold:.2f} TP={tp} FP={fp} FN={fn} F1={2*tp/(len(a)+len(b)):.4f}')
        if threshold==.5:
            for i,j in pairs:
                x,y=a[i];u,v=b[j];row=dict(manual_id=m[i]['repetition_id'],automatic_id=j+1,manual_start=x,manual_peak=aligned[i][1],manual_end=y,auto_start=u,auto_end=v,tiou=round(iou(a[i],b[j]),6),start_delta=round(u-x,3),end_delta=round(v-y,3),duration_delta=round((v-u)-(y-x),3));rows.append(row);print(row)
    if rows:
        with open(out/'matches.csv','w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        for k in ('tiou','start_delta','end_delta','duration_delta'):print(k,statistics.mean(r[k] for r in rows))
if __name__=='__main__':main()
