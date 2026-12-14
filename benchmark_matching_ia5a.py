"""Historical pilot evaluation. Manifest columns: annotations,diagnostic,summary."""
import argparse,csv,statistics,math
from pathlib import Path
from functools import lru_cache

def read(p):
    with open(p,newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def require(ok,msg):
    if not ok:raise ValueError(msg)
def iou(a,b):
    return max(0,min(a[1],b[1])-max(a[0],b[0]))/(max(a[1],b[1])-min(a[0],b[0]))
def match(a,b,threshold):
    @lru_cache(None)
    def solve(i,j):
        if i==len(a) or j==len(b):return 0,0,()
        options=[solve(i+1,j),solve(i,j+1)]
        v=iou(a[i],b[j])
        if v>=threshold:
            n,s,p=solve(i+1,j+1);options.append((n+1,s+v,((i,j),)+p))
        return max(options,key=lambda x:x[:2])
    return solve(0,0)[2]
def extract(d,s):
    fps=float(s['video_fps']);ts=[float(r['time_seconds']) for r in d]
    require(ts and fps>0 and int(s['video_dropped_inputs'])==0,'Unsupported video timing or dropped inputs')
    targets=[round((t-ts[0])*fps) for t in ts]
    require(all(y>x for x,y in zip(targets,targets[1:])) and targets[-1]+1==int(s['video_frames']),'Video reconstruction mismatch')
    mapping=[]
    for i,t in enumerate(targets):mapping.extend([ts[i]]*((targets[i+1] if i+1<len(ts) else t+1)-t))
    b=[];start=end=None
    for r,t in zip(d,ts):
        ev=r['events'].split(';')
        if 'PENDING_START' in ev:start=t
        if 'PENDING_COMPLETE' in ev:end=t
        if 'REPETITION_COMPLETED' in ev:
            require(start is not None and end is not None and abs(end-start-float(r['rep_duration_seconds']))<=.002,'Automatic duration mismatch')
            b.append((start,end));start=end=None
    require(len(b)==int(s['completed_repetitions_all_resets']),'Automatic count mismatch')
    return mapping,b,fps

def evaluate(a,b,threshold):
    complete=[r for r in a if r[2]=='COMPLETE'];unknown=[r for r in a if r[2]=='UNOBSERVABLE']
    pairs=match(complete,b,threshold);mi={i for i,j in pairs};mj={j for i,j in pairs}
    uncertain={j for j,x in enumerate(b) if j not in mj and any(iou(x,u)>=threshold for u in unknown)}
    tp=len(pairs);fp=len(b)-tp-len(uncertain);fn=len(complete)-tp
    div=lambda n,d:n/d if d else None
    metrics=dict(tp=tp,fp=fp,fn=fn,indeterminate=len(uncertain),unobservable_annotations=len(unknown),manual_complete=len(complete),automatic_complete=len(b),count_error=abs(len(b)-len(complete)) if not unknown else None,precision=div(tp,tp+fp),recall=div(tp,tp+fn),f1=div(2*tp,2*tp+fp+fn),mean_tiou=statistics.mean(iou(complete[i],b[j]) for i,j in pairs) if pairs else None)
    rows=[]
    for i,j in pairs:
        x,y,_,rid,p=complete[i];u,v=b[j];rows.append(dict(status='TP',manual_id=rid,automatic_id=j+1,manual_start=x,manual_peak=p,manual_end=y,auto_start=u,auto_end=v,tiou=iou((x,y),(u,v)),start_delta=u-x,end_delta=v-y,duration_delta=(v-u)-(y-x)))
    for i,r in enumerate(complete):
        if i not in mi:rows.append(dict(status='FN',manual_id=r[3],manual_start=r[0],manual_peak=r[4],manual_end=r[1]))
    for j,(u,v) in enumerate(b):
        if j not in mj:rows.append(dict(status='INDETERMINATE' if j in uncertain else 'FP',automatic_id=j+1,auto_start=u,auto_end=v))
    return metrics,rows

def run(entry):
    m=read(entry['annotations']);d=read(entry['diagnostic']);s=read(entry['summary'])[0];mapping,b,fps=extract(d,s)
    require(bool(m),'Empty annotations: cannot establish reference')
    require(len({(r['session_id'],r['annotator_id'],r['source_type']) for r in m})==1,'Mixed annotation identities')
    require(m[0]['source_type']=='historical_overlay','This tool supports historical overlay timing only')
    a=[];ids=set()
    for r in m:
        label=r['label'];rid=r['repetition_id'];require(rid not in ids,'Duplicate manual ID');ids.add(rid)
        require(label in {'COMPLETE','INCOMPLETE','INTERRUPTED','NON_REPETITION','UNOBSERVABLE'},'Unknown label')
        frames=[int(r[k+'_frame']) for k in ('start','peak','end')]
        require(0<=frames[0]<frames[1]<frames[2]<len(mapping),'Invalid frame interval')
        require(all(abs(float(r[k+'_time_s'])-f/fps)<.000002 for k,f in zip(('start','peak','end'),frames)),'Frame/time mismatch')
        x,p,y=[mapping[f] for f in frames];require(x<=p<=y and x<y,'Collapsed interval after alignment');a.append((x,y,label,rid,p))
    a.sort();require(all(x[1]<=y[0] for x,y in zip(a,a[1:])),'Overlapping annotations')
    require(all(x<y for x,y in b) and all(x[1]<=y[0] for x,y in zip(b,b[1:])),'Invalid automatic intervals')
    return m[0]['session_id'],a,b

def write(p,rows,fields):
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--output',default='IA5AFinal');args=p.parse_args();metrics=[];details=[];seen=set()
    for entry in read(args.manifest):
        sid,a,b=run(entry);require(sid not in seen,'Duplicate session');seen.add(sid)
        for t in (.3,.5,.7):
            m,r=evaluate(a,b,t);metrics.append(dict(session=sid,threshold=t,**m));details.extend(dict(session=sid,threshold=t,**x) for x in r);print(sid,t,m)
    require(bool(metrics),'Empty manifest');out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    write(out/'metrics.csv',metrics,list(metrics[0]));write(out/'matches.csv',details,['session','threshold','status','manual_id','automatic_id','manual_start','manual_peak','manual_end','auto_start','auto_end','tiou','start_delta','end_delta','duration_delta'])
if __name__=='__main__':main()
