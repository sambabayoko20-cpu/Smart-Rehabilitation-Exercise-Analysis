"""Explicit RAW mapping; historical matching remains unchanged. Requires IA5A module."""
import argparse, math, statistics
from pathlib import Path
import benchmark_matching_ia5a as base


def raw(entry, clock):
    d=base.read(entry['diagnostic']); s=base.read(entry['summary'])[0]
    m=base.read(entry['frame_mapping']); fps=float(s['video_fps'])
    ts=[float(r['time_seconds']) for r in d]
    check=base.require
    check(s['raw_status']=='SAVED' and int(s['raw_dropped'])==0 and int(s['raw_accepted'])==len(d),'RAW recording incomplete')
    check(fps>0 and len(m)==int(s['raw_frames']) and bool(m),'Frame count mismatch')
    check(all(math.isfinite(t) for t in ts) and all(a<b for a,b in zip(ts,ts[1:])),'Invalid diagnostic clock')
    captures={}; mapping=[]; prev=0
    for i,r in enumerate(m):
        o=int(r['observation_id']); c=float(r['capture_elapsed_s']); t=float(r['diagnostic_elapsed_s'])
        check(int(r['video_frame_index'])==i and abs(float(r['video_time_s'])-i/fps)<1e-7,'Invalid video index/time')
        check(1<=o<=len(ts) and o in (prev,prev+1),'Missing or unordered observation')
        check(int(r['is_duplicate'])==int(o==prev),'Invalid duplicate flag')
        check(math.isfinite(c) and c<=t and abs(t-ts[o-1])<=.000501,'Invalid source timestamp')
        check(o not in captures or captures[o]==c,'Inconsistent duplicate capture time')
        captures[o]=c; prev=o; mapping.append(c if clock=='capture' else t)
    check(prev==len(ts) and all(captures[i]<captures[i+1] for i in range(1,prev)),'Incomplete or nonmonotonic capture clock')
    # Keep automatic event boundaries on diagnostic clock, or translate their source observations to capture clock.
    b=[]; start=end=None
    for i,r in enumerate(d,1):
        ev=r['events'].split(';')
        if 'PENDING_START' in ev:start=i
        if 'PENDING_COMPLETE' in ev:end=i
        if 'REPETITION_COMPLETED' in ev:
            check(start is not None and end is not None and abs(ts[end-1]-ts[start-1]-float(r['rep_duration_seconds']))<=.002,'Automatic duration mismatch')
            b.append(tuple(captures[j] if clock=='capture' else ts[j-1] for j in (start,end)));start=end=None
    check(len(b)==int(s['completed_repetitions_all_resets']),'Automatic count mismatch')
    return mapping,b,fps


def run(entry,clock):
    m=base.read(entry['annotations']); check=base.require
    check(bool(m),'Empty annotations')
    if m[0]['source_type']=='historical_overlay':
        check(not entry.get('frame_mapping'),'Unexpected historical mapping'); return base.run(entry)
    check(m[0]['source_type']=='raw' and bool(entry.get('frame_mapping')),'RAW requires explicit mapping')
    mapping,b,fps=raw(entry,clock)
    check(len({(r['session_id'],r['annotator_id'],r['source_type']) for r in m})==1,'Mixed annotation identities')
    a=[]; ids=set()
    for r in m:
        rid=r['repetition_id']; label=r['label'];check(rid not in ids,'Duplicate manual ID');ids.add(rid)
        check(label in {'COMPLETE','INCOMPLETE','INTERRUPTED','NON_REPETITION','UNOBSERVABLE'},'Unknown label')
        frames=[int(r[k+'_frame']) for k in ('start','peak','end')]
        check(0<=frames[0]<frames[1]<frames[2]<len(mapping),'Invalid frame interval')
        check(all(abs(float(r[k+'_time_s'])-f/fps)<.000002 for k,f in zip(('start','peak','end'),frames)),'Frame/time mismatch')
        x,p,y=[mapping[f] for f in frames];check(x<=p<=y and x<y,'Collapsed interval');a.append((x,y,label,rid,p))
    a.sort();check(all(x[1]<=y[0] for x,y in zip(a,a[1:])),'Overlapping annotations')
    check(all(x<y for x,y in b) and all(x[1]<=y[0] for x,y in zip(b,b[1:])),'Invalid automatic intervals')
    return m[0]['session_id'],a,b


def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--output',default='IA5E6Final');p.add_argument('--clock',choices=['capture','diagnostic'],default='diagnostic');p.add_argument('--check-mapping',action='store_true');args=p.parse_args()
    metrics=[];details=[];seen=set()
    for e in base.read(args.manifest):
        if args.check_mapping:
            m,b,f=raw(e,args.clock);print(f'MAPPING PASS: {len(m)} frames, {len(b)} automatic repetitions, {f:g} FPS');continue
        sid,a,b=run(e,args.clock);base.require(sid not in seen,'Duplicate session');seen.add(sid)
        clock=args.clock if e.get('frame_mapping') else 'historical_diagnostic'
        for t in (.3,.5,.7):
            m,r=base.evaluate(a,b,t);metrics.append(dict(session=sid,threshold=t,clock=clock,**m));details.extend(dict(session=sid,threshold=t,clock=clock,**x) for x in r);print(sid,t,m)
    if args.check_mapping:return
    base.require(bool(metrics),'Empty manifest');out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    base.write(out/'metrics.csv',metrics,list(metrics[0]));base.write(out/'matches.csv',details,['session','threshold','clock','status','manual_id','automatic_id','manual_start','manual_peak','manual_end','auto_start','auto_end','tiou','start_delta','end_delta','duration_delta'])
if __name__=='__main__':main()
