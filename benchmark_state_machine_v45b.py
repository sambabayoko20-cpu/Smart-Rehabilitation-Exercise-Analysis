"""Offline W1 replay using recorded angles and adaptive gap limits (no webcam)."""
import argparse, ast, csv, collections
from pathlib import Path


def load_confirmation(folder):
    tree = ast.parse((folder/'knee_extension_profile_v45b.py').read_text(encoding='utf-8-sig'))
    names = {'TransitionConfirmation','transition_candidate'}
    constants = {'FLEXION_THRESHOLD','EXTENSION_THRESHOLD','EXTENSION_START_THRESHOLD','CONFIRMATION_FRAMES'}
    nodes = [n for n in tree.body if (isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names) or (isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in constants for t in n.targets))]
    ns = {}; exec(compile(ast.Module(body=nodes,type_ignores=[]),'v45b transitions','exec'),ns)
    return ns['TransitionConfirmation'],ns['transition_candidate']


def replay(rows, new, cls, candidate):
    state='WAITING_FOR_FLEXION'; confirm=cls(); prev=last=None; lost=reported=False; start=None; counts=collections.Counter(); trace=[]; durations=[]
    for r in rows:
        t=float(r['time_seconds']); a=float(r['raw_angle']) if r['raw_angle'] else None; limit=float(r['adaptive_gap_limit_seconds']); events=[]; duration=None
        if prev is not None and t-prev>limit: confirm.reset()
        prev=t
        if a is None:
            confirm.reset()
            if not lost: lost=True; reported=False
        else: lost=False
        if last is not None and t-last>limit and not reported:
            if state in ('EXTENDING','EXTENDED'): events.append('REPETITION_ABORTED')
            state='WAITING_FOR_FLEXION'; confirm.reset(); start=None; reported=True
        if a is not None: last=t
        key=candidate(state,a) if new else (None if a is None else 'FLEXION' if state=='WAITING_FOR_FLEXION' and a<=115 else 'START' if state=='FLEXED' and a>115 else 'REACHED' if state=='EXTENDING' and a>=165 else 'INCOMPLETE' if state=='EXTENDING' and a<=115 else 'COMPLETE' if state=='EXTENDED' and a<=115 else None)
        samples=confirm.update(key,t,a) if new else ([(t,a)] if key else None)
        if samples:
            if key=='FLEXION': state='FLEXED'; events.append('FLEXION_DETECTED')
            elif key=='START':
                state='EXTENDING'; start=samples[0][0]; events.append('EXTENSION_STARTED')
                if new and all(x>=165 for _,x in samples): state='EXTENDED'; events.append('EXTENSION_REACHED')
                elif new and a>=165: confirm.update('REACHED',t,a)
            elif key=='REACHED': state='EXTENDED'; events.append('EXTENSION_REACHED')
            elif key=='INCOMPLETE': state='FLEXED'; start=None; events.append('EXTENSION_NOT_REACHED')
            elif key=='COMPLETE':
                duration=samples[0][0]-start; durations.append(duration); state='FLEXED'; start=None; events.append('REPETITION_COMPLETED')
        counts.update(events); trace.append(dict(time_seconds=t,angle=a,stage=state,events=';'.join(events),duration_seconds=duration))
    counts['ATTEMPT_UNFINISHED_AT_STOP']=int(state in ('EXTENDING','EXTENDED'))
    return counts,trace,durations


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--folder',type=Path,default=Path(__file__).resolve().parent); p.add_argument('--output',type=Path,default=Path('StateMachineBenchmark')); args=p.parse_args(); cls,candidate=load_confirmation(args.folder); args.output.mkdir(parents=True,exist_ok=True)
    keys=['EXTENSION_STARTED','REPETITION_COMPLETED','EXTENSION_NOT_REACHED','REPETITION_ABORTED','ATTEMPT_UNFINISHED_AT_STOP']; summary=[]
    for label,stamp,physical in [('T1','20261206_052612',10),('T2','20261206_183343',10),('T3','20261206_185229',10),('T4','20261206_191440',None),('T4-B','20261207_004839',6)]:
        path=args.folder/f'knee_diagnostic_profile_v44_{stamp}.csv'
        with path.open(newline='',encoding='utf-8-sig') as f: allrows=list(csv.DictReader(f))
        rows=[r for r in allrows if r['adaptive_gap_limit_seconds']]; recorded=collections.Counter(e for r in allrows for e in r['events'].split(';') if e)
        if any(r['raw_angle']!=r['smoothed_angle'] for r in rows): raise ValueError(f'{label}: W1 required')
        for version in ('V4.4','V4.5-B'):
            counts,trace,durations=replay(rows,version=='V4.5-B',cls,candidate)
            mismatch=sum(r['stage']!=s['stage'] for r,s in zip(rows,trace)) if version=='V4.4' else None
            match=all(counts[k]==recorded[k] for k in keys) and mismatch==0 if version=='V4.4' else None
            result=dict(test=label,version=version,observations=len(rows),self_reported_reps=physical,**{k:counts[k] for k in keys},mean_duration=round(sum(durations)/len(durations),3) if durations else None,baseline_match=match,baseline_stage_mismatches=mismatch)
            summary.append(result); print(result)
            with (args.output/f'{label}_{version}_trace.csv').open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=trace[0]); w.writeheader(); w.writerows(trace)
    with (args.output/'summary.csv').open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=summary[0]); w.writeheader(); w.writerows(summary)

if __name__=='__main__': main()
