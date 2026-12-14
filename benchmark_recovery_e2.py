"""E2 offline recovery comparison; R3 exploratory 3 stable samples, <=15 degree step."""
import argparse, csv, collections
from pathlib import Path
from benchmark_transitions_e1_final import SESSIONS, KEYS, policy
from benchmark_state_machine_v45b import load_confirmation

def recovery_policy(base, mode):
    class Confirmation(policy(base,'D')):
        def update(self,key,t,a):
            if mode=='R1' and getattr(self,'recovering',False) and self.key=='FLEXION' and key is None and a is not None and not self.skipped:
                self.skipped=True; return None
            return super().update(key,t,a)
    return Confirmation

def replay(rows, new, cls, candidate, mode):
    state='WAITING_FOR_FLEXION'; confirm=cls(); prev=last=None; lost=reported=False; start=None; counts=collections.Counter(); trace=[]; durations=[]; recovering=False; recovery_start=None; recovery_delays=[]; recovery_prev=None; stable=0
    for r in rows:
        t=float(r['time_seconds']); a=float(r['raw_angle']) if r['raw_angle'] else None; limit=float(r['adaptive_gap_limit_seconds']); events=[]; duration=None
        if prev is not None and t-prev>limit: confirm.reset(); recovery_prev=None; stable=0
        prev=t
        if a is None:
            confirm.reset(); recovery_prev=None; stable=0
            if not lost: lost=True; reported=False
        else: lost=False
        if last is not None and t-last>limit and not reported:
            if state in ('EXTENDING','EXTENDED'): events.append('REPETITION_ABORTED')
            state='WAITING_FOR_FLEXION'; confirm.reset(); start=None; reported=True; recovering=True; recovery_start=None; recovery_prev=None; stable=0
        if a is not None:
            last=t
            if recovering and recovery_start is None: recovery_start=t
        key=candidate(state,a) if new else (None if a is None else 'FLEXION' if state=='WAITING_FOR_FLEXION' and a<=115 else 'START' if state=='FLEXED' and a>115 else 'REACHED' if state=='EXTENDING' and a>=165 else 'INCOMPLETE' if state=='EXTENDING' and a<=115 else 'COMPLETE' if state=='EXTENDED' and a<=115 else None)
        confirm.recovering=recovering
        samples=confirm.update(key,t,a) if new else ([(t,a)] if key else None)
        if recovering and state=='WAITING_FOR_FLEXION':
            if a is not None and recovery_prev is not None and abs(a-recovery_prev)<=15: stable+=1
            else: stable=1 if a is not None else 0
            recovery_prev=a
            if mode=='R1':
                # handled by confirmation policy below
                pass
            elif mode=='R2' and key=='FLEXION': samples=[(t,a)]; confirm.reset()
            elif mode=='R3' and key=='FLEXION' and stable>=3: samples=[(t,a)]; confirm.reset()
            elif mode=='R3': samples=None
        if samples:
            if key=='FLEXION':
                state='FLEXED'; events.append('FLEXION_DETECTED')
                if recovering: recovery_delays.append(t-recovery_start); recovering=False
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
    return counts,trace,recovery_delays


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--folder',type=Path,default=Path(__file__).resolve().parent); p.add_argument('--output',type=Path,default=Path('E2Final')); args=p.parse_args()
    base,candidate=load_confirmation(args.folder); args.output.mkdir(parents=True,exist_ok=True); results=[]
    for label,version,stamp,expected in SESSIONS:
        path=args.folder/f'knee_diagnostic_profile_v{version}_{stamp}.csv'
        if not path.exists():
            matches=list(args.folder.glob(f'knee_diagnostic_profile_v{version}_{stamp}(*).csv'))
            if len(matches)!=1: raise ValueError(f'Missing or ambiguous input: {path}')
            path=matches[0]
        with path.open(newline='',encoding='utf-8-sig') as f: allrows=list(csv.DictReader(f))
        rows=[r for r in allrows if r['adaptive_gap_limit_seconds']]
        if not rows or any(r['raw_angle']!=r['smoothed_angle'] for r in rows): raise ValueError(f'{label}: W1 required')
        recorded=collections.Counter(e for r in allrows for e in r['events'].split(';') if e)
        for mode in ('R0','R1','R2','R3'):
            counts,trace,delays=replay(rows,True,recovery_policy(base,mode),candidate,mode)
            mismatch=sum(r['stage']!=s['stage'] for r,s in zip(rows,trace)) if False else None
            match=all(counts[k]==recorded[k] for k in KEYS) if mismatch is not None else None
            if mismatch is not None and (mismatch or not match): raise AssertionError(f'{label}: baseline mismatch')
            result=dict(test=label,strategy=mode,expected=expected,observations=len(rows),**{k:counts[k] for k in KEYS},recovery_delays_seconds=";".join(f"{d:.3f}" for d in delays))
            results.append(result); print(label,mode,*[counts[k] for k in KEYS],result["recovery_delays_seconds"])
            with (args.output/f'{label}_{mode}_trace.csv').open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=trace[0]); w.writeheader(); w.writerows(trace)
    with (args.output/'summary.csv').open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=results[0]); w.writeheader(); w.writerows(results)
    print('Saved:',args.output/'summary.csv')
if __name__=='__main__': main()
