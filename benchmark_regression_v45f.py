"""Replay production V4.5-F confirmation class with recorded W1 inputs.
This checks transition logic, not the live webcam or full main loop.
"""
import ast, csv, collections
from pathlib import Path
from benchmark_transitions_e1_final import SESSIONS, KEYS

root=Path(__file__).resolve().parent
source=root/'knee_extension_profile_v45f.py'
tree=ast.parse(source.read_text(encoding='utf-8-sig'))
constants={'FLEXION_THRESHOLD','EXTENSION_THRESHOLD','EXTENSION_START_THRESHOLD','CONFIRMATION_FRAMES'}
nodes=[n for n in tree.body if (isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in {'TransitionConfirmation','transition_candidate'}) or (isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in constants for t in n.targets))]
ns={}; exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),ns)

def replay(rows):
    c=ns['TransitionConfirmation'](); candidate=ns['transition_candidate']; state='WAITING_FOR_FLEXION'; prev=last=None; lost=reported=False; counts=collections.Counter(); trace=[]
    for r in rows:
        t=float(r['time_seconds']); a=float(r['raw_angle']) if r['raw_angle'] else None; limit=float(r['adaptive_gap_limit_seconds']); events=[]
        if prev is not None and t-prev>limit: c.reset()
        prev=t
        if a is None:
            c.reset()
            if not lost: lost=True; reported=False
        else: lost=False
        if last is not None and t-last>limit and not reported:
            if state in ('EXTENDING','EXTENDED'): events.append('REPETITION_ABORTED')
            state='WAITING_FOR_FLEXION'; c.reset(); c.recovering=True; reported=True
        if a is not None: last=t
        key=candidate(state,a); samples=c.update(key,t,a)
        if samples:
            if key=='FLEXION': state='FLEXED'; events.append('FLEXION_DETECTED')
            elif key=='START':
                state='EXTENDING'; events.append('EXTENSION_STARTED')
                if all(x>=ns['EXTENSION_THRESHOLD'] for _,x in samples): state='EXTENDED'; events.append('EXTENSION_REACHED')
                elif a>=ns['EXTENSION_THRESHOLD']: c.update('REACHED',t,a)
            elif key=='REACHED': state='EXTENDED'; events.append('EXTENSION_REACHED')
            elif key=='INCOMPLETE': state='FLEXED'; events.append('EXTENSION_NOT_REACHED')
            elif key=='COMPLETE': state='FLEXED'; events.append('REPETITION_COMPLETED')
        counts.update(events); trace.append((t,state,';'.join(events)))
    counts['ATTEMPT_UNFINISHED_AT_STOP']=int(state in ('EXTENDING','EXTENDED'))
    return counts,trace

def read(p):
    with p.open(newline='',encoding='utf-8-sig') as f: return list(csv.DictReader(f))

def main():
    import benchmark_regression_v45e as baseline
    assert ast.dump(ast.Module(body=nodes,type_ignores=[])) == ast.dump(ast.Module(body=baseline.nodes,type_ignores=[])), "Transition source changed"
    print("Transition AST: identical to V4.5-E")
    expected={r['test']:r for r in read(root/'E3Final/replay.csv') if r['mode']=='S0'}
    out=root/'RegressionV45F'; out.mkdir(exist_ok=True); results=[]
    for label,version,stamp,_ in SESSIONS:
        p=root/f'knee_diagnostic_profile_v{version}_{stamp}.csv'
        if not p.exists():
            matches=list(root.glob(p.stem+'(*).csv'))
            if len(matches)!=1: raise ValueError(f'Missing or ambiguous: {p}')
            p=matches[0]
        rows=[r for r in read(p) if r['adaptive_gap_limit_seconds']]
        if not rows or any(r['raw_angle']!=r['smoothed_angle'] for r in rows): raise ValueError(f'{label}: W1 required')
        counts,trace=replay(rows); old_counts,old_trace=baseline.replay(rows)
        assert (counts,trace)==(old_counts,old_trace), f"{label}: V4.5-E mismatch"
        ref=read(root/f'E3Final/{label}_S0_trace.csv')
        mismatches=sum(x!=(float(y['time_seconds']),y['stage'],y['events']) for x,y in zip(trace,ref))+abs(len(trace)-len(ref))
        ok=not mismatches and all(counts[k]==int(expected[label][k]) for k in KEYS)
        result=dict(test=label,observations=len(rows),**{k:counts[k] for k in KEYS},trace_mismatches=mismatches,passed=ok); results.append(result)
        print(label,*[counts[k] for k in KEYS],f'trace_mismatches={mismatches}', 'PASS' if ok else 'FAIL')
    with (out/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=results[0]); w.writeheader(); w.writerows(results)
    print(f"Passed: {sum(r['passed'] for r in results)}/{len(results)}; observations: {sum(r['observations'] for r in results)}")
    if not all(r['passed'] for r in results): raise SystemExit(1)
if __name__=='__main__': main()
