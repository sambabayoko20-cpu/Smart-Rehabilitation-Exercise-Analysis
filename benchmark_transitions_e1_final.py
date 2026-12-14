"""E1: compare confirmation policies on identical W1 observations, offline."""
import csv, argparse, collections
from pathlib import Path
from benchmark_state_machine_v45b import replay, load_confirmation

SESSIONS=[('T1','44','20261206_052612',10),('T2','44','20261206_183343',10),('T3','44','20261206_185229',10),('T4','44','20261206_191440',None),('T4-B','44','20261207_004839',6),('C1','45d','20261207_152154',10),('C2','45d','20261207_153727',10),('C3','45d','20261207_160428',10),('C4','45d','20261207_161710',6)]
KEYS=['EXTENSION_STARTED','REPETITION_COMPLETED','EXTENSION_NOT_REACHED','REPETITION_ABORTED','ATTEMPT_UNFINISHED_AT_STOP']

def policy(base, mode):
    class Confirmation(base):
        def reset(self):
            super().reset(); self.skipped=False
        def update(self,key,t,a):
            if mode=='B' and key is not None:
                self.reset(); return [(t,a)]
            allow=mode=='C' or (mode=='D' and self.key=='REACHED')
            if allow and key is None and a is not None and self.key is not None and not self.skipped:
                self.skipped=True; return None
            return super().update(key,t,a)
    return Confirmation

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--folder',type=Path,default=Path(__file__).resolve().parent); p.add_argument('--output',type=Path,default=Path('E1Final')); args=p.parse_args()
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
        for mode in 'ABCD':
            counts,trace,_=replay(rows,True,policy(base,mode),candidate)
            mismatch=sum(r['stage']!=s['stage'] for r,s in zip(rows,trace)) if mode=='A' and version=='45d' else None
            match=all(counts[k]==recorded[k] for k in KEYS) if mismatch is not None else None
            if mismatch is not None and (mismatch or not match): raise AssertionError(f'{label}: baseline mismatch')
            result=dict(test=label,strategy=mode,expected=expected,observations=len(rows),**{k:counts[k] for k in KEYS},baseline_stage_mismatches=mismatch,baseline_counts_match=match)
            results.append(result); print(label,mode,*[counts[k] for k in KEYS])
            with (args.output/f'{label}_{mode}_trace.csv').open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=trace[0]); w.writeheader(); w.writerows(trace)
    with (args.output/'summary.csv').open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=results[0]); w.writeheader(); w.writerows(results)
    print('Saved:',args.output/'summary.csv')
if __name__=='__main__': main()
