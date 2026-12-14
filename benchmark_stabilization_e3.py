"""E3: offline sampling/filter sensitivity; no webcam or prototype changes."""
import csv, zipfile, argparse, statistics as st, math
from pathlib import Path
from benchmark_transitions_e1_final import SESSIONS, KEYS
from benchmark_recovery_e2 import replay, recovery_policy
from benchmark_state_machine_v45b import load_confirmation
MODES=['S0','S1','S2','S3','S4','S5']
def filter_rows(rows, mode):
    hist=[]; prev=None; last=None; out=[]
    for r in rows:
        r=dict(r); t=float(r['time_seconds']); a=float(r['raw_angle']) if r['raw_angle'] else None
        if a is None or (prev is not None and t-prev>float(r['adaptive_gap_limit_seconds'])): hist=[]; last=None
        prev=t
        if a is not None:
            hist.append(a); hist=hist[-5:]
            if mode=='S0': v=a
            elif mode=='S1': v=st.mean(hist[-3:])
            elif mode=='S2': v=st.mean(hist)
            elif mode=='S3': v=st.median(hist[-3:])
            else:
                alpha=.5 if mode=='S4' else (.8 if last is not None and abs(a-last)>=10 else .3)
                v=a if last is None else alpha*a+(1-alpha)*last
            last=v; r['raw_angle']=str(v)
        out.append(r)
    return out
def save(path, rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def main():
    p=argparse.ArgumentParser(); p.add_argument('--folder',type=Path,default=Path(__file__).resolve().parent); p.add_argument('--archive',type=Path); p.add_argument('--output',type=Path,default=Path('E3Final')); a=p.parse_args(); a.output.mkdir(exist_ok=True,parents=True)
    archive=a.archive or a.folder/'320x240_480x360_640x480_20261206_045939.zip'
    with zipfile.ZipFile(archive) as z:
        raw=list(csv.DictReader(z.read('raw_320x240.csv').decode('utf-8-sig').splitlines())); refs=[r for r in csv.DictReader(z.read('comparison.csv').decode('utf-8-sig').splitlines()) if r['resolution']=='320x240']
    for r in raw: r['adaptive_gap_limit_seconds']='0.5'
    results=[]
    for fps in [6,4]:
        for phase in range(4):
            # Select latest source observation at each simulated sampling instant, never interpolate.
            times=[float(r['time_seconds']) for r in raw]; selected=[]; i=-1; tick=times[0]+phase/(4*fps)
            while tick<=times[-1]:
                while i+1<len(raw) and times[i+1]<=tick+1e-9: i+=1
                if i>=0 and (not selected or selected[-1]['frame_index']!=raw[i]['frame_index']): selected.append(raw[i])
                tick+=1/fps
            for mode in MODES:
                filtered=filter_rows(selected,mode); errors=[]; peaks=[]
                for ref in refs:
                    target=next(float(r['time_seconds']) for r in raw if r['frame_index']==ref['frame_index'])
                    near=min(filtered,key=lambda r:abs(float(r['time_seconds'])-target))
                    if not near['raw_angle'] or abs(float(near['time_seconds'])-target)>.35: continue
                    err=float(near['raw_angle'])-float(ref['manual_angle']); errors.append(abs(err))
                    if ref['phase'].lower()=='peak': peaks.append(err)
                results.append(dict(fps=fps,phase=phase,mode=mode,observations=len(selected),matched=len(errors),mae=st.mean(errors) if errors else '',peak_matches=len(peaks),peak_mae=st.mean(map(abs,peaks)) if peaks else '',peak_bias=st.mean(peaks) if peaks else ''))
    save(a.output/'sampling.csv',results)
    base,candidate=load_confirmation(a.folder); results=[]
    for label,version,stamp,expected in SESSIONS:
        path=a.folder/f'knee_diagnostic_profile_v{version}_{stamp}.csv'
        if not path.exists():
            matches=list(a.folder.glob(f'knee_diagnostic_profile_v{version}_{stamp}(*).csv'))
            if len(matches)!=1: raise ValueError(f'Missing or ambiguous: {path}')
            path=matches[0]
        with path.open(encoding='utf-8-sig',newline='') as f: rows=[r for r in csv.DictReader(f) if r['adaptive_gap_limit_seconds']]
        if any(r['raw_angle']!=r['smoothed_angle'] for r in rows): raise ValueError('W1 required')
        for mode in MODES:
            filtered=filter_rows(rows,mode); counts,trace,delays=replay(filtered,True,recovery_policy(base,'R2'),candidate,'R2')
            # Rest proxy: final 10 seconds, only for normal C1-C3; not ground truth.
            end=float(rows[-1]['time_seconds']); rest=[float(r['raw_angle']) for r in filtered if r['raw_angle'] and float(r['time_seconds'])>=end-10] if label in ('C1','C2','C3') else []
            results.append(dict(test=label,mode=mode,expected=expected,**{k:counts[k] for k in KEYS},rest_sd=st.pstdev(rest) if rest else ''))
            print(label,mode,*[counts[k] for k in KEYS]); save(a.output/f'{label}_{mode}_trace.csv',trace)
    save(a.output/'replay.csv',results); print('Saved:',a.output)
if __name__=='__main__': main()
