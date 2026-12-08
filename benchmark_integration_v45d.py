"""Replay historical CSV rows through the real asynchronous logger, without camera."""
import argparse
import csv
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from itertools import zip_longest
from async_csv_logger import AsyncCSVLogger

SESSIONS = {'T1':'20261206_052612','T2':'20261206_183343','T3':'20261206_185229','T4':'20261206_191440','T4-B':'20261207_004839'}

def load(path, width):
    with path.open(encoding='utf-8-sig', newline='') as f:
        header, *rows = csv.reader(f, strict=True)
    if len(header)!=width or any(len(r)!=width for r in rows):
        raise ValueError(f'Invalid CSV structure: {path}')
    return header, rows

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=Path(__file__).resolve().parent)
    args=p.parse_args()
    root=args.input
    pose=load(root/'knee_pose_diagnostics_v45d_20261207_032610.csv',29)
    results=[]
    for test, stamp in SESSIONS.items():
        data={'pose':pose,'diagnostic':load(root/f'knee_diagnostic_profile_v44_{stamp}.csv',20),'quality':load(root/f'knee_quality_scores_profile_v44_{stamp}.csv',13)}
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            streams={k:(folder/f'{k}_async.csv',h) for k,(h,r) in data.items()}
            for k,(h,rows) in data.items():
                with (folder/f'{k}_reference.csv').open('w',encoding='utf-8',newline='') as f:
                    w=csv.writer(f); w.writerow(h); w.writerows(rows)
            logger=AsyncCSVLogger(streams,capacity=4096,batch_size=32,flush_interval=1.0)
            with logger:
                for group in zip_longest(*(r for h,r in data.values())):
                    for k,row in zip(data,group):
                        if row is not None: logger.write(k,row)
            for k,(h,rows) in data.items():
                path=streams[k][0]
                same=load(path,len(h))==(h,rows)
                sha=digest(path)==digest(folder/f'{k}_reference.csv')
                counts=logger.accepted[k]==logger.written[k]==len(rows)
                result=dict(test=test,stream=k,rows=len(rows),accepted=logger.accepted[k],written=logger.written[k],content_order_ok=same,sha256_ok=sha,counts_ok=counts)
                results.append(result); print(result)
                if not (same and sha and counts): raise RuntimeError(f'Integrity failure: {test}/{k}')
            if logger.worker.is_alive(): raise RuntimeError('Writer still running')
    out=root/'IntegrationReplayBenchmark'; out.mkdir(exist_ok=True)
    with (out/'summary.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0])); w.writeheader(); w.writerows(results)
    print(f'PASS: {len(results)}/{len(results)} streams; {sum(r["rows"] for r in results)} rows. Saved: {out / "summary.csv"}')

if __name__=='__main__': main()
