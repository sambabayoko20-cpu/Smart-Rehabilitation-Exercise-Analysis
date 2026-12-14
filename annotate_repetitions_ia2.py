"""Manual video annotation; no pose inference. Historical overlays remain biased."""
import argparse, csv, os
from pathlib import Path
import cv2
FIELDS = ['session_id','annotator_id','repetition_id','start_frame','peak_frame','end_frame','start_time_s','peak_time_s','end_time_s','label','confidence','notes','source_type']
LABELS = ['COMPLETE','INCOMPLETE','INTERRUPTED','UNOBSERVABLE','NON_REPETITION']
def save(path, rows):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader();w.writerows(rows)
    os.replace(tmp,path)
def make_row(session,annotator,number,marks,fps,label,confidence,notes,source):
    s,p,e=marks
    if s is None or e is None or s>=e or (p is not None and not s<=p<=e) or (label=='COMPLETE' and (p is None or not s<p<e)):
        raise ValueError('Require START < END and ordered PEAK (strict for COMPLETE).')
    return dict(zip(FIELDS,[session,annotator,number,s,'' if p is None else p,e,f'{s/fps:.6f}','' if p is None else f'{p/fps:.6f}',f'{e/fps:.6f}',label,confidence,notes,source]))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('video',type=Path);ap.add_argument('--session',required=True);ap.add_argument('--annotator',required=True);ap.add_argument('--source',choices=['historical_overlay','raw'],default='historical_overlay');ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists(): raise SystemExit('Output already exists. Choose another filename to avoid overwriting.')
    cap=cv2.VideoCapture(str(a.video));fps=cap.get(cv2.CAP_PROP_FPS);n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not cap.isOpened() or fps<=0 or n<=0: raise SystemExit('Cannot read video metadata.')
    a.output.parent.mkdir(parents=True,exist_ok=True);rows=[];marks=[None]*3;i=0;playing=False;label=0;confidence=0;levels=['HIGH','MEDIUM','LOW'];window='IA2 Manual Annotation';save(a.output,rows)
    print('Space play/pause | A/D previous/next | arrows | S/P/E marks | L label | C confidence | Enter save | X clear | U undo | Q quit')
    try:
        while True:
            cap.set(cv2.CAP_PROP_POS_FRAMES,i);ok,frame=cap.read()
            if not ok: raise RuntimeError(f'Cannot decode frame {i}')
            # Separate information panel: never modify source pixels.
            view=cv2.copyMakeBorder(frame,0,105,0,0,cv2.BORDER_CONSTANT,value=(25,25,25));h=frame.shape[0]
            for j,t in enumerate([f'Frame {i}/{n-1} | {i/fps:.3f}s | {"PLAY" if playing else "PAUSE"}',f'S/P/E: {marks} | Saved: {len(rows)}',f'L: {LABELS[label]} | C: {levels[confidence]} | Enter: save', 'A/D: step | X: clear | U: undo | Q: quit']):
                cv2.putText(view,t,(8,h+20+j*24),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1,cv2.LINE_AA)
            cv2.imshow(window,view);k=cv2.waitKeyEx(max(1,round(1000/fps)) if playing else 0)
            if k==ord('q'):
                if any(x is not None for x in marks):
                    print('Unsaved marks: press X to discard or Enter to save before quitting.');playing=False;continue
                break
            if k==32: playing=not playing
            elif k in (ord('a'),2424832,65361): i=max(0,i-1);playing=False
            elif k in (ord('d'),2555904,65363): i=min(n-1,i+1);playing=False
            elif k in (ord('s'),ord('p'),ord('e')): marks['spe'.index(chr(k))]=i;playing=False
            elif k==ord('l'): label=(label+1)%len(LABELS);playing=False
            elif k==ord('c'): confidence=(confidence+1)%3;playing=False
            elif k==ord('x'): marks=[None]*3;playing=False
            elif k==ord('u'):
                if rows: rows.pop();save(a.output,rows)
                playing=False
            elif k in (10,13):
                playing=False
                try:
                    if rows and marks[0] is not None and marks[0]<int(rows[-1]['end_frame']): raise ValueError('Overlapping intervals; undo or correct START.')
                    row=make_row(a.session,a.annotator,len(rows)+1,marks,fps,LABELS[label],levels[confidence],'',a.source)
                    rows.append(row);save(a.output,rows);print('Saved',row);marks=[None]*3;label=0;confidence=0
                except ValueError as e: print(e)
            elif k==-1 and playing:
                if i<n-1:i+=1
                else:playing=False
    finally: cap.release();cv2.destroyAllWindows()
    print(f'Saved {len(rows)} annotations to {a.output}')
if __name__=='__main__': main()
