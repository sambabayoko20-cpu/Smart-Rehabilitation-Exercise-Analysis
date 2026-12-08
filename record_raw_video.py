"""Record unannotated 640x480 webcam frames with actual capture timestamps."""
import csv
import time
from pathlib import Path
from datetime import datetime
import cv2


def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        raise RuntimeError('Cannot open webcam')
    folder = Path('RawVideos'); folder.mkdir(exist_ok=True)
    path = folder / f'raw_{datetime.now():%Y%m%d_%H%M%S}.mp4'
    writer = None
    start = None
    n = 0
    try:
        with path.with_suffix('.csv').open('w', newline='') as f:
            log = csv.writer(f); log.writerow(['frame_index','time_seconds'])
            print('S: start 10-second preparation countdown; Q: quit. No pose feedback.')
            while True:
                ok, frame = cap.read(); now = time.monotonic()
                if not ok: raise RuntimeError('Webcam read failed')
                if frame.shape[:2] != (480,640): raise RuntimeError('Camera must supply 640x480')
                elapsed = None if start is None else now-start
                if elapsed is not None and elapsed >= 60: break
                if elapsed is not None and elapsed >= -10:
                    if writer is None:
                        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 15, (640,480))
                        if not writer.isOpened(): raise RuntimeError('Cannot open video writer')
                    writer.write(frame); log.writerow([n, f'{elapsed:.6f}']); n += 1
                preview = frame.copy()
                label = 'S: arm | Q: quit' if elapsed is None else (f'Prepare: {-elapsed:.1f}s' if elapsed < 0 else f'Recording: {elapsed:.1f}/60s')
                cv2.putText(preview,label,(10,25),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,255,255),2)
                cv2.imshow('Raw recording - preview only',preview)
                key = cv2.waitKey(1)&255
                if key == ord('q'): break
                if key == ord('s') and start is None: start = time.monotonic()+10
    finally:
        if writer is not None: writer.release()
        cap.release(); cv2.destroyAllWindows()
    print(f'Frames: {n}; complete: {elapsed is not None and elapsed >= 60}')
    print(path, path.with_suffix('.csv'), sep='\n')
    print('MP4 playback timing is nominal; CSV timestamps are authoritative.')

if __name__ == '__main__': main()
