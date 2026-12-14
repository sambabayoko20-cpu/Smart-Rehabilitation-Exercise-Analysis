"""Bounded asynchronous video recording with explicit source-frame mapping."""
import csv
import queue
import threading
from pathlib import Path
import cv2

class SessionVideo:
    def __init__(self, path, fps=15):
        self.path = Path(path)
        self.map_path = self.path.with_name(self.path.stem + '_frames.csv')
        self.fps = fps
        self.frames = self.dropped = self.accepted = 0
        self.failed = False
        self.error = ''
        self.closed = False
        self.pending = queue.Queue(maxsize=8)
        self.worker = threading.Thread(target=self._run)
        self.worker.start()

    def add(self, frame, elapsed, capture_elapsed, observation_id):
        if self.failed or self.closed:
            return
        try:
            self.pending.put_nowait((frame.copy(), elapsed, capture_elapsed, observation_id))
            self.accepted += 1
        except queue.Full:
            self.dropped += 1

    def _run(self):
        writer = mapping = None
        previous = origin = last_id = None
        try:
            while True:
                item = self.pending.get()
                if item is None:
                    break
                if self.failed:
                    continue
                try:
                    frame, elapsed, capture, obs = item
                    if writer is None:
                        self.path.parent.mkdir(parents=True, exist_ok=True)
                        h, w = frame.shape[:2]
                        writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*'mp4v'), self.fps, (w,h))
                        if not writer.isOpened():
                            raise RuntimeError('MP4 encoder unavailable')
                        mapping = self.map_path.open('w', newline='', encoding='utf-8')
                        rows = csv.writer(mapping)
                        rows.writerow(['video_frame_index','video_time_s','observation_id','capture_elapsed_s','diagnostic_elapsed_s','is_duplicate'])
                        origin = elapsed
                        shape = frame.shape
                    if frame.shape != shape:
                        raise RuntimeError('Frame dimensions changed')
                    def emit(source):
                        nonlocal last_id
                        img, diag, cap, oid = source
                        writer.write(img)
                        rows.writerow([self.frames, f'{self.frames/self.fps:.9f}', oid, f'{cap:.9f}', f'{diag:.9f}', int(oid == last_id)])
                        self.frames += 1
                        last_id = oid
                    target = round((elapsed-origin)*self.fps)
                    while self.frames < target:
                        emit(previous)
                    if self.frames == target:
                        emit(item)
                    previous = item
                except Exception as exc:
                    self.failed = True
                    self.error = repr(exc)
        finally:
            for resource, method in ((writer,'release'),(mapping,'close')):
                if resource is not None:
                    try:
                        getattr(resource,method)()
                    except Exception as exc:
                        self.failed = True
                        self.error = repr(exc)

    def close(self):
        if not self.closed:
            self.closed = True
            self.pending.put(None)
            self.worker.join()

class RecordingGroup:
    def __init__(self, mode, stamp):
        self.mode = mode
        self.streams = {k: SessionVideo(Path('Videos') / f'knee_{k.lower()}_v45h_{stamp}.mp4') for k in ('OVERLAY','RAW') if mode in (k,'BOTH')}
        self.primary = self.streams.get('OVERLAY') or self.streams['RAW']
    @property
    def failed(self): return any(v.failed for v in self.streams.values())
    @property
    def frames(self): return self.primary.frames
    @property
    def fps(self): return self.primary.fps
    @property
    def dropped(self): return sum(v.dropped for v in self.streams.values())
    def add(self, frame, raw, elapsed, capture, obs):
        for k,v in self.streams.items():
            v.add(raw if k=='RAW' else frame, elapsed, capture, obs)
    def close(self):
        for v in self.streams.values(): v.close()
    def metadata(self):
        result=[]
        for k in ('OVERLAY','RAW'):
            v=self.streams.get(k)
            result.extend([str(v.path),str(v.map_path),v.frames,v.dropped,v.accepted,'FAILED' if v.failed else 'SAVED' if v.frames else 'EMPTY',v.error] if v else ['', '', 0, 0, 0, 'DISABLED',''])
        return result
