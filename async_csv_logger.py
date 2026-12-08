"""Single-producer, bounded asynchronous CSV writer. Use as a context manager."""
import csv
import queue
import threading
import time

class AsyncCSVLogger:
    def __init__(self, streams, capacity=4096, batch_size=32, flush_interval=1.0):
        if min(capacity, batch_size, flush_interval) <= 0:
            raise ValueError('Positive configuration required')
        self.streams = {k: (p, tuple(h)) for k, (p,h) in streams.items()}
        self.queue = queue.Queue(capacity)
        self.batch_size = batch_size
        self.flush_interval = flush_interval
        self.error = None
        self.closed = False
        self.accepted = dict.fromkeys(streams, 0)
        self.written = dict.fromkeys(streams, 0)
        self.ready = threading.Event()
        self.worker = threading.Thread(target=self._run, name='CSVWriter')
        self.worker.start()
        self.ready.wait()
        self._check()

    def _check(self):
        if self.error is not None:
            raise RuntimeError('CSV writer failed; output may be incomplete') from self.error

    def _put(self, item):
        while True:
            self._check()
            try:
                self.queue.put(item, timeout=0.05)
                return
            except queue.Full:
                continue

    def write(self, stream, row):
        if self.closed:
            raise RuntimeError('Logger closed')
        if stream not in self.streams:
            raise KeyError(stream)
        row = tuple(row)
        if len(row) != len(self.streams[stream][1]):
            raise ValueError('Incorrect row length')
        self._put((stream, row))
        self.accepted[stream] += 1

    def _run(self):
        files = {}
        try:
            writers = {}
            for key, (path, header) in self.streams.items():
                files[key] = open(path, 'w', newline='', encoding='utf-8')
                writers[key] = csv.writer(files[key])
                writers[key].writerow(header)
            self.ready.set()
            last = time.monotonic()
            stop = False
            while not stop:
                try:
                    item = self.queue.get(timeout=max(0, self.flush_interval-(time.monotonic()-last)))
                except queue.Empty:
                    item = ()
                for _ in range(self.batch_size):
                    if item is None:
                        stop = True
                        break
                    if not item:
                        break
                    key, row = item
                    writers[key].writerow(row)
                    self.written[key] += 1
                    try:
                        item = self.queue.get_nowait() if _+1 < self.batch_size else ()
                    except queue.Empty:
                        break
                if stop or time.monotonic()-last >= self.flush_interval:
                    for f in files.values():
                        f.flush()
                    last = time.monotonic()
        except BaseException as exc:
            self.error = exc
        finally:
            for f in files.values():
                try:
                    f.close()
                except BaseException as exc:
                    if self.error is None:
                        self.error = exc
            self.ready.set()

    def close(self):
        if not self.closed:
            self.closed = True
            try:
                self._put(None)
            finally:
                self.worker.join()
        self._check()
        if self.accepted != self.written:
            raise RuntimeError('CSV row count mismatch')
        return dict(self.written)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
