import csv
import io
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch
import async_csv_logger as module

class FaultFile(io.StringIO):
    def __init__(self, mode):
        super().__init__(); self.mode=mode; self.calls=0
        self.entered=threading.Event(); self.release=threading.Event()
    def write(self, value):
        self.calls += 1
        if self.calls > 1 and self.mode in ('write','blocked'):
            self.entered.set()
            if self.mode == 'blocked': self.release.wait(3)
            raise OSError('injected write failure')
        return super().write(value)
    def flush(self):
        if self.mode == 'flush': raise OSError('injected flush failure')
        return super().flush()

class ExtendedTests(unittest.TestCase):
    def fault(self, mode):
        f=FaultFile(mode)
        with patch.object(module, 'open', return_value=f, create=True):
            logger=module.AsyncCSVLogger({'a':('unused',['n'])}, flush_interval=.05)
        self.addCleanup(lambda: logger.worker.join(3))
        return logger,f
    def test_write_failure(self):
        logger,_=self.fault('write')
        logger.write('a',[1])
        with self.assertRaisesRegex(RuntimeError,'CSV writer failed'): logger.close()
        self.assertFalse(logger.worker.is_alive())
    def test_flush_failure(self):
        logger,_=self.fault('flush')
        logger.write('a',[1])
        with self.assertRaisesRegex(RuntimeError,'CSV writer failed'): logger.close()
        self.assertFalse(logger.worker.is_alive())
    def test_periodic_flush(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'a.csv'
            with module.AsyncCSVLogger({'a':(p,['n'])},flush_interval=.05) as logger:
                logger.write('a',[42]); deadline=time.monotonic()+3
                while time.monotonic()<deadline:
                    if p.read_text(encoding='utf-8').splitlines()==['n','42']: break
                    time.sleep(.01)
                else: self.fail('Row not visible before close')
    def test_close_drains_queue(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'a.csv'; logger=module.AsyncCSVLogger({'a':(p,['n'])})
            for i in range(3000): logger.write('a',[i])
            self.assertEqual(logger.close(),{'a':3000})
            with p.open(newline='',encoding='utf-8') as f:
                self.assertEqual(list(csv.reader(f)),[['n']]+[[str(i)] for i in range(3000)])
    def test_saturation_then_failure(self):
        f=FaultFile('blocked')
        with patch.object(module,'open',return_value=f,create=True):
            logger=module.AsyncCSVLogger({'a':('unused',['n'])},capacity=1)
        logger.write('a',[1]); self.assertTrue(f.entered.wait(2)); logger.write('a',[2])
        errors=[]
        def attempt():
            try: logger.write('a',[3])
            except Exception as e: errors.append(e)
        t=threading.Thread(target=attempt,daemon=True); t.start()
        try:
            time.sleep(.1); self.assertTrue(t.is_alive())
        finally: f.release.set()
        t.join(3); self.assertFalse(t.is_alive()); self.assertEqual(len(errors),1)
        self.assertIsInstance(errors[0],RuntimeError)
        with self.assertRaises(RuntimeError): logger.close()
        self.assertFalse(logger.worker.is_alive())

if __name__=='__main__': unittest.main(verbosity=2)
