import ast
import contextlib
import csv
import io
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import async_csv_logger as module

SOURCE = Path(__file__).resolve().with_name('knee_extension_profile_v45d.py')

def shutdown_code():
    tree = ast.parse(SOURCE.read_text(encoding='utf-8'))
    blocks = [n.finalbody for n in ast.walk(tree) if isinstance(n, ast.Try) and any(isinstance(s, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'unfinished' for t in s.targets) for s in n.finalbody)]
    if len(blocks) != 1:
        raise AssertionError('Expected one shutdown block')
    return compile(ast.Module(body=blocks[0], type_ignores=[]), str(SOURCE), 'exec')

class FaultFile(io.StringIO):
    def __init__(self, mode):
        super().__init__(); self.mode = mode; self.calls = 0
    def write(self, value):
        self.calls += 1
        if self.mode == 'write' and self.calls > 1:
            raise OSError('injected write failure')
        return super().write(value)
    def flush(self):
        if self.mode == 'flush':
            raise OSError('injected flush failure')
        return super().flush()
    def close(self):
        super().close()
        if self.mode == 'close':
            raise OSError('injected close failure')

class IntegrationErrors(unittest.TestCase):
    def scenario(self, mode, active=False, cleanup_failure=False):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            streams = {k: (root / (k+'.csv'), ['c'+str(i) for i in range(n)]) for k,n in [('pose',29),('diagnostic',20),('quality',13)]}
            fault = FaultFile(mode)
            real_open = open
            def opener(path, *args, **kwargs):
                return fault if Path(path) == streams['pose'][0] else real_open(path,*args,**kwargs)
            with patch.object(module,'open',side_effect=opener,create=True):
                logger = module.AsyncCSVLogger(streams)
            try:
                if mode == 'mismatch':
                    logger.accepted['pose'] += 1  # deliberate counter corruption
                elif mode == 'final_event':
                    logger.write = lambda *a: (_ for _ in ()).throw(OSError('injected final event failure'))
                else:
                    logger.write('pose',[1]*29)
                calls = []
                def cleanup(name):
                    calls.append(name)
                    if cleanup_failure and name == 'camera':
                        raise OSError('injected camera cleanup failure')
                env = dict(logger=logger,stage='EXTENDING' if active else 'FLEXED',last_elapsed=12.345,termination_reason='USER_QUIT',selected_leg='RIGHT',repetitions=0,SCORE_VERSION='V4.0',time=time,log_event=lambda *a:None,screenshots=None,video=None,cap=SimpleNamespace(release=lambda:cleanup('camera')),landmarker=SimpleNamespace(close=lambda:cleanup('landmarker')),cv2=SimpleNamespace(destroyAllWindows=lambda:cleanup('windows')),session_results=[],reset_count=0,event_counts={},summary_filename=root/'summary.csv',csv=csv,camera_distance_cm=200,camera_height_cm=50,camera_side='RIGHT',camera_resolution='640x480',lighting='GOOD',clothing='SHORTS',measurement_method='ESTIMATED',initial_leg='RIGHT',capture_enabled=False,video_enabled=False,processed_frames=0,measurement_duration=0,measurement_completed=False,inference_resolution='320x240',mode='2D',model_name='Full',window=1,stamp='test',profile_rows=[],diagnostic_filename='diagnostic.csv',scores_filename='quality.csv',open=lambda p,*a,**kw:real_open(root/Path(p).name,*a,**kw))
                output=io.StringIO()
                with contextlib.redirect_stdout(output):
                    with self.assertRaisesRegex(RuntimeError,'CSV logging failed') as error:
                        exec(shutdown_code(),env)
                self.assertIsNotNone(error.exception.__cause__)
                self.assertFalse(env['logging_ok'])
                self.assertEqual(env['termination_reason'],'CSV_LOGGING_FAILED')
                self.assertEqual(calls,['camera','landmarker','windows'])
                self.assertFalse(logger.worker.is_alive())
                self.assertIn('ERROR: CSV output may be incomplete',output.getvalue())
                with (root/'summary.csv').open(newline='',encoding='utf-8') as f:
                    rows=list(csv.DictReader(f))
                self.assertEqual(len(rows),1)
                row=rows[0]
                self.assertEqual(row['csv_logging_ok'],'False')
                self.assertEqual(row['termination_reason'],'CSV_LOGGING_FAILED')
                self.assertTrue(row['csv_logging_error'])
                self.assertEqual(row['unfinished_attempts'],str(int(active)))
                for k in streams:
                    self.assertEqual(int(row[f'csv_{k}_accepted']),logger.accepted[k])
                    self.assertEqual(int(row[f'csv_{k}_written']),logger.written[k])
                self.assertEqual(len(env['cleanup_errors']),int(cleanup_failure))
                self.assertTrue((root/'knee_profile_v45d_test.csv').exists())
            finally:
                if not logger.closed:
                    try: logger.close()
                    except RuntimeError: pass
    def test_e1_write(self): self.scenario('write')
    def test_e2_flush(self): self.scenario('flush')
    def test_e3_close(self): self.scenario('close')
    def test_e4_final_event(self): self.scenario('final_event',active=True)
    def test_e5_mismatch(self): self.scenario('mismatch')
    def test_e6_cleanup(self): self.scenario('flush',cleanup_failure=True)

if __name__ == '__main__': unittest.main(verbosity=2)
