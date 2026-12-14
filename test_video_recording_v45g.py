import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import cv2
import numpy as np
from video_recording_v45g import SessionVideo, RecordingGroup

class RecordingTests(unittest.TestCase):
    def test_mapping_and_mp4(self):
        with tempfile.TemporaryDirectory() as d:
            v = SessionVideo(Path(d)/'test.mp4', fps=15)
            try:
                for i, t in enumerate((0.25, 0.50, 0.75), 1):
                    v.add(np.full((64,64,3), i*60, np.uint8), t, t-0.2, i)
            finally:
                v.close()
            self.assertFalse(v.failed, v.error)
            self.assertEqual(v.dropped, 0)
            with v.map_path.open(newline='') as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),9)
            self.assertEqual([int(r['observation_id']) for r in rows],[1]*4+[2]*4+[3])
            self.assertEqual([int(r['is_duplicate']) for r in rows],[0,1,1,1,0,1,1,1,0])
            cap=cv2.VideoCapture(str(v.path))
            try:
                for i,r in enumerate(rows):
                    self.assertEqual(int(r['video_frame_index']),i)
                    self.assertAlmostEqual(float(r['video_time_s']),i/15,places=8)
                    self.assertAlmostEqual(float(r['diagnostic_elapsed_s'])-float(r['capture_elapsed_s']),0.2)
                    ok, frame=cap.read()
                    self.assertTrue(ok)
                    self.assertLess(abs(frame.mean()-60*int(r['observation_id'])),8)
                self.assertFalse(cap.read()[0])
            finally:
                cap.release()
            v.close()
            self.assertFalse(v.worker.is_alive())

    def test_empty(self):
        with tempfile.TemporaryDirectory() as d:
            v=SessionVideo(Path(d)/'empty.mp4'); v.close()
            self.assertFalse(v.failed); self.assertEqual(v.frames,0)
            self.assertFalse(v.worker.is_alive())

    def test_dimension_failure(self):
        with tempfile.TemporaryDirectory() as d:
            v=SessionVideo(Path(d)/'bad.mp4')
            try:
                v.add(np.zeros((64,64,3),np.uint8),0.25,0.05,1)
                v.add(np.zeros((80,80,3),np.uint8),0.5,0.3,2)
            finally: v.close()
            self.assertTrue(v.failed); self.assertIn('dimensions',v.error)

    def test_modes_and_routing(self):
        for mode, expected in [('RAW',{'RAW'}),('OVERLAY',{'OVERLAY'}),('BOTH',{'RAW','OVERLAY'})]:
            with self.subTest(mode=mode), patch('video_recording_v45g.SessionVideo') as cls:
                g=RecordingGroup(mode,'test')
                self.assertEqual(set(g.streams),expected)
                # Use distinct mocks for routing checks.
                from unittest.mock import Mock
                g.streams={k:Mock() for k in expected}
                raw,overlay=object(),object()
                g.add(overlay,raw,0.25,0.05,1)
                for k,v in g.streams.items():
                    v.add.assert_called_once_with(raw if k=='RAW' else overlay,0.25,0.05,1)
                g.close()
                for v in g.streams.values(): v.close.assert_called_once()

if __name__=='__main__': unittest.main(verbosity=2)
