import csv
import tempfile
import unittest
from pathlib import Path
from async_csv_logger import AsyncCSVLogger

class Tests(unittest.TestCase):
    def test_order_and_identity(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'async.csv'; q = Path(d)/'sync.csv'
            rows = [(i, 'é, test', None) for i in range(10000)]
            with q.open('w', newline='', encoding='utf-8') as f:
                w = csv.writer(f); w.writerow(('id','text','value')); w.writerows(rows)
            with AsyncCSVLogger({'a':(p,('id','text','value'))}, capacity=2) as log:
                for row in rows: log.write('a',row)
            self.assertEqual(p.read_bytes(),q.read_bytes())
            self.assertEqual(log.written, {'a':10000})
            self.assertFalse(log.worker.is_alive())
    def test_multiple_streams(self):
        with tempfile.TemporaryDirectory() as d:
            paths = {k:Path(d)/(k+'.csv') for k in ('a','b','c')}
            with AsyncCSVLogger({k:(p,('id',)) for k,p in paths.items()}) as log:
                for i in range(100):
                    for k in paths: log.write(k,(i,))
            for p in paths.values():
                with p.open(newline='') as f:
                    self.assertEqual(list(csv.reader(f)), [['id']]+[[str(i)] for i in range(100)])
    def test_open_failure(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(RuntimeError):
                AsyncCSVLogger({'a':(Path(d)/'missing'/'a.csv',('id',))})
    def test_close_and_bad_row(self):
        with tempfile.TemporaryDirectory() as d:
            log = AsyncCSVLogger({'a':(Path(d)/'a.csv',('id',))})
            with self.assertRaises(ValueError): log.write('a',(1,2))
            self.assertEqual(log.close(),{'a':0})
            self.assertEqual(log.close(),{'a':0})
            with self.assertRaises(RuntimeError): log.write('a',(1,))

if __name__ == '__main__': unittest.main(verbosity=2)
