import ast, csv, tempfile, unittest, time, contextlib, io
from pathlib import Path
from async_csv_logger import AsyncCSVLogger

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'knee_extension_profile_v45d.py'

def shutdown_code():
    tree = ast.parse(SOURCE.read_text(encoding='utf-8'))
    candidates = [n.finalbody for n in ast.walk(tree) if isinstance(n, ast.Try) and any(isinstance(s, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'unfinished' for t in s.targets) for s in n.finalbody)]
    if len(candidates) != 1: raise AssertionError('Shutdown block not uniquely found')
    body = candidates[0]
    end = next(i for i,s in enumerate(body) if isinstance(s,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='cleanup_errors' for t in s.targets))
    return compile(ast.Module(body=body[:end],type_ignores=[]),str(SOURCE),'exec')

class ShutdownTests(unittest.TestCase):
    def scenario(self, stage, event=None, score=False, count=1):
        with tempfile.TemporaryDirectory() as tmp:
            paths={k:Path(tmp)/(k+'.csv') for k in ('pose','diagnostic','quality')}
            headers={k:tuple('c'+str(i) for i in range(n)) for k,n in [('pose',29),('diagnostic',20),('quality',13)]}
            logger=AsyncCSVLogger({k:(p,headers[k]) for k,p in paths.items()},capacity=2)
            expected={k:[] for k in paths}; events=[]
            def add(k,row):
                logger.write(k,row); expected[k].append([str(v) for v in row])
            try:
                for i in range(count): add('pose',[i]*29)
                if event:
                    row=['']*20; row[10]=event; add('diagnostic',row)
                if score: add('quality',[42]*13)
                env=dict(logger=logger,stage=stage,last_elapsed=12.345,termination_reason='USER_QUIT',selected_leg='RIGHT',repetitions=int(score),SCORE_VERSION='V4.0',time=time,log_event=lambda *args:events.append(args))
                with contextlib.redirect_stdout(io.StringIO()): exec(shutdown_code(),env)
                active=stage in ('EXTENDING','EXTENDED')
                self.assertEqual(env['unfinished'],int(active))
                self.assertEqual(events,[('ATTEMPT_UNFINISHED_AT_STOP',12.345,'USER_QUIT')] if active else [])
                if active: expected['diagnostic'].append(['12.345','RIGHT','','','',stage,str(int(score)),'False','','','ATTEMPT_UNFINISHED_AT_STOP','','','','V4.0','','','','',''])
                self.assertTrue(env['logging_ok']); self.assertFalse(logger.worker.is_alive())
                self.assertEqual(logger.accepted,logger.written)
                for k,p in paths.items():
                    with p.open(newline='',encoding='utf-8') as f: rows=list(csv.reader(f))
                    self.assertEqual(rows,[list(headers[k])]+expected[k])
            finally:
                if not logger.closed: logger.close()
    def test_d1_idle(self): self.scenario('FLEXED')
    def test_d2_extending(self): self.scenario('EXTENDING')
    def test_d3_extended(self): self.scenario('EXTENDED')
    def test_d4_completed(self): self.scenario('FLEXED','REPETITION_COMPLETED',True)
    def test_d5_aborted(self): self.scenario('WAITING_FOR_FLEXION','REPETITION_ABORTED')
    def test_d6_many_rows(self): self.scenario('EXTENDING',count=3000)

if __name__=='__main__': unittest.main(verbosity=2)
