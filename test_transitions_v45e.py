import ast, unittest
from pathlib import Path
p=Path(__file__).with_name('knee_extension_profile_v45e.py')
tree=ast.parse(p.read_text(encoding='utf-8-sig'))
names={'TransitionConfirmation','transition_candidate'}
constants={'FLEXION_THRESHOLD','EXTENSION_THRESHOLD','EXTENSION_START_THRESHOLD','CONFIRMATION_FRAMES'}
nodes=[n for n in tree.body if (isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names) or (isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in constants for t in n.targets))]
ns={}; exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),ns)
class Tests(unittest.TestCase):
    def setUp(self): self.c=ns['TransitionConfirmation']()
    def test_d(self):
        self.assertIsNone(self.c.update('REACHED',0,170)); self.assertIsNone(self.c.update(None,.25,160)); self.assertEqual(len(self.c.update('REACHED',.5,171)),2)
    def test_missing(self):
        self.c.update('REACHED',0,170); self.c.update(None,.25,None); self.assertIsNone(self.c.update('REACHED',.5,171))
    def test_two_skips(self):
        self.c.update('REACHED',0,170); self.c.update(None,.25,160); self.c.update(None,.5,160); self.assertIsNone(self.c.update('REACHED',.75,171))
    def test_other_transition(self):
        self.c.update('START',0,130); self.c.update(None,.25,120); self.assertIsNone(self.c.update('START',.5,130))
    def test_r2(self):
        self.c.recovering=True; self.c.reset(); self.assertEqual(self.c.update('FLEXION',1,110),[(1,110)]); self.assertFalse(self.c.recovering); self.assertIsNone(self.c.update('FLEXION',2,110))
    def test_initial(self):
        self.assertIsNone(self.c.update('FLEXION',0,110)); self.assertEqual(len(self.c.update('FLEXION',.25,110)),2)
    def test_gap_reset(self):
        self.c.update('REACHED',0,170); self.c.reset(); self.assertIsNone(self.c.update('REACHED',2,170))
    def test_competing_candidate(self):
        self.c.update('REACHED',0,170); self.c.update('INCOMPLETE',.25,110); self.assertIsNone(self.c.update('REACHED',.5,170))
if __name__=='__main__': unittest.main(verbosity=2)
