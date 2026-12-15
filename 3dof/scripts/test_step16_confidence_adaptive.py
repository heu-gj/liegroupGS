#!/usr/bin/env python3
import json
from pathlib import Path
import importlib.util,sys,unittest
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('step16',ROOT/'scripts/step16_confidence_adaptive.py'); mod=importlib.util.module_from_spec(spec); sys.modules[spec.name]=mod; spec.loader.exec_module(mod)
class Step16Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls): cls.config_path=ROOT/'configs/Step16_confidence_adaptive.json'; cls.config=json.loads(cls.config_path.read_text())
 def test_audit(self):
  r=mod.audit(self.config_path,ROOT/'outputs/E3_protocol_v2_unknown_pose/Step16_confidence_adaptive'); self.assertEqual(r['status'],'audit_passed'); self.assertTrue(all(x['passed'] for x in r['checks']))
 def test_independent_output(self): self.assertIn('Step16_confidence_adaptive',self.config['output_dir']); self.assertFalse('Step15E_latent_refinement' in self.config['output_dir'])
 def test_no_test_time_refinement(self): self.assertFalse(self.config['test_time_rgb_refinement'])
if __name__=='__main__': unittest.main(verbosity=2)
