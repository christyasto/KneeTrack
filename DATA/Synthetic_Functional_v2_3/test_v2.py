"""Meaningful checks for direction, unpaired donor design, labels and reproducibility (v2.3)."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from generate_v2 import ROOT,read,transform_motion,person_parameters,generate,sha,predict_delta,simulate_session


class ScenarioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.config=read(ROOT/'config.json')

    def test_heel_slide_reduces_peak_preserves_minimum(self):
        a=np.column_stack([np.linspace(0,2,201),10+110*np.sin(np.linspace(0,np.pi,201))])
        t,q=transform_motion(a,'heel_slide',.5,1.5,.6)
        self.assertAlmostEqual(q.min(),10);self.assertAlmostEqual(q.max(),65)
        self.assertAlmostEqual(t[-1],3.6);self.assertTrue(np.all(np.diff(t)>0))

    def test_seated_extension_raises_minimum_preserves_seated_angle(self):
        a=np.column_stack([np.linspace(0,2,201),80-75*np.sin(np.linspace(0,np.pi,201))])
        _,q=transform_motion(a,'seated_knee_extension',.5,1.,0)
        self.assertAlmostEqual(q.min(),42.5);self.assertAlmostEqual(q.max(),80)

    def test_zero_transform_is_identity(self):
        a=np.column_stack([np.linspace(0,2,201),10+90*np.sin(np.linspace(0,np.pi,201))])
        t,q=transform_motion(a,'heel_slide',1,1,0)
        np.testing.assert_allclose(t,a[:,0],atol=1e-12)
        np.testing.assert_allclose(q,a[:,1],atol=1e-12)

    def test_parameters_are_deterministic_per_session(self):
        a=person_parameters(self.config,'moderate',7);person_parameters(self.config,'moderate',3);b=person_parameters(self.config,'moderate',7)
        self.assertEqual(a[1:6],b[1:6])
        for side in ['L','R']:
            for key in a[6][side]:np.testing.assert_array_equal(a[6][side][key],b[6][side][key])

    def test_classes_use_different_donors_for_same_number(self):
        for n in range(1,101):
            donors=[person_parameters(self.config,c,n)[1] for c in ['baseline','moderate','severe']]
            self.assertEqual(len(set(donors)),3,(n,donors))

    def test_each_class_is_balanced_over_training_donors(self):
        from collections import Counter
        for c in ['baseline','moderate','severe']:
            n=Counter(person_parameters(self.config,c,k)[1] for k in range(1,101))
            self.assertEqual(set(n),set(self.config['train_people']))
            self.assertLessEqual(max(n.values())-min(n.values()),1)

    def test_classes_do_not_share_nuisance_draws(self):
        a=person_parameters(self.config,'baseline',5);b=person_parameters(self.config,'severe',5)
        self.assertFalse(np.allclose(a[6]['L']['baseline'],b[6]['L']['baseline']))

    def test_forward_change_starts_at_zero(self):
        model=read(ROOT/'prepared/forward_model.json')['heel_slide']
        t=np.linspace(0,3,201);q=10+55*np.sin(np.linspace(0,np.pi,201))
        result=predict_delta(t,q,model,self.config)
        np.testing.assert_allclose(result[0],np.zeros(3),atol=1e-14)
        self.assertTrue(np.isfinite(result).all())

    def test_sit_to_stand_rejects_limitation_transform(self):
        a=np.column_stack([np.linspace(0,2,201),80-75*np.sin(np.linspace(0,np.pi,201))])
        with self.assertRaises(ValueError):transform_motion(a,'sit_to_stand',.7,1.,0)
        with self.assertRaises(ValueError):transform_motion(a,'sit_to_stand',1.,1.,.4)

    def test_sts_is_ineligible_in_every_scenario(self):
        template=read(ROOT/'prepared/templates.json')
        with np.load(ROOT/'prepared/templates.npz',allow_pickle=False) as z:arrays={k:z[k] for k in z.files}
        forward=read(ROOT/'prepared/forward_model.json');noise=read(ROOT/'prepared/noise_calibration.json')
        for category in ['baseline','moderate','severe']:
            _,_,reps,_=simulate_session(category,1,self.config,template['records'],arrays,forward,noise,include_profiles=False)
            ss=[r for r in reps if r['exercise']=='sit_to_stand']
            self.assertTrue(ss)
            self.assertTrue(all(r['movement_label']=='not_modelled' and r['affected']==0 and r['severity_eligible']==0
                                and r['retained_excursion']==1 and r['extra_dwell_s']==0 for r in ss))

    def test_file_level_batch_invariance_and_overwrite_refusal(self):
        with tempfile.TemporaryDirectory(prefix='sutd_v2_check_') as tmp:
            out=Path(tmp)/'single'
            generate('severe',1,1,out)
            self.assertEqual(sha(out/'profiles/V23S0001.csv'),sha(ROOT/'severe_batch_001/profiles/V23S0001.csv'))
            with self.assertRaises(FileExistsError):generate('severe',1,1,out)


if __name__=='__main__':unittest.main()
