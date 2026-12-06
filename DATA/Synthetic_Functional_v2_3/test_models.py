"""Check numerical classifier behaviour, serialization and unsupported-head routing."""
import json
import unittest
import numpy as np
from demo_models import fit,predict,metrics,routed_predictions,weights,EXERCISES,SEVERITIES

class ModelTests(unittest.TestCase):
    def data(self):
        records=[]
        for label,center in zip(EXERCISES,[-3.,0.,3.]):
            for donor in ['P01','P02']:
                for offset in [-.1,0.,.1]:
                    records.append({'exercise':label,'donor_person_id':donor,'is_synthetic':1,'x':center+offset})
        return records

    def test_softmax_learning_and_json_roundtrip(self):
        rr=self.data();model=fit(rr,'exercise',EXERCISES,['x'])
        predicted,p=predict(json.loads(json.dumps(model)),rr)
        self.assertEqual(predicted,[r['exercise'] for r in rr])
        np.testing.assert_allclose(p.sum(axis=1),1,atol=1e-12)
        self.assertTrue(np.isfinite(p).all() and np.all(p>=0))

    def test_weights_balance_donors_despite_duplicate_rows(self):
        rr=self.data();rr+=rr[:3]*20;w=weights(rr,'exercise')
        for donor in ['P01','P02']:
            self.assertAlmostEqual(sum(v for r,v in zip(rr,w) if r['donor_person_id']==donor),.5)

    def test_sts_routing_does_not_invent_severity(self):
        rr=self.data();model=fit(rr,'exercise',EXERCISES,['x'])
        result=routed_predictions({'exercise':model,'severity':{}},[rr[-1]])[0]
        self.assertEqual(result['predicted_exercise'],'sit_to_stand')
        self.assertEqual(result['predicted_movement_label'],'not_modelled')
        self.assertIsNone(result['severity_probability_severe'])

    def test_abstention_counts_as_error(self):
        result=metrics(SEVERITIES,['baseline','not_modelled','severe'],SEVERITIES)
        self.assertAlmostEqual(result['accuracy'],2/3)
        self.assertEqual(result['recall_by_class']['moderate'],0)

if __name__=='__main__':unittest.main()
