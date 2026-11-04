import unittest
import numpy as np
from oil_candidate_review import decisions, region_stats, eligible


class CandidateTests(unittest.TestCase):
    def test_threshold_does_not_suppress_confident_tiny_oil(self):
        prob=np.zeros((5,9,9),np.float32);prob[0]=.9;prob[1]=.1
        prob[0,4,4]=.1;prob[1,4,4]=.9
        ids=decisions(prob,{'threshold':.3,'postprocess':'holes8'})
        self.assertEqual(ids[4,4],1)
        self.assertEqual((ids==1).sum(),1)

    def test_small_region_loss_is_detected(self):
        target=np.zeros((12,12),np.uint8);target[2:4,2:4]=1
        reference=target.copy();ids=np.zeros_like(target)
        hits,total,lost=region_stats(ids,target,reference)
        self.assertEqual((hits,total,lost),(0,4,1))

    def test_precision_gain_cannot_hide_recall_loss(self):
        baseline={'oil_recall':.73,'oil_precision':.66,'miou':.62,'iou':[.95,.53,.47,.37,.76]}
        candidate={**baseline,'oil_recall':.72,'oil_precision':.8}
        guards={'precision_drop_max':.02,'miou_drop_max':.01,'sea_land_iou_drop_max':.02}
        self.assertFalse(eligible(candidate,baseline,.7,.7,0,guards))
        self.assertFalse(eligible(baseline,baseline,.7,.7,1,guards))
        self.assertTrue(eligible(baseline,baseline,.7,.7,0,guards))


if __name__=='__main__':unittest.main()
