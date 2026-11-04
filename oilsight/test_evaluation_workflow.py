"""Integration check against existing saved results; no evaluation is rerun."""
import unittest
import torch
from pathlib import Path
from streamlit.testing.v1 import AppTest
from oilsight.registry import BY_KEY
from oilsight.evaluation import audit_test, saved_result


class EvaluationWorkflow(unittest.TestCase):
    def test_saved_evaluation_pages(self):
        if not torch.cuda.is_available():self.skipTest('Saved comparison fixtures were measured on CUDA')
        audit=audit_test()
        if not all(saved_result(BY_KEY[k],audit,'cuda') for k in ['U1','U2','D1','D2','V2_A','V3','ENSEMBLE']):
            self.skipTest('Run the documented one-time official evaluation to generate fixtures')
        app=AppTest.from_file(str(Path(__file__).with_name('app.py')),default_timeout=90).run()
        [r for r in app.radio if r.label=='Navigation'][0].set_value('Model Evaluation').run(timeout=90)
        self.assertFalse(app.exception);self.assertEqual(len(app.metric),5)
        [s for s in app.selectbox if s.label=='Example selection'][0].select('Small ships missed').run(timeout=90)
        self.assertFalse(app.exception)
        app.get('segmented_control')[0].set_value('Official comparisons').run(timeout=90)
        self.assertFalse(app.exception);self.assertEqual(len(app.dataframe[0].value),4)
        self.assertGreaterEqual(len(app.get('download_button')),2)
        [r for r in app.radio if r.label=='Comparison'][0].set_value('Improved Models').run(timeout=90)
        self.assertFalse(app.exception);self.assertEqual(len(app.dataframe[0].value),3)
        app.get('segmented_control')[0].set_value('Training analysis').run(timeout=90)
        self.assertFalse(app.exception)  # The ensemble correctly reports no separate history.
        [s for s in app.selectbox if s.label=='Model group'][0].select('U-Net Models').run(timeout=90)
        self.assertFalse(app.exception)
        self.assertTrue(any('Best checkpoint epoch' in c.value for c in app.caption))


if __name__=='__main__':unittest.main()
