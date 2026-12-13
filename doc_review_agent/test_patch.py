"""Run: python -m unittest doc_review_agent.test_patch -v
No real model, image dataset, training, or Ollama required for core tests.
Optional PyTorch/OpenCV smoke test runs only when those packages are installed.
"""
import importlib.util
import json
import os
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from . import tools
from .policy import load_policy,decide
from .threshold_search import search_policies, actions_for, policy_metrics
from .document_type import categorize


def policy_fixture():
    return {'model_version':'fixture','features_sha256':'abc','dataset':'development_only',
            'recommendation':{'approve_below':.2,'reject_above':.8},
            'nested_development_policy_evaluation':{'n':10}}


class PatchTests(unittest.TestCase):
    def test_policy_bound_to_bundle(self):
        bundle={'model_version':'fixture','training_csv_sha256':'abc'}
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'policy.json';path.write_text(json.dumps(policy_fixture()))
            p=load_policy(bundle,path)
            self.assertEqual(decide(.1,p),'approve')
            self.assertEqual(decide(.2,p),'manual_review')
            self.assertEqual(decide(.8,p),'manual_review')
            self.assertEqual(decide(.9,p),'reject')
            for invalid in [float('nan'),-1,2]:
                with self.assertRaises(ValueError):decide(invalid,p)
            with self.assertRaisesRegex(ValueError,'different model'):
                load_policy({**bundle,'model_version':'other'},path)
            with self.assertRaisesRegex(ValueError,'training data'):
                load_policy({**bundle,'training_csv_sha256':'other'},path)

    def test_no_policy_requires_review(self):
        self.assertEqual(tools.decide(.01),'manual_review')
        self.assertEqual(tools.decide(.99),'manual_review')

    def test_integration_and_type_escalation(self):
        base=dict(fake_score=.95,model_name='LightGBM',model_version='fixture',feature_count=295,image_width=256,image_height=256)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'image.png';path.write_bytes(b'fixture')
            with patch.object(tools,'ALLOWED_ROOTS',[Path(d)]), \
                 patch.object(tools,'_load_classifier',return_value=({},None)), \
                 patch.object(tools,'classify_image',return_value=base), \
                 patch.object(tools,'load_policy',return_value={'lower':.2,'upper':.8,'policy_file':'fixture'}), \
                 patch.object(tools,'categorize',return_value={'status':'ok','document_type':'national_id'}) as category:
                r=tools.classify_document(path)
                self.assertEqual(r['decision'],'reject')
                self.assertEqual(r['document_type'],'national_id')
                self.assertEqual(r['fake_probability'],.95)
                category.return_value={'status':'ok','document_type':'unknown','candidate_document_type':'passport'}
                self.assertEqual(tools.classify_document(path)['decision'],'manual_review')
                category.return_value={'status':'unavailable','document_type':'unknown','error':'weights missing'}
                self.assertEqual(tools.classify_document(path)['decision'],'manual_review')

    def test_threshold_search_direct_count_equivalence(self):
        y=np.array([0,0,0,1,1,1]);scores=np.array([.01,.2,.7,.3,.8,.99])
        table,best=search_policies(y,scores,0,0,1,.1)
        self.assertIsNotNone(best)
        for row in table.to_dict('records'):
            direct=policy_metrics(y,actions_for(scores,row['approve_below'],row['reject_above']))
            self.assertEqual(row['fake_approved'],direct['fake_approved'])
            self.assertEqual(row['real_rejected'],direct['real_rejected'])
            self.assertEqual(row['review_count'],direct['review_count'])
        _,best=search_policies(np.array([0,1]),np.array([.5,.5]),0,0,0,.1)
        self.assertIsNone(best)

    def test_failed_nested_targets_do_not_replace_active_policy(self):
        from . import calibrate_thresholds
        import contextlib
        import io
        with tempfile.TemporaryDirectory() as temp:
            old=Path.cwd()
            try:
                os.chdir(temp)
                target=Path('doc_review_agent/models/review_policy.json')
                target.parent.mkdir(parents=True)
                target.write_text('existing active policy')
                def fake_search():
                    out=Path(sys.argv[sys.argv.index('--output-dir')+1])
                    out.mkdir(parents=True)
                    report=policy_fixture()
                    report['constraints']={'max_fake_approve':.01,'max_real_reject':.01,'max_review':1.}
                    report['nested_development_policy_evaluation']={'fake_approval_rate':.1,'real_rejection_rate':0.,'review_rate':.5}
                    (out/'threshold_report.json').write_text(json.dumps(report))
                with patch.object(sys,'argv',['calibrate']), \
                     patch.object(calibrate_thresholds.threshold_search,'main',side_effect=fake_search), \
                     contextlib.redirect_stdout(io.StringIO()):
                    calibrate_thresholds.main()
                self.assertEqual(target.read_text(),'existing active policy')
                report=json.loads(next(Path('doc_review_agent/calibration_runs').glob('*/threshold_report.json')).read_text())
                self.assertFalse(report['activation_check']['nested_targets_met'])
            finally:
                os.chdir(old)

    def test_missing_type_model_no_torch_required(self):
        with patch('doc_review_agent.document_type.TYPE_MODEL',Path('/missing/model.pt')):
            self.assertEqual(categorize('unused.png')['status'],'unavailable')

    @unittest.skipUnless(all(importlib.util.find_spec(x) for x in ['torch','torchvision','cv2']),
                         'Optional PyTorch/Torchvision/OpenCV runtime not installed')
    def test_resnet_inference_tensor_and_preprocessing_smoke(self):
        import torch
        from torchvision.models import resnet50
        from PIL import Image
        from .type_worker import predict,prepare,PREPROCESS_ID,LABELS
        torch.set_num_threads(2)
        net=resnet50(weights=None);net.fc=torch.nn.Identity()
        checkpoint={'format_version':1,'preprocess_id':PREPROCESS_ID,'class_names':LABELS,
                    'encoder_state_dict':net.state_dict(),
                    'head_weight':torch.zeros(3,2048),'head_bias':torch.tensor([0.,0.,5.]),
                    'feature_mean':torch.zeros(2048),'feature_scale':torch.ones(2048),
                    'min_confidence':.8,'model_version':'fixture'}
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'sample.png';Image.new('RGB',(300,260),'white').save(path)
            self.assertEqual(tuple(prepare(path).shape),(3,224,224))
            with patch('torch.load',return_value=checkpoint):
                r=predict('fixture.pt',path)
            self.assertEqual(r['document_type'],'passport')
            self.assertAlmostEqual(sum(r['type_scores'].values()),1.,places=5)


if __name__=='__main__':unittest.main()
