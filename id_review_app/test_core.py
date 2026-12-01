"""python -m unittest discover -s id_review_app -p "test_*.py" -v"""
import json
import io
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import id_review_app.core as core


class AgentTests(unittest.TestCase):
    def agent(self, score, decision, reason, invalid_tool=False, no_tool=False, error=False):
        calls=[]
        def classifier():
            calls.append('classifier')
            if error:
                raise ValueError('Bad image')
            return dict(fake_score=score, model_name='Test', model_version='v1', feature_count=295)
        def chat(payload):
            if 'tools' in payload:
                if no_tool:
                    return {'message': {'role': 'assistant', 'content': 'I think genuine'}}
                upload_id = payload['tools'][0]['function']['parameters']['properties']['upload_id']['enum'][0]
                return {'message': {'role': 'assistant', 'content': '', 'tool_calls': [
                    {'function': {'name': 'classify_document', 'arguments': {'upload_id': 'wrong' if invalid_tool else upload_id}}}]}}
            self.assertTrue(any(m['role']=='tool' for m in payload['messages']))
            self.assertEqual(payload['format'], core.FINAL_SCHEMA)
            return {'message': {'role': 'assistant', 'content': json.dumps(dict(decision=decision, reason=reason))}}
        result = core.run_agent(classifier, .35, .65, chat=chat)
        return result, calls

    def test_routes(self):
        for score, decision, reason in [(.2,'genuine','below_review_band'),(.8,'fake','above_review_band'),(.5,'human_review','inside_review_band'),(.35,'human_review','inside_review_band'),(.65,'human_review','inside_review_band')]:
            result,calls=self.agent(score,decision,reason)
            self.assertEqual(result['decision'],decision)
            self.assertIsNone(result['error'])
            self.assertEqual(calls,['classifier'])
            self.assertEqual(result['classifier']['fake_score'],score)

    def test_cannot_override_middle(self):
        result,_=self.agent(.5,'genuine','below_review_band')
        self.assertEqual(result['decision'],'human_review')
        self.assertIn('conflicted',result['error'])
        self.assertEqual(result['classifier']['fake_score'],.5)

    def test_additional_review(self):
        result,_=self.agent(.1,'human_review','additional_review')
        self.assertEqual(result['decision'],'human_review')
        self.assertIsNone(result['error'])

    def test_invalid_tool_id(self):
        result,calls=self.agent(.8,'fake','above_review_band',invalid_tool=True)
        self.assertEqual(result['decision'],'human_review')
        self.assertIsNone(result['classifier'])
        self.assertEqual(calls,[])

    def test_no_tool_no_score(self):
        result,calls=self.agent(.8,'fake','above_review_band',no_tool=True)
        self.assertEqual(result['decision'],'human_review')
        self.assertIsNone(result['classifier'])
        self.assertEqual(calls,[])

    def test_classifier_error(self):
        result,_=self.agent(.8,'fake','above_review_band',error=True)
        self.assertEqual(result['decision'],'human_review')
        self.assertIsNone(result['classifier'])
        self.assertIn('Bad image',result['error'])

    def test_bad_thresholds(self):
        for score,lo,hi in [(float('nan'),.3,.6),(.5,.7,.3),(.5,-.2,.6),(.5,.5,.5),(1.2,.3,.6)]:
            with self.assertRaises(ValueError):core.decision_for_score(score,lo,hi)

    def test_remote_ollama_rejected(self):
        with self.assertRaises(ValueError):core.ollama_json('https://example.com','/api/chat',{})

    def test_review_queue(self):
        with tempfile.TemporaryDirectory() as tmp:
            outcome={'decision':'human_review','classifier':{'fake_score':.5}}
            row=core.save_review_case(tmp,b'original image bytes',outcome)
            self.assertEqual((Path(tmp)/row['image_file']).read_bytes(),b'original image bytes')
            self.assertEqual(len(core.list_review_cases(tmp)),1)
            core.resolve_case(tmp,row['case_id'],'inconclusive','Needs another reviewer')
            saved=core.list_review_cases(tmp)[0]
            self.assertEqual(saved['status'],'reviewed')
            self.assertEqual(saved['reviewer_verdict'],'inconclusive')
            with self.assertRaises(ValueError):core.resolve_case(tmp,'../oops','fake','')


class InferenceTests(unittest.TestCase):
    @staticmethod
    def image_bytes():
        from PIL import Image
        stream=io.BytesIO()
        Image.new('RGB',(300,256),'white').save(stream,format='PNG')
        return stream.getvalue()

    def test_upload_validation(self):
        self.assertEqual(core.validate_upload(self.image_bytes()), (300,256))
        with self.assertRaises(ValueError):core.validate_upload(b'not an image')

    def test_feature_order_and_fake_class_mapping(self):
        import types
        from unittest.mock import patch
        import numpy as np
        cv=types.ModuleType('cv2');cv.IMREAD_COLOR=1
        cv.imdecode=lambda array,mode:np.zeros((256,300,3),np.uint8)
        names=['feat_team_b','feat_team_a']
        class Extractor:
            @staticmethod
            def extract_team_features(image):
                return {'feat_team_a':1.,'feat_team_b':2.}
        class Model:
            classes_=np.array([1,0])
            def predict_proba(self,frame):
                self.assertions=list(frame.columns),frame.iloc[0].tolist()
                return np.array([[.8,.2]])
        model=Model()
        bundle=dict(feature_names=names,model=model,model_name='test',model_version='v1')
        with patch.dict(sys.modules,{'cv2':cv}):
            result=core.classify_image(self.image_bytes(),bundle,Extractor())
        self.assertEqual(model.assertions,(names,[2.,1.]))
        self.assertEqual(result['fake_score'],.8)

    def test_missing_feature_rejected(self):
        import types
        from unittest.mock import patch
        import numpy as np
        cv=types.ModuleType('cv2');cv.IMREAD_COLOR=1
        cv.imdecode=lambda *args:np.zeros((256,300,3),np.uint8)
        extractor=types.SimpleNamespace(extract_team_features=lambda image:{'feat_wrong':1})
        with patch.dict(sys.modules,{'cv2':cv}), self.assertRaises(ValueError):
            core.classify_image(self.image_bytes(),{'feature_names':['feat_right']},extractor)

if __name__=='__main__':unittest.main()
