"""Exporter split-isolation check with a real sklearn model and synthetic features."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import id_review_app.export_model as export_model

class ExportTests(unittest.TestCase):
    def test_fits_only_development(self):
        import joblib
        import numpy as np
        import pandas as pd
        from sklearn.linear_model import LogisticRegression
        from id_review_app.core import sha256_file
        names=[f'feat_team_synthetic_{i}' for i in range(295)]
        X=pd.DataFrame([[float(i%2)]+[0.]*294 for i in range(6)],columns=names)
        # The reserved rows are deliberately very different; they must not affect fit.
        X.loc[4:]=999.
        y=pd.Series([0,1,0,1,0,1])
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'config.py').write_text('# synthetic config')
            (root/'extract-features.py').write_text('# synthetic extractor')
            csv=root/'idnet_features.csv';csv.write_text('synthetic feature source')
            image=root/'sample.png';image.write_bytes(b'synthetic')
            meta=pd.DataFrame(dict(filepath=[str(image)]*6,
                artifact_sha256=[sha256_file(image)]*6,document_type=['id']*6,
                split=['development']*4+['test']*2,feature_profile=['team']*6,
                feature_schema=['team_reference_v2_team']*6))
            trainer=types.SimpleNamespace(load_features=lambda *a:(X,y,meta),
                build_models=lambda:{'Test':LogisticRegression(C=.1,random_state=42)})
            extractor=types.SimpleNamespace(GENERATED_MANIFEST_PATH='unused',
                extract_team_features=lambda color:{name:0. for name in names},
                _team_color_lookup=lambda verification,path:{str(image):dict(filepath=str(image),artifact_sha256=sha256_file(image))})
            cv=types.ModuleType('cv2');cv.IMREAD_COLOR=1;cv.imread=lambda *args:np.zeros((256,300,3),np.uint8)
            def load(path,name):return trainer if name=='_id_review_trainer' else extractor
            with patch.dict(sys.modules,{'cv2':cv}),patch.object(export_model,'load_project_module',load),contextlib.redirect_stdout(io.StringIO()):
                export_model.export(root,csv,root/'model.joblib','Test')
            bundle=joblib.load(root/'model.joblib')
            reference=LogisticRegression(C=.1,random_state=42).fit(X.iloc[:4],y.iloc[:4])
            np.testing.assert_allclose(bundle['model'].coef_,reference.coef_)
            np.testing.assert_allclose(bundle['model'].intercept_,reference.intercept_)
            self.assertEqual(bundle['training_rows'],4)
            self.assertEqual(bundle['feature_names'],names)
            self.assertFalse(bundle['score_calibrated'])

if __name__=='__main__':unittest.main()
