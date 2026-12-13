"""Optional ResNet50 document-type head; runs in a separate process from LightGBM."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent.parent
TYPE_MODEL=Path(os.environ.get('DOC_TYPE_MODEL',ROOT/'doc_review_agent/models/doc_type_resnet50.pt'))
MARK='@@DOC_TYPE_JSON@@'


def categorize(path):
    model=TYPE_MODEL if TYPE_MODEL.is_absolute() else ROOT/TYPE_MODEL
    if not model.is_file():
        return {'status':'unavailable','document_type':'unknown',
                'error':'Document-type model missing. Run python -m doc_review_agent.train_document_type first.'}
    try:
        proc=subprocess.run([sys.executable,'-m','doc_review_agent.type_worker','--model',str(model),'--image',str(path)],
                            cwd=ROOT,capture_output=True,text=True,timeout=180)
        for line in reversed(proc.stdout.splitlines()):
            if line.startswith(MARK):
                result=json.loads(line[len(MARK):])
                if proc.returncode != 0 or result.get('status')!='ok':
                    return {'status':'error','document_type':'unknown','error':result.get('error','Type worker failed')}
                return result
        return {'status':'error','document_type':'unknown',
                'error':f'Type worker failed: {proc.stderr[-500:]}'}
    except Exception as exc:
        return {'status':'error','document_type':'unknown','error':str(exc)}
