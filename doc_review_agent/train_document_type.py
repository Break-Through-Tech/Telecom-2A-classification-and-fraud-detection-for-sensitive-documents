"""Train ResNet50 frozen image encoder + multinomial document-type head.
Uses DEVELOPMENT genuine images only. Test rows are never decoded, fitted or scored.
Run at repo root: python -m doc_review_agent.train_document_type
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import uuid

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from .threshold_search import validate_frame
from .type_worker import prepare, PREPROCESS_ID, LABELS


def verify_records(records,root):
    paths=[]
    seen={}
    for _,row in records.iterrows():
        path=Path(row['filepath'])
        if not path.is_absolute():
            path=root/path
        path=path.resolve()
        if root!=path and root not in path.parents:
            raise ValueError(f'Training image outside repository: {path}')
        if not path.is_file():
            raise FileNotFoundError(f'Training image missing: {path}. Restore matching source artifacts.')
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        expected=row.get('artifact_sha256')
        if not isinstance(expected,str) or len(expected)!=64:
            raise ValueError('Missing artifact_sha256 provenance for category training image.')
        if digest!=expected:
            raise ValueError(f'Image hash differs from manifest: {path}')
        if digest in seen and seen[digest]!=row['fold_id']:
            raise ValueError('Duplicate image content crosses document-type validation folds.')
        seen[digest]=row['fold_id']
        paths.append(path)
    return paths


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--features-file',type=Path,default=Path('idnet_features.csv'))
    parser.add_argument('--output',type=Path,default=Path('doc_review_agent/models/doc_type_resnet50.pt'))
    parser.add_argument('--validation-fold',type=int,default=0)
    parser.add_argument('--batch-size',type=int,default=8)
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--min-confidence',type=float,default=.8,
                        help='Heuristic abstention cutoff, not probability calibration or OOD validation.')
    parser.add_argument('--regularization-c',type=float,default=1.)
    args=parser.parse_args()
    if not 0<=args.min_confidence<=1 or args.batch_size<1 or args.threads<1 or args.regularization_c<=0:
        parser.error('Invalid confidence, batch size, thread count, or regularization C.')
    if args.output.exists():
        parser.error(f'Output exists: {args.output}. Choose another --output; existing weights are never overwritten.')
    root=Path.cwd().resolve()
    frame=validate_frame(pd.read_csv(args.features_file))
    labels=frame['label'].astype(str).str.lower().str.strip()
    records=frame.loc[frame['split'].eq('development') & labels.isin(['real','genuine','0','0.0'])].copy()
    if 'document_type' not in records or 'filepath' not in records:
        raise ValueError('Need filepath and document_type metadata.')
    if records['source_id'].duplicated().any():
        raise ValueError('Expected one genuine row per development source.')
    if set(records['document_type'])!=set(LABELS):
        raise ValueError(f'Expected all three categories: {LABELS}')
    folds=records['fold_id'].to_numpy()
    valid=folds==args.validation_fold; train=~valid
    for mask in [valid,train]:
        if set(records.loc[mask,'document_type'])!=set(LABELS):
            raise ValueError('Training and validation partitions must each contain all three categories.')
    paths=verify_records(records,root)
    import torch
    from torchvision.models import resnet50, ResNet50_Weights
    torch.manual_seed(42);torch.set_num_threads(args.threads)
    np.random.seed(42)
    print(f'Extracting ResNet50 embeddings for {len(paths)} DEVELOPMENT genuine images only.',flush=True)
    print('First run downloads ImageNet ResNet50 weights (~100 MB). No fraud CNN weights are used.',flush=True)
    encoder=resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    encoder.fc=torch.nn.Identity();encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)
    embeddings=[]
    for start in range(0,len(paths),args.batch_size):
        batch=torch.stack([prepare(p) for p in paths[start:start+args.batch_size]])
        with torch.inference_mode():
            emb=torch.nn.functional.normalize(encoder(batch),p=2,dim=1).cpu().numpy()
        embeddings.append(emb)
        print(f'Type features: {min(start+args.batch_size,len(paths))}/{len(paths)}',flush=True)
    X=np.concatenate(embeddings); y=np.array([LABELS.index(x) for x in records['document_type']])
    scaler=StandardScaler().fit(X[train])
    head=LogisticRegression(C=args.regularization_c,max_iter=2000,random_state=42)
    head.fit(scaler.transform(X[train]),y[train])
    pred=head.predict(scaler.transform(X[valid]))
    scores=head.predict_proba(scaler.transform(X[valid]))
    accepted=scores.max(axis=1)>=args.min_confidence
    evaluation={'protocol':'saved_development_fold_only_genuine_images',
                'validation_fold':args.validation_fold,'n_train':int(train.sum()),'n_validation':int(valid.sum()),
                'accuracy':float(accuracy_score(y[valid],pred)),
                'classification_report':classification_report(y[valid],pred,labels=list(range(3)),target_names=LABELS,zero_division=0,output_dict=True),
                'confusion_matrix':confusion_matrix(y[valid],pred,labels=list(range(3))).tolist(),
                'confidence_cutoff':args.min_confidence,'accepted_fraction':float(accepted.mean()),
                'accuracy_among_accepted':float(accuracy_score(y[valid][accepted],pred[accepted])) if accepted.any() else None,
                'note':'Single development-fold diagnostic. Test set and tampered images not evaluated. Country/layout may be confounded with category.'}
    print(json.dumps(evaluation,indent=2),flush=True)
    # Fixed hyperparameters then fit one final type head on all development genuine sources.
    scaler=StandardScaler().fit(X)
    head=LogisticRegression(C=args.regularization_c,max_iter=2000,random_state=42).fit(scaler.transform(X),y)
    if list(head.classes_)!=[0,1,2]:
        raise ValueError('Unexpected type head class order.')
    checkpoint={'format_version':1,'architecture':'resnet50_frozen_encoder_logistic_head',
                'preprocess_id':PREPROCESS_ID,'class_names':LABELS,
                'encoder_state_dict':encoder.state_dict(),
                'head_weight':torch.tensor(head.coef_,dtype=torch.float32),
                'head_bias':torch.tensor(head.intercept_,dtype=torch.float32),
                'feature_mean':torch.tensor(scaler.mean_,dtype=torch.float32),
                'feature_scale':torch.tensor(scaler.scale_,dtype=torch.float32),
                'min_confidence':args.min_confidence,'model_version':'doctype_'+uuid.uuid4().hex[:12],
                'training_sources':len(records),'training_csv_sha256':hashlib.sha256(args.features_file.read_bytes()).hexdigest(),
                'created_at':datetime.now(timezone.utc).isoformat()}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    # Exclusive creation to preserve any existing model, even if created while training.
    with args.output.open('xb') as fh:
        torch.save(checkpoint,fh)
    sidecar=args.output.with_suffix('.metadata.json')
    summary={k:v for k,v in checkpoint.items() if k not in ['encoder_state_dict','head_weight','head_bias','feature_mean','feature_scale']}
    summary['development_diagnostic']=evaluation
    with sidecar.open('x',encoding='utf-8') as fh:
        json.dump(summary,fh,indent=2)
    print(f'Saved document-type model: {args.output.resolve()}',flush=True)
    print('This model predicts category, not authenticity. No held-out test images were read.',flush=True)


if __name__=='__main__':
    main()
