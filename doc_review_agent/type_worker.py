"""ResNet50 type inference, isolated from LightGBM's OpenMP runtime."""
import argparse
import json
from pathlib import Path

from .document_type import MARK

PREPROCESS_ID='gray_rgb_resize224_imagenet_normalize_l2_v1'
LABELS=['drivers_license','national_id','passport']


def prepare(path):
    import cv2
    from PIL import Image
    from torchvision import transforms
    image=cv2.imread(str(path),cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f'Unreadable document: {path}')
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    # Same transform for processed training grayscale images and original color uploads.
    image=Image.fromarray(gray).convert('RGB')
    transform=transforms.Compose([
        transforms.Resize((224,224),antialias=True),transforms.ToTensor(),
        transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    return transform(image)


def predict(model_path,image_path):
    import numpy as np
    import torch
    from torchvision.models import resnet50
    checkpoint=torch.load(model_path,map_location='cpu',weights_only=True)
    if checkpoint.get('format_version')!=1 or checkpoint.get('preprocess_id')!=PREPROCESS_ID:
        raise ValueError('Incompatible document-type checkpoint.')
    if checkpoint.get('class_names')!=LABELS:
        raise ValueError('Expected the three configured document classes.')
    net=resnet50(weights=None)
    net.fc=torch.nn.Identity()
    net.load_state_dict(checkpoint['encoder_state_dict'],strict=True)
    net.eval()
    with torch.inference_mode():
        embedding=net(prepare(image_path).unsqueeze(0))
        embedding=torch.nn.functional.normalize(embedding,p=2,dim=1)
        embedding=(embedding-checkpoint['feature_mean'])/checkpoint['feature_scale']
        logits=embedding@checkpoint['head_weight'].T+checkpoint['head_bias']
        scores=torch.softmax(logits,dim=1)[0].cpu().numpy()
    index=int(np.argmax(scores)); confidence=float(scores[index])
    minimum=float(checkpoint['min_confidence'])
    return {'status':'ok','document_type':LABELS[index] if confidence>=minimum else 'unknown',
            'candidate_document_type':LABELS[index], 'document_type_score':confidence,
            'type_scores':dict(zip(LABELS,map(float,scores))), 'type_score_calibrated':False,
            'type_model_version':checkpoint['model_version'], 'minimum_type_confidence':minimum,
            'note':'Three-class synthetic-benchmark categorizer. Unknown threshold is a heuristic, not validated out-of-distribution detection.'}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',type=Path,required=True);parser.add_argument('--image',type=Path,required=True)
    args=parser.parse_args()
    try:
        result=predict(args.model,args.image)
    except Exception as exc:
        print(MARK+json.dumps({'status':'error','error':f'{type(exc).__name__}: {exc}'}))
        raise SystemExit(1)
    print(MARK+json.dumps(result))


if __name__=='__main__':
    main()
