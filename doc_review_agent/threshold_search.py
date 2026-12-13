"""Select LightGBM review cutoffs from saved source-separated DEVELOPMENT folds only.
Run at repository root: python find_review_thresholds.py --nested-evaluation
Never edits the app, bundle, CSV, or held-out test split. Requires numpy/pandas/sklearn/joblib/lightgbm.
"""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import uuid

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def validate_frame(frame):
    required = {'split', 'fold_id', 'source_id', 'label', 'donor_id', 'tamper_type'}
    if not required.issubset(frame):
        raise ValueError(f'Missing metadata: {sorted(required - set(frame))}')
    meta = frame.copy()
    if not meta['split'].isin(['development', 'test']).all():
        raise ValueError('Expected split=development or test.')
    meta['fold_id'] = pd.to_numeric(meta['fold_id'], errors='raise')
    if not np.isfinite(meta['fold_id']).all() or not (meta['fold_id'] % 1 == 0).all():
        raise ValueError('fold_id must be a finite integer.')
    meta['fold_id'] = meta['fold_id'].astype(int)
    if not meta['split'].eq('test').equals(meta['fold_id'].eq(-1)) or (meta['fold_id'] < -1).any():
        raise ValueError('Only held-out test rows may have fold_id=-1.')
    if meta['source_id'].isna().any() or meta.groupby('source_id')['fold_id'].nunique().gt(1).any():
        raise ValueError('Missing source ID or a source crosses saved fold boundaries.')
    source_folds = meta.drop_duplicates('source_id').set_index('source_id')['fold_id']
    for _, row in meta.loc[meta['tamper_type'].eq('splice')].iterrows():
        donor = row['donor_id']
        if donor == row['source_id'] or donor not in source_folds or source_folds[donor] != row['fold_id']:
            raise ValueError('Splice donor is missing, identical, or crosses saved fold boundaries.')
    return meta


def make_oof(template, X, y, folds):
    scores = np.full(len(y), np.nan)
    for fold in sorted(np.unique(folds)):
        valid = folds == fold
        train = ~valid
        if len(np.unique(y[train])) != 2 or len(np.unique(y[valid])) != 2:
            raise ValueError('Each training and validation partition must contain both classes.')
        model = clone(template)
        model.fit(X.iloc[np.flatnonzero(train)], y[train])
        classes = list(model.classes_)
        if set(classes) != {0, 1}:
            raise ValueError('Expected class mapping 0=real, 1=fake.')
        scores[valid] = model.predict_proba(X.iloc[np.flatnonzero(valid)])[:, classes.index(1)]
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError('Invalid out-of-fold probabilities.')
    return scores


def actions_for(scores, lower, upper):
    if not 0 <= lower < upper <= 1:
        raise ValueError('Require 0 <= lower < upper <= 1.')
    # Exact boundaries remain in human review, matching the app.
    return np.where(scores < lower, 'approve', np.where(scores > upper, 'reject', 'manual_review'))


def policy_metrics(y, actions):
    y, actions = np.asarray(y), np.asarray(actions)
    fake, real = y == 1, y == 0
    approve, reject, review = actions == 'approve', actions == 'reject', actions == 'manual_review'
    missed = int((fake & approve).sum())
    flagged = int((real & reject).sum())
    return {'n': len(y), 'n_fake': int(fake.sum()), 'n_real': int(real.sum()),
            'fake_approved': missed, 'real_rejected': flagged,
            'fake_approval_rate': missed / fake.sum(), 'real_rejection_rate': flagged / real.sum(),
            'review_count': int(review.sum()), 'review_rate': float(review.mean()),
            'approved_count': int(approve.sum()), 'rejected_count': int(reject.sum()),
            'fake_share_of_approved': float(missed / approve.sum()) if approve.any() else None,
            'real_share_of_rejected': float(flagged / reject.sum()) if reject.any() else None,
            'automatic_coverage': float((~review).mean())}


def search_policies(y, scores, max_fake_approve, max_real_reject, max_review, step):
    if not 0 < step <= 0.5:
        raise ValueError('grid-step must be in (0, .5].')
    grid = np.unique(np.append(np.arange(0, 1, step), 1.0))
    # Cumulative counts make each threshold pair inexpensive to evaluate.
    fs = np.sort(scores[y == 1]); rs = np.sort(scores[y == 0])
    nf, nr, n = len(fs), len(rs), len(scores)
    if not nf or not nr:
        raise ValueError('Need both classes.')
    rows = []
    for i, lower in enumerate(grid[:-1]):
        fa = int(np.searchsorted(fs, lower, side='left'))
        ra = int(np.searchsorted(rs, lower, side='left'))
        for upper in grid[i + 1:]:
            fr = nf - int(np.searchsorted(fs, upper, side='right'))
            rr = nr - int(np.searchsorted(rs, upper, side='right'))
            review = n - fa - ra - fr - rr
            rows.append({'approve_below': float(lower), 'reject_above': float(upper),
                         'fake_approved': fa, 'real_rejected': rr, 'review_count': review,
                         'fake_approval_rate': fa/nf, 'real_rejection_rate': rr/nr,
                         'review_rate': review/n,
                         'feasible': fa/nf <= max_fake_approve and rr/nr <= max_real_reject and review/n <= max_review})
    table = pd.DataFrame(rows)
    table['automatic_errors'] = table['fake_approved'] + table['real_rejected']
    table = table.sort_values(['feasible', 'review_count', 'automatic_errors', 'fake_approved',
                              'approve_below', 'reject_above'],
                             ascending=[False, True, True, True, True, True]).reset_index(drop=True)
    feasible = table.loc[table['feasible']]
    best = None if feasible.empty else feasible.iloc[0].to_dict()
    return table, best


def choose(y, scores, args):
    return search_policies(y, scores, args.max_fake_approve, args.max_real_reject,
                           args.max_review, args.grid_step)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--features-file', type=Path, default=Path('idnet_features.csv'))
    parser.add_argument('--bundle', type=Path, default=Path('id_review_app/models/idnet_bundle.joblib'))
    parser.add_argument('--max-fake-approve', type=float, default=.01,
                        help='Maximum fraction of all development fakes automatically approved (default .01, illustrative).')
    parser.add_argument('--max-real-reject', type=float, default=.01,
                        help='Maximum fraction of all development genuine images automatically rejected (default .01, illustrative).')
    parser.add_argument('--max-review', type=float, default=1., help='Maximum fraction sent to review (default 1.0).')
    parser.add_argument('--grid-step', type=float, default=.01)
    parser.add_argument('--nested-evaluation', action='store_true',
                        help='Evaluate threshold selection on outer development folds using inner source-fold OOF scores.')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    for name in ('max_fake_approve', 'max_real_reject', 'max_review'):
        if not 0 <= getattr(args, name) <= 1:
            parser.error(f'{name} must be in [0,1].')
    if not 0 < args.grid_step <= .5:
        parser.error('grid-step must be in (0,.5].')
    import joblib
    bundle = joblib.load(args.bundle)  # Trusted project export only.
    if bundle.get('model_name', '').lower() != 'lightgbm':
        raise ValueError('Expected your exported LightGBM bundle.')
    expected_hash = bundle.get('training_csv_sha256')
    actual_hash = hashlib.sha256(args.features_file.read_bytes()).hexdigest()
    if expected_hash and actual_hash != expected_hash:
        raise ValueError('Feature CSV differs from the exported model training CSV. Use the matching file/bundle; no thresholds were selected.')
    import sklearn
    if bundle.get('sklearn_version') and bundle['sklearn_version'] != sklearn.__version__:
        raise ValueError('scikit-learn version differs from the saved export. Use its original environment.')
    frame = validate_frame(pd.read_csv(args.features_file))
    dev = frame.loc[frame['split'].eq('development')].copy().reset_index(drop=True)
    # No test feature vectors, labels, or scores are used from this point onward.
    names = bundle['feature_names']
    if len(names) != 295 or set(names) != {c for c in frame if c.startswith('feat_')}:
        raise ValueError('Expected the matching 295-feature team CSV.')
    X = dev[names].apply(pd.to_numeric, errors='raise')
    if not np.isfinite(X.to_numpy()).all():
        raise ValueError('Non-finite development features.')
    y = dev['label'].astype(str).str.strip().str.lower().map(
        {'fake': 1, 'real': 0, 'genuine': 0, '0': 0, '1': 1, '0.0': 0, '1.0': 1})
    if y.isna().any() or set(y.unique()) != {0, 1}:
        raise ValueError('Expected genuine/real=0 and fake=1 labels in development.')
    y = y.to_numpy(dtype=int)
    folds = dev['fold_id'].to_numpy()
    if len(np.unique(folds)) < 3:
        raise ValueError('Need at least three saved development folds.')
    if not pd.Series(y).groupby(dev['source_id']).nunique().eq(2).all():
        raise ValueError('Every development source must have real and fake versions.')
    template = bundle['model']
    output = args.output_dir or Path('threshold_results') / (datetime.now().strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:6])
    output.mkdir(parents=True, exist_ok=False)
    print(f'Development only: {len(y)} rows, {len(np.unique(folds))} saved source folds.', flush=True)
    print('Refitting clones of exported LightGBM settings; the saved model is not modified.', flush=True)
    scores = make_oof(template, X, y, folds)
    pred = scores > .5
    baseline = {'accuracy': float(accuracy_score(y, pred)), 'f1': float(f1_score(y, pred)),
                'roc_auc': float(roc_auc_score(y, scores)),
                'false_negatives': int(((y == 1) & ~pred).sum()),
                'false_positives': int(((y == 0) & pred).sum())}
    print('Default .50 binary OOF results:', json.dumps(baseline), flush=True)
    table, best = choose(y, scores, args)
    table.to_csv(output / 'threshold_candidates.csv', index=False)
    report = {'model_version': bundle.get('model_version'), 'features_sha256': actual_hash,
              'dataset': 'development_only', 'baseline_binary_cutoff_0_5': baseline,
              'constraints': {k: getattr(args, k) for k in ('max_fake_approve', 'max_real_reject', 'max_review')},
              'selection_objective': 'Minimize review volume subject to empirical error constraints; ties prefer fewer automatic errors.',
              'selection_is_not_independent_evaluation': True,
              'score_calibrated': False, 'recommendation': None}
    if best is not None:
        lower, upper = float(best['approve_below']), float(best['reject_above'])
        actions = actions_for(scores, lower, upper)
        report['recommendation'] = {'approve_below': lower, 'reject_above': upper,
                                    'development_selection_metrics': policy_metrics(y, actions)}
        dev['proposed_action'] = actions
        print(f'Candidate: approve < {lower:.2f}; reject > {upper:.2f}; otherwise human review.', flush=True)
        print(json.dumps(report['recommendation']['development_selection_metrics'], indent=2), flush=True)
    else:
        print('NO FEASIBLE POLICY satisfies all constraints on this grid. No cutoffs recommended.', flush=True)
    report['existing_0_2_0_8_development_metrics'] = policy_metrics(y, actions_for(scores, .2, .8))
    dev['fake_score_oof'] = scores
    dev['y_true'] = y
    # Save metadata and scores, not a duplicate of all 295 feature columns.
    audit_cols = [c for c in dev.columns if not c.startswith('feat_')]
    if args.nested_evaluation:
        nested_actions = np.full(len(y), 'manual_review', dtype=object)
        policies = []
        for fold in sorted(np.unique(folds)):
            train, valid = folds != fold, folds == fold
            print(f'Nested threshold evaluation: outer fold {fold}...', flush=True)
            inner_scores = make_oof(template, X.iloc[np.flatnonzero(train)].reset_index(drop=True), y[train], folds[train])
            _, inner_best = choose(y[train], inner_scores, args)
            # scores[valid] already came from a model trained only on this outer training set.
            if inner_best is None:
                policies.append({'fold': int(fold), 'status': 'no_feasible_policy_all_review_fallback'})
            else:
                low, high = float(inner_best['approve_below']), float(inner_best['reject_above'])
                nested_actions[valid] = actions_for(scores[valid], low, high)
                policies.append({'fold': int(fold), 'status': 'selected', 'approve_below': low, 'reject_above': high})
        nested = policy_metrics(y, nested_actions)
        nested['fold_policies'] = policies
        report['nested_development_policy_evaluation'] = nested
        dev['nested_action'] = nested_actions
        audit_cols.append('nested_action')
        print('Nested development evaluation (thresholds chosen without each outer fold):', flush=True)
        print(json.dumps(nested, indent=2), flush=True)
    dev[audit_cols].to_csv(output / 'development_oof_audit.csv', index=False)
    # Strip numpy scalar values before JSON serialization.
    def json_default(value):
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(type(value).__name__)
    (output / 'threshold_report.json').write_text(json.dumps(report, indent=2, default=json_default), encoding='utf-8')
    print(f'Reports: {output.resolve()}', flush=True)
    print('No app settings changed. Test sources were not fitted or scored.', flush=True)
    print('Error limits are empirical, not guarantees. Validate the frozen policy on fresh data; synthetic-data thresholds may not transfer.', flush=True)


if __name__ == '__main__':
    main()
