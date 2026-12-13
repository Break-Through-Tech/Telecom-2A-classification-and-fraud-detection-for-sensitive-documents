"""Select and activate fraud review thresholds; does NOT calibrate probabilities.
Run from repo root: python -m doc_review_agent.calibrate_thresholds
Optional: --max-fake-approve .01 --max-real-reject .01 --max-review .5
"""
import json
import os
from pathlib import Path
import sys
import uuid
from datetime import datetime
from . import threshold_search
from .policy import load_policy


def main():
    # Reuse the tested OOF/nested threshold search. Always require nested evaluation.
    supplied=sys.argv[1:]
    if any(x == '--output-dir' or x.startswith('--output-dir=') for x in supplied):
        raise ValueError('This wrapper manages its own output folder; use threshold_search directly for custom outputs.')
    output=Path('doc_review_agent/calibration_runs')/(datetime.now().strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:6])
    sys.argv=[sys.argv[0], *supplied, '--nested-evaluation', '--output-dir', str(output)]
    threshold_search.main()
    report=json.loads((output/'threshold_report.json').read_text(encoding='utf-8'))
    if not report.get('recommendation'):
        print('No feasible policy. Existing active thresholds were not changed.')
        return
    # Require a real export provenance hash for activating thresholds.
    if not report.get('features_sha256') or not report.get('model_version'):
        raise ValueError('Cannot activate thresholds without model/data provenance.')
    nested=report['nested_development_policy_evaluation']
    limits=report['constraints']
    checks=[('fake_approval_rate','max_fake_approve'),('real_rejection_rate','max_real_reject'),('review_rate','max_review')]
    failed=[metric for metric,limit in checks if nested[metric]>limits[limit]]
    report['activation_check']={'nested_targets_met':not failed,'failed_metrics':failed,
                                'note':'Development diagnostics only; not a real-world performance guarantee.'}
    (output/'threshold_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    if failed:
        print('Candidate policy did NOT meet its targets in nested development testing: '+', '.join(failed))
        print('Existing active policy was not changed. Review threshold_report.json and choose appropriate constraints before rerunning.')
        return
    target=Path('doc_review_agent/models/review_policy.json')
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        backup=output/'previous_active_policy.json'
        backup.write_bytes(target.read_bytes())
    temporary=target.with_name('review_policy.'+uuid.uuid4().hex+'.tmp')
    try:
        temporary.write_text(json.dumps(report,indent=2),encoding='utf-8')
        os.replace(temporary,target)
    finally:
        temporary.unlink(missing_ok=True)
    print(f'Activated version-bound policy: {target.resolve()}')
    print('Restart the app. Check nested error rates and review workload before relying on this policy.')
    nested=report['nested_development_policy_evaluation']
    limits=report['constraints']
    checks=[('fake_approval_rate','max_fake_approve'),('real_rejection_rate','max_real_reject'),('review_rate','max_review')]
    if any(nested[metric]>limits[limit] for metric,limit in checks):
        print('NOTICE: one or more error/workload targets were exceeded in nested development evaluation. Empirical selection limits are not guarantees.')


if __name__=='__main__':
    main()
