r"""Conservative cleanup for the audited IDNet repository.
Preview: python cleanup_repo.py
Apply:   python cleanup_repo.py --apply
Moves selected UNTRACKED old app/installers to a sibling backup, appends ignore rules,
and never deletes data, models, tracked files, or changes the Git index.
"""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import uuid

CANDIDATES=(
    'agent_resnet50_lightgbm_thresholds_v2','apply_lightgbm_patch.py',
    'install_lightgbm_app.py','lightgbm_agent','README.txt',
    'requirements-agent-lightgbm.txt','requirements-lightgbm.txt',
    'repo_cleanup_review','repo_audit','__pycache__',
)
MARKER='# BEGIN IDNet local-output cleanup rules'
RULES='''# BEGIN IDNet local-output cleanup rules
# Local datasets: keep working copies; does not affect already tracked files.
/data/files-archive
/data/files-archive.file
/idnet_raw/
/idnet_sample/
/idnet_processed/
/idnet_sample_compressed/
# Reproducibility artifacts: preserve exact copies outside Git before deleting.
/idnet_features*.csv
/sample_manifest.csv
/generated_manifest.csv
/lossless_manifest.csv
/idnet_processed_manifest.csv
/archived-files/*.csv
/archived-files/original-features/*.csv
/original-features/
# Environments and caches
.venv/
.venv-*/
__pycache__/
*.py[cod]
.pytest_cache/
.ipynb_checkpoints/
# Local credentials and machine files
.env
.env.*
!.env.example
kaggle.json
desktop.ini
Thumbs.db
.DS_Store
# Trained weights: keep locally, distribute with version/checksum instructions.
*.pt
*.pth
*.ckpt
*.joblib
*.pkl
*.onnx
# New application runtime files. Keep source, policy.py, and tests tracked.
/doc_review_agent/uploads/
/doc_review_agent/runs/
/doc_review_agent/code_backups/
/doc_review_agent/patch_backups/
/doc_review_agent/calibration_runs/
/lightgbm_agent/uploads/
/lightgbm_agent/runs/
/agent/uploads/
/agent/runs/
/agent/workspaces/
/agent/models/
/id_review_app/review_queue/
# Repeated plots/audits; commit selected figures under results/ instead.
/feature_importance_plots/
/threshold_results/
/repo_audit/
# END IDNet local-output cleanup rules
'''


def git(root,*args):
    p=subprocess.run(['git','-C',str(root),*args],capture_output=True)
    if p.returncode:raise RuntimeError(p.stderr.decode('utf-8',errors='replace').strip())
    return p.stdout


def inspect(repo):
    root=Path(git(repo,'rev-parse','--show-toplevel').decode().strip()).resolve()
    if not (root/'doc_review_agent/tools.py').is_file() or not (root/'config.py').is_file():
        raise ValueError('Expected the audited repository containing doc_review_agent/tools.py and config.py.')
    tracked=[x for x in git(root,'ls-files','-z').decode('utf-8',errors='replace').split('\0') if x]
    moves=[];skips=[]
    here=Path(__file__).resolve()
    for name in CANDIDATES:
        path=root/name
        if not path.exists() and not path.is_symlink():continue
        if path.is_symlink() or getattr(path,'is_junction',lambda:False)():
            skips.append({'path':name,'reason':'symlink or junction'});continue
        if any(x==name or x.startswith(name+'/') for x in tracked):
            skips.append({'path':name,'reason':'contains tracked files'});continue
        if path==here or path in here.parents:
            skips.append({'path':name,'reason':'contains this running cleanup script'});continue
        moves.append(name)
    ignore=root/'.gitignore'
    if ignore.is_symlink():raise ValueError('Refusing to edit a symlinked .gitignore.')
    before=ignore.read_bytes() if ignore.exists() else b''
    before.decode('utf-8-sig')
    append=MARKER.encode() not in before
    return root,moves,skips,before,append


def clean(repo,apply=False):
    root,moves,skips,before,append=inspect(repo)
    print('Repository:',root)
    print('Proposed archive moves (NOT deletions):')
    for name in moves:print('  '+name)
    if not moves:print('  None')
    print('Append .gitignore rules:',append)
    for item in skips:print('Skipped:',item['path'],'-',item['reason'])
    print('Preserved: data/, idnet_sample/, doc_review_agent/, id_review_app/, agent/,')
    print('           deep learning algorithms/, archived CSVs, requirements.txt, .venv, and all model weights.')
    if not apply:
        print('PREVIEW ONLY. Re-run with --apply to archive the listed paths and append ignore rules.')
        return None
    if not moves and not append:
        print('Nothing to change.');return None
    backup=root.parent/(root.name+'-cleanup-backup-'+datetime.now().strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:6])
    backup.mkdir()
    (backup/'gitignore.before').write_bytes(before)
    manifest={'repo':str(root),'backup':str(backup),'moved':[], 'skipped':skips,
              'gitignore_previously_existed':(root/'.gitignore').exists(),
              'gitignore_appended':False,'status':'in_progress'}
    record=backup/'cleanup_manifest.json'
    def save():record.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    save()
    try:
        for name in moves:
            shutil.move(str(root/name),str(backup/name))
            manifest['moved'].append(name);save()
        if append:
            extra=(b'' if not before or before.endswith(b'\n') else b'\n')+b'\n'+RULES.encode('utf-8')
            with (root/'.gitignore').open('ab') as f:f.write(extra)
            manifest['gitignore_appended']=True;save()
        manifest['status']='complete';save()
    except Exception:
        manifest['status']='partial_failure';save()
        print('Cleanup stopped; preserved files and completed moves are recorded at:',record)
        raise
    print('Backup:',backup)
    print('No data/model deletion, staging, commits, or Git-history changes performed.')
    print('Next: git status --short; git diff -- .gitignore requirements.txt')
    print('Stop/restart Streamlit before checking the app if an old app was running.')
    return backup


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--repo',type=Path,default=Path.cwd());p.add_argument('--apply',action='store_true')
    a=p.parse_args()
    try:clean(a.repo,a.apply)
    except (OSError,ValueError,RuntimeError) as exc:p.exit(1,str(exc)+'\n')


if __name__=='__main__':main()
