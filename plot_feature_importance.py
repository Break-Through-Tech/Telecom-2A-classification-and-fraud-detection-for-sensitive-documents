"""Plot importance from the existing LightGBM export; no training or test scoring.
Run at the repository root: python plot_feature_importance.py
Requires your model's working venv plus matplotlib/pandas/numpy/joblib/lightgbm.
"""
import argparse
from datetime import datetime
from pathlib import Path
import uuid

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

NAVY = '#FFFFFF'
BLUE = '#5A728E'
LIME = "#5079D2"
WHITE = "#18182C"
STATS = ['maximum', 'minimum', 'standard deviation', 'range', 'max robust anomaly', 'top-3 robust anomaly mean']
FINE = ['residual noise', 'JPEG error Q90', 'JPEG error Q75', 'sharpness', 'denoised sharpness', 'JPEG grid strength']
COARSE = ['residual noise', 'JPEG error Q90', 'sharpness', 'LBP texture distance', 'HOG direction distance', 'LAB color deviation']


def describe(name):
    """Descriptions match the team's reference 295-feature extractor ordering."""
    for prefix, groups, grid in [('feat_team_anomaly_fine_', FINE, '16x16'),
                                 ('feat_team_anomaly_', COARSE, '8x8*')]:
        if name.startswith(prefix):
            try:
                index = int(name[len(prefix):])
                if 0 <= index < len(groups)*6:
                    return f'{groups[index//6]}: {STATS[index%6]} ({grid})'
            except ValueError:
                pass
    return name.removeprefix('feat_team_')


def get_importance(bundle, kind):
    if not isinstance(bundle, dict) or not {'model', 'feature_names'}.issubset(bundle):
        raise ValueError('Expected the project-exported bundle with model and feature_names.')
    model = bundle['model']
    if not hasattr(model, 'booster_'):
        raise ValueError('Expected a fitted LightGBM classifier, not a CNN or another model.')
    names = list(bundle['feature_names'])
    values = np.asarray(model.booster_.feature_importance(importance_type=kind), dtype=float)
    if len(values) != len(names) or len(set(names)) != len(names):
        raise ValueError('Feature names do not match the saved model.')
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('Invalid model importance values.')
    frame = pd.DataFrame({'feature': names, 'importance': values})
    frame['importance_percent'] = values / values.sum()*100 if values.sum() else 0.
    frame['description'] = frame['feature'].map(describe)
    return frame.sort_values(['importance', 'feature'], ascending=[False, True]).reset_index(drop=True)


def style(ax):
    ax.set_facecolor(NAVY)
    ax.tick_params(colors=WHITE, labelsize=10)
    ax.xaxis.label.set_color(WHITE)
    ax.yaxis.label.set_color(WHITE)
    ax.title.set_color(WHITE)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_axisbelow(True)


def save_charts(frame, output, kind, top, model_name, labels):
    top_frame = frame.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(14, max(6, len(top_frame)*.43)), facecolor=NAVY)
    style(ax)
    tick_labels = top_frame['description'] if labels == 'description' else top_frame['feature']
    bars = ax.barh(np.arange(len(top_frame)), top_frame['importance_percent'],
                   color=[LIME if index == len(top_frame)-1 else BLUE for index in range(len(top_frame))], height=.72)
    ax.set_yticks(np.arange(len(top_frame)), tick_labels)
    for bar, value in zip(bars, top_frame['importance_percent']):
        ax.text(bar.get_width() + .15, bar.get_y() + bar.get_height()/2,
                f'{value:.1f}%', color=WHITE, va='center', fontsize=9)
    ax.set_xlim(0, max(float(top_frame['importance_percent'].max())*1.22, 1))
    ax.set_xlabel(f'Share of total {kind} importance (%)')
    ax.set_title(f'{model_name}: top {len(top_frame)} features', fontsize=19, pad=18)
    ax.grid(axis='x', alpha=.15, color=WHITE)
    fig.text(.02,.015, 'Importance describes model use, not whether a feature increases or decreases the fake score.', color=WHITE, fontsize=9)
    fig.tight_layout(rect=[0,.04,1,1])
    for ext in ('png','svg'):
        fig.savefig(output/f'top_features_{kind}.{ext}', dpi=220, facecolor=NAVY)
    plt.close(fig)

    positive = frame.loc[
    frame["importance"] > 0, "importance_percent"
    ]

    hist_max = 3.0
    bins = np.linspace(0, hist_max, 61)  # 60 buckets, each 0.05%
    outside = int((positive > hist_max).sum())
    zero_count = int(frame["importance"].eq(0).sum())

    fig, ax = plt.subplots(figsize=(10, 6), facecolor=NAVY)
    style(ax)

    ax.hist(
        positive,
        bins=bins,
        color=LIME,
        edgecolor=NAVY,
        linewidth=0.5,
    )

    ax.set_xlim(0, hist_max)
    ax.set_xticks(np.arange(0, hist_max + 0.25, 0.25))
    ax.set_title(
        f"{model_name}: feature importance — zoomed view",
        fontsize=17,
        pad=18,
    )
    ax.set_xlabel(f"Share of total {kind} importance (%)")
    ax.set_ylabel("Number of features")
    ax.grid(axis="y", alpha=0.15, color=WHITE)

    ax.text(
        0.98, 0.95,
        f"{outside} features above {hist_max:g}% outside view\n"
        f"{zero_count} zero-importance features excluded",
        transform=ax.transAxes,
        ha="right",
        va="top",
        color=WHITE,
        fontsize=10,
    )

    fig.tight_layout()

    for ext in ("png", "svg"):
        fig.savefig(
            output / f"importance_histogram_{kind}.{ext}",
            dpi=220,
            facecolor=NAVY,
        )

    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--bundle',type=Path,default=Path('id_review_app/models/idnet_bundle.joblib'))
    parser.add_argument('--top',type=int,default=20)
    parser.add_argument('--importance-type',choices=['gain','split'],default='gain')
    parser.add_argument('--labels',choices=['feature','description'],default='feature')
    parser.add_argument('--output-dir',type=Path)
    args=parser.parse_args()
    if args.top < 1:
        parser.error('--top must be at least 1.')
    if not args.bundle.is_file():
        parser.error(f'Bundle missing: {args.bundle.resolve()}. Use --bundle to specify its actual path.')
    bundle=joblib.load(args.bundle)  # Only load your trusted project export.
    frame=get_importance(bundle,args.importance_type)
    output=args.output_dir or Path('feature_importance_plots')/(datetime.now().strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:6])
    output.mkdir(parents=True,exist_ok=False)
    frame.to_csv(output/'feature_importance.csv',index=False)
    save_charts(frame, output, args.importance_type, args.top, bundle.get('model_name','LightGBM'), args.labels)
    print(frame.head(args.top).to_string(index=False))
    print(f'\nSaved PNG/SVG charts and CSV: {output.resolve()}')
    print('Gain = total training-objective improvement; split = number of splits using each feature.')
    print('Percentages sum to 100% over ALL features, not just the displayed top features.')
    print('Descriptions assume the reference 295-feature ordering. *Coarse color deviation uses 4x4 cells; other coarse maps use 8x8.')
    print('This does not train, score images, evaluate the test set, or change the app.')


if __name__=='__main__':
    main()
