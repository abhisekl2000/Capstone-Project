"""Evaluate saved next-technique predictions; no training or LLM calls."""
import argparse
import json
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_fscore_support

MODELS = ['markov', 'random_forest', 'hybrid']
NAMES = ['Markov Chain', 'Random Forest', 'Hybrid AI']
KEY = ['scenario_id', 'target_step', 'missing_rate']


def metrics(rows, labels):
    actual = rows.actual_next.tolist()
    ranked = [json.loads(s)[:3] for s in rows.predictions]
    first = [p[0] if p else '__NO_PREDICTION__' for p in ranked]
    precision, recall, f1, _ = precision_recall_fscore_support(
        actual, first, labels=labels, average='macro', zero_division=0)
    _, _, weighted, _ = precision_recall_fscore_support(
        actual, first, labels=labels, average='weighted', zero_division=0)
    rr = [1 / (p.index(t) + 1) if t in p else 0 for t, p in zip(actual, ranked)]
    top1 = np.mean([t == p for t, p in zip(actual, first)])
    top3 = np.mean([t in p for t, p in zip(actual, ranked)])
    assert np.isclose(top1, rows.top1.mean()) and np.isclose(top3, rows.top3.mean())
    return dict(examples=len(rows), top1=top1, top3=top3,
                parent_top3=rows.parent_top3.mean(), macro_precision=precision,
                macro_recall=recall, macro_f1=f1, weighted_f1=weighted, mrr_at3=np.mean(rr))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', default='results/random_forest/predictions.csv')
    parser.add_argument('--hybrid', default='results/hybrid/predictions.csv')
    parser.add_argument('--output', default='results/additional_metrics')
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    data = pd.concat([pd.read_csv(args.baseline), pd.read_csv(args.hybrid)], ignore_index=True)
    if set(data.method) != set(MODELS) or data.duplicated(['method'] + KEY).any():
        raise ValueError('Expected unique prediction cases for all three models.')
    reference = data[data.method == 'markov'].set_index(KEY).sort_index()
    for model in MODELS:
        other = data[data.method == model].set_index(KEY).sort_index()
        if not reference[['actual_next', 'visible_techniques']].equals(other[['actual_next', 'visible_techniques']]):
            raise ValueError('Models must have identical evaluation cases and visible evidence.')
    # Fixed class universe: all actual target IDs in the evaluated cases.
    labels = sorted(data.actual_next.unique())
    results = []
    for model in MODELS:
        rows = data[data.method == model]
        for rate, group in rows.groupby('missing_rate'):
            results.append(dict(method=model, condition=f'{rate:.0%}', **metrics(group, labels)))
        results.append(dict(method=model, condition='Overall', **metrics(rows, labels)))
    table = pd.DataFrame(results)
    table.to_csv(out / 'metrics.csv', index=False)
    overall = table[table.condition == 'Overall'].set_index('method').loc[MODELS]
    print(f'Actual target classes: {len(labels)}')
    print(overall.to_string(float_format=lambda v: f'{v:.4f}'))
    for metric, title in [('macro_f1', 'Macro F1-score'), ('mrr_at3', 'Mean Reciprocal Rank @3')]:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        conditions = [c for c in table.condition.unique() if c != 'Overall']
        x = np.arange(len(conditions))
        for i, model in enumerate(MODELS):
            values = table[table.method == model].set_index('condition').loc[conditions, metric]
            bars = ax.bar(x + (i-1)*.24, values, .24, label=NAMES[i])
            ax.bar_label(bars, fmt='%.3f', padding=3, fontsize=9)
        ax.set(xticks=x, xticklabels=conditions, xlabel='Nominal missing evidence', ylabel=title, title=title + ' comparison')
        ax.set_ylim(0, max(.1, table[metric].max()*1.35))
        ax.legend(); fig.tight_layout(); fig.savefig(out / (metric + '.png'), dpi=300); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(3)
    for i, (metric, label) in enumerate([('top3','Top-3 accuracy'),('macro_f1','Macro F1'),('mrr_at3','MRR@3')]):
        bars = ax.bar(x+(i-1)*.24, overall[metric], .24, label=label)
        ax.bar_label(bars, fmt='%.3f', padding=3, fontsize=9)
    ax.set(xticks=x, xticklabels=NAMES, ylabel='Score (0–1)', title='Overall model performance')
    ax.set_ylim(0, max(.1, overall[['top3','macro_f1','mrr_at3']].max().max()*1.35))
    ax.legend(); fig.tight_layout(); fig.savefig(out / 'overall_metrics.png', dpi=300); plt.close(fig)
    print(f'CSV and three figures saved to {out}')

if __name__ == '__main__':
    main()