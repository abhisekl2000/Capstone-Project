"""Generate presentation graphs from saved experimental results."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--summary', type=Path, default=Path('results/hybrid/summary.csv'))
parser.add_argument('--predictions', type=Path, default=Path('results/hybrid/predictions.csv'))
parser.add_argument('--output', type=Path, default=Path('results/presentation_figures'))
args = parser.parse_args()
s = pd.read_csv(args.summary)
h = pd.read_csv(args.predictions)
args.output.mkdir(parents=True, exist_ok=True)
methods = ['markov', 'random_forest', 'hybrid']
labels = ['Markov Chain', 'Random Forest', 'Hybrid AI']
colors = ['#4477AA', '#66A182', '#DDAA33']
rates = [0, .3, .6]
x = np.arange(3)
plt.rcParams.update({'font.size': 13, 'axes.spines.top': False, 'axes.spines.right': False})
if len(s) != 9 or len(h) != 150 or not (s.examples == 50).all():
    raise ValueError('Use the full experiment results, not the pilot results.')
for rate in rates:
    q = h[h.missing_rate == rate]
    z = s[(s.method == 'hybrid') & (s.missing_rate == rate)].iloc[0]
    if len(q) != z.examples or not np.isclose(q.top3.mean(), z.top3):
        raise ValueError('Summary and prediction files do not match.')

def save(fig, name):
    fig.tight_layout()
    path = args.output / (name + '.png')
    fig.savefig(path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('Saved:', path)

# 1–3. Accuracy comparison under each missing-evidence condition.
for metric, title in [('top1', 'Exact Top-1 Accuracy'), ('top3', 'Exact Top-3 Accuracy'), ('parent_top3', 'Parent-Family Top-3 Accuracy')]:
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, (method, label, color) in enumerate(zip(methods, labels, colors)):
        values = s[s.method == method].set_index('missing_rate').loc[rates, metric] * 100
        bars = ax.bar(x + (i-1)*.24, values, .24, label=label, color=color)
        ax.bar_label(bars, labels=[f'{v:.0f}%' for v in values], padding=3)
    ax.set(title=title, xlabel='Nominal missing evidence', ylabel='Accuracy (%)', ylim=(0, 40))
    ax.set_xticks(x, ['0%', '30%', '60%'])
    ax.legend(loc='upper center', ncol=3, fontsize=10)
    save(fig, metric + '_comparison')

# 4. Hybrid routing: count the cases assigned to each prediction source.
fig, ax = plt.subplots(figsize=(9, 5))
q = s[s.method == 'hybrid'].set_index('missing_rate').loc[rates]
bottom = np.zeros(3)
for label, values, color in [('RF retained', q.examples-q.llm_requests, colors[1]), ('Valid LLM', q.llm_successes, colors[2]), ('RF after LLM failure', q.llm_failures, '#AA6677')]:
    bars = ax.bar(x, values, bottom=bottom, label=label, color=color, width=.55)
    ax.bar_label(bars, labels=[str(int(v)) if v else '' for v in values], label_type='center', fontsize=11)
    bottom += values.to_numpy()
ax.set_xticks(x, ['0%', '30%', '60%'])
ax.set(title='Hybrid Prediction Sources', xlabel='Nominal missing evidence', ylabel='Evaluation cases', ylim=(0, 58))
ax.legend(loc='upper center', bbox_to_anchor=(.5,-.15), ncol=3, fontsize=10)
save(fig, 'llm_routing')

# 5. Count generated technique IDs that already appeared in the input.
q = h[h.prediction_source == 'LLM']
repeated = total = 0
for _, row in q.iterrows():
    observed = json.loads(row.visible_techniques)
    predicted = json.loads(row.llm_predictions)
    repeated += sum(t in observed for t in predicted)
    total += len(predicted)
fig, ax = plt.subplots(figsize=(8, 5))
ax.pie([repeated, total-repeated], labels=[f'Previously observed ({repeated})', f'Not previously observed ({total-repeated})'], autopct='%.2f%%', colors=[colors[0], '#CBD5E1'], startangle=90, textprops={'fontsize': 12})
ax.set_title(f'LLM Prediction Repetition (n={total} technique IDs)')
save(fig, 'llm_repetition')

# 6. Compare original RF and final hybrid predictions for the same cases.
rf = h.apply(lambda r: r.actual_next in json.loads(r.rf_predictions), axis=1)
hybrid = h.top3.astype(bool)
values = [int((rf & hybrid).sum()), int((rf & ~hybrid).sum()), int((~rf & hybrid).sum()), int((~rf & ~hybrid).sum())]
fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.bar(['Both correct', 'RF only correct', 'Hybrid only correct', 'Neither correct'], values, color=['#66A182', '#AA6677', '#4477AA', '#94A3B8'])
ax.bar_label(bars, padding=4)
ax.set(title='Impact of LLM Fallback on Top-3 Predictions', ylabel='Evaluation cases', ylim=(0, max(values)*1.15))
save(fig, 'llm_fallback_impact')

# 7. Overall Top-3 accuracy, weighted by the number of cases.
values = []
for method in methods:
    q = s[s.method == method]
    values.append(100 * np.average(q.top3, weights=q.examples))
fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(labels, values, color=colors, width=.55)
ax.bar_label(bars, labels=[f'{v:.2f}%' for v in values], padding=4)
ax.set(title='Overall Model Performance', ylabel='Exact Top-3 accuracy (%)', ylim=(0, 30))
save(fig, 'overall_performance')
print(f'LLM repetition: {repeated}/{total} ({100*repeated/total:.2f}%)')
print('Paired outcomes:', [int((rf & hybrid).sum()), int((rf & ~hybrid).sum()), int((~rf & hybrid).sum()), int((~rf & ~hybrid).sum())])
for label, value in zip(labels, values):
    print(f'{label}: {value:.2f}% overall Top-3 accuracy')
