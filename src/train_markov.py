'''First-order next-technique prediction Markov baseline using curated incident examples.

Usage: python src/train_markov.py --input data/processed/training_examples.csv

Split by incident, not by individual rows to avoid data leakage.'''
import argparse
import csv
import random
from collections import Counter, defaultdict
from pathlib import Path

def load_examples(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    required = {'scenario_id', 'last_observed_technique', 'next_technique'}
    if not rows or not required.issubset(rows[0]):
        raise ValueError('CSV must contain: ' + ', '.join(sorted(required)))
    for n, row in enumerate(rows, 2):
        if not all(row.get(c, '').strip() for c in required):
            raise ValueError(f'Missing required value on CSV line {n}')
    return rows

def split_by_incident(rows, test_fraction=0.2, seed=42):
    ids = sorted({r['scenario_id'] for r in rows})
    if len(ids) < 2:
        raise ValueError('Need at least 2 independent incidents for a split')
    random.Random(seed).shuffle(ids)
    n_test = max(1, round(len(ids) * test_fraction))
    test_ids = set(ids[:n_test])
    train = [r for r in rows if r['scenario_id'] not in test_ids]
    test = [r for r in rows if r['scenario_id'] in test_ids]
    return train, test, test_ids

def fit_markov(rows):
    transitions = defaultdict(Counter)
    global_next = Counter()
    for r in rows:
        current = r['last_observed_technique']
        following = r['next_technique']
        transitions[current][following] += 1
        global_next[following] += 1
    return transitions, global_next

def predict_top_k(current, transitions, global_next, k=3):
    # unseen current states use training-set majority-class fallback
    counts = transitions.get(current) or global_next
    total = sum(counts.values())
    return [(tech, count / total) for tech, count in counts.most_common(k)]

def evaluate(rows, transitions, global_next):
    correct_top1 = correct_top3 = seen = 0
    for r in rows:
        current, target = r['last_observed_technique'], ['next_technique']
        seen += current in transitions
        guesses = predict_top_k(current, transitions, global_next, k=3)
        correct_top1 += bool(guesses and guesses[0][0] == target)
        correct_top3 += any(tech == target for tech, _ in guesses)
    n = len(rows)
    return correct_top1 / n, correct_top3 / n, seen / n

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--current', default='T1190', help='Technique to demonstrate prediction')
    args = parser.parse_args()

    rows = load_examples(args.input)
    train, test, test_ids = split_by_incident(rows, seed=args.seed)
    transitions, global_next = fit_markov(train)
    top1, top3, coverage = evaluate(test, transitions, global_next)
    print(f'Incidents: {len({r["scenario_id"] for r in rows})}; examples: {len(rows)}')
    print(f'Train examples: {len(train)}; test examples: {len(test)}')
    print('Held-out incidents:', ', '.join(sorted(test_ids)))
    print(f'Top-1 accuracy: {top1:.1%}')
    print(f'Top-3 accuracy: {top3:.1%}')
    print(f'Test states seen during training: {coverage:.1%}')
    if args.current not in transitions:
        print(f'No training transitions from {args.curent}; using global next-technique frequency.')
    print(f'Top predictions after {args.current}:')
    for technique, probability in predict_top_k(args.current, transitions, global_next):
        print(f' {technique}: {probability:.1%}')
    print('Note: score depend strongly on held-out incidents.')

if __name__ == '__main__':
    main()