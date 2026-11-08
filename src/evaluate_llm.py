"""Evaluate an Ollama LLM with documented context and missing observations.

Python 3.8+; standard library only.

Quick test:
 python src/evaluate_llm.py --input data/processed/training_examples.csv \
   --timelines data/raw/documented_incident_attack_timelines_10.csv --limit 5
"""
import argparse
import csv
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from urllib import request, error

ID_PATTERN = re.compile(r"T\d{4}(?:\.\d{3})?", re.I)


def normalize_id(value):
    value = str(value).strip().upper()
    return value if ID_PATTERN.fullmatch(value) else None


def family(technique):
    return technique.split('.')[0] if technique else None


def load_timelines(path):
    by_incident = defaultdict(list)
    with path.open(newline='', encoding='utf-8-sig') as handle:
        reader = csv.DictReader(handle)
        required = {'scenario_id', 'step', 'technique_id', 'technique_name', 'observed_activity'}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError('Timeline CSV missing columns: ' + ', '.join(sorted(required - set(reader.fieldnames or []))))
        for row in reader:
            by_incident[row['scenario_id']].append(row)
    for incident, events in by_incident.items():
        if len({e['step'] for e in events}) != len(events):
            raise ValueError('Duplicate steps in incident ' + incident)
        events.sort(key=lambda e: int(e['step']))
    return by_incident


def load_examples(path, timelines):
    examples = []
    with path.open(newline='', encoding='utf-8-sig') as handle:
        reader = csv.DictReader(handle)
        required = {'scenario_id', 'observed_techniques', 'next_technique', 'target_step'}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError('Training examples missing columns: ' + ', '.join(sorted(required - set(reader.fieldnames or []))))
        for row in reader:
            incident = row['scenario_id']
            history = json.loads(row['observed_techniques'])
            if len(history) < 2:
                continue
            events = timelines.get(incident)
            if not events:
                raise ValueError('Missing incident in timelines: ' + incident)
            # Only events strictly preceding the documented target step may enter the prompt.
            target_step = int(row['target_step'])
            earlier = [e for e in events if int(e['step']) < target_step]
            targets = [e for e in events if int(e['step']) == target_step]
            if len(targets) != 1:
                raise ValueError('Target step missing or ambiguous: ' + incident + '/' + str(target_step))
            earlier_ids = [normalize_id(e['technique_id']) for e in earlier]
            input_ids = [normalize_id(x) for x in history]
            actual = normalize_id(row['next_technique'])
            if None in earlier_ids or None in input_ids or actual is None:
                raise ValueError('Invalid ATT&CK ID in ' + incident + '/' + str(target_step))
            if earlier_ids != input_ids or normalize_id(targets[0]['technique_id']) != actual:
                raise ValueError('Timeline and training example disagree for ' + incident + '/' + str(target_step))
            examples.append((row, earlier, actual))
    return examples


def ask_ollama(model, visible_events, hidden_count, url, timeout):
    observations = []
    for i, event in enumerate(visible_events, 1):
        technique = normalize_id(event['technique_id'])
        name = event['technique_name'].strip()
        activity = event['observed_activity'].strip()
        observations.append(f'{i}. {technique} — {name}\n   Observed activity: {activity}')
    prompt = (
        'You are a cybersecurity analyst. Based ONLY on the earlier observed events below, '
        'predict the next selected documented MITRE ATT&CK Enterprise technique. '
        'The record is incomplete and there may be unreported intermediate actions. '
        'Consider multiple possible attacker objectives. '
        'Give exactly three DISTINCT real ATT&CK technique or subtechnique IDs, '
        'ranked most likely first. Use the most specific subtechnique when supported. '
        'Do not simply repeat common technique IDs regardless of context. '
        'Do not assume a ransomware outcome. '
        'Return ONLY a JSON object with a key "predictions" whose value is an array '
        'of three ID strings. No explanation.\n\n'
        'Earlier observed events (chronological, with gaps):\n' + '\n'.join(observations) + '\n\n'
        f'Number of omitted earlier observations: {hidden_count}\n'
    )
    payload = json.dumps({
        'model': model, 'prompt': prompt, 'stream': False,
        'format': 'json', 'options': {'temperature': 0, 'num_predict': 256}
    }).encode('utf-8')
    req = request.Request(url.rstrip('/') + '/api/generate', data=payload,
                          headers={'Content-Type': 'application/json'}, method='POST')
    with request.urlopen(req, timeout=timeout) as response:
        outer = json.load(response)
    raw = outer.get('response', '')
    try:
        obj = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return [], raw
    values = obj.get('predictions', []) if isinstance(obj, dict) else []
    if not isinstance(values, list):
        return [], raw
    predictions = []
    for item in values:
        if isinstance(item, str):
            technique = normalize_id(item)
            if technique and technique not in predictions:
                predictions.append(technique)
    return predictions[:3], raw


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--timelines', required=True, type=Path,
                        help='Original documented incident timeline CSV with technique names and observed activity')
    parser.add_argument('--output-dir', default=Path('results/llm'), type=Path)
    parser.add_argument('--model', default='llama3.2:3b')
    parser.add_argument('--url', default='http://127.0.0.1:11434')
    parser.add_argument('--missing-rates', default='0,0.3,0.6')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--timeout', type=int, default=180)
    parser.add_argument('--limit', type=int, default=0)
    args = parser.parse_args()
    try:
        rates = [float(x.strip()) for x in args.missing_rates.split(',')]
    except ValueError:
        parser.error('Missing rates must be numeric')
    if not rates or any(not 0 <= x < 1 for x in rates) or len(set(rates)) != len(rates):
        parser.error('Missing rates must be unique values from 0 (inclusive) to 1 (exclusive)')
    if args.limit < 0:
        parser.error('--limit must be nonnegative')
    examples = load_examples(args.input, load_timelines(args.timelines))
    if args.limit:
        examples = examples[:args.limit]
    if not examples:
        parser.error('No eligible examples (at least 2 preceding observations)')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fields = ['scenario_id', 'target_step', 'missing_rate', 'actual_missing_rate',
              'hidden_count', 'visible_techniques', 'actual_next', 'prediction_1',
              'prediction_2', 'prediction_3', 'top1_correct', 'top3_correct',
              'parent_top1_correct', 'parent_top3_correct', 'valid_count',
              'raw_response', 'error']
    totals = {rate: {'n': 0, 'top1': 0, 'top3': 0, 'parent1': 0, 'parent3': 0,
                     'valid3': 0, 'errors': 0, 'missing_sum': 0.0} for rate in rates}
    output = args.output_dir / 'predictions.csv'
    with output.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for index, (row, history, actual) in enumerate(examples, 1):
            for rate in rates:
                rng = random.Random(f'{args.seed}:{row["scenario_id"]}:{row["target_step"]}:{rate}')
                n_hide = min(len(history) - 1, int(len(history) * rate + 0.5))
                hidden = set(rng.sample(range(len(history)), n_hide))
                visible = [e for j, e in enumerate(history) if j not in hidden]
                actual_missing = n_hide / len(history)
                predictions, raw, failure = [], '', ''
                try:
                    predictions, raw = ask_ollama(args.model, visible, n_hide, args.url, args.timeout)
                except (error.URLError, TimeoutError, ValueError, OSError) as exc:
                    failure = str(exc)
                top1 = bool(predictions and predictions[0] == actual)
                top3 = actual in predictions
                parent1 = bool(predictions and family(predictions[0]) == family(actual))
                parent3 = any(family(p) == family(actual) for p in predictions)
                c = totals[rate]
                c['n'] += 1
                c['top1'] += int(top1)
                c['top3'] += int(top3)
                c['parent1'] += int(parent1)
                c['parent3'] += int(parent3)
                c['valid3'] += int(len(predictions) == 3)
                c['errors'] += int(bool(failure))
                c['missing_sum'] += actual_missing
                writer.writerow({
                    'scenario_id': row['scenario_id'], 'target_step': row['target_step'],
                    'missing_rate': rate, 'actual_missing_rate': round(actual_missing, 4),
                    'hidden_count': n_hide,
                    'visible_techniques': json.dumps([e['technique_id'] for e in visible]),
                    'actual_next': actual,
                    'prediction_1': predictions[0] if len(predictions) > 0 else '',
                    'prediction_2': predictions[1] if len(predictions) > 1 else '',
                    'prediction_3': predictions[2] if len(predictions) > 2 else '',
                    'top1_correct': int(top1), 'top3_correct': int(top3),
                    'parent_top1_correct': int(parent1), 'parent_top3_correct': int(parent3),
                    'valid_count': len(predictions), 'raw_response': raw, 'error': failure
                })
                handle.flush()
                print(f'{index}/{len(examples)} missing={rate:.0%} '
                      f'actual_missing={actual_missing:.0%} actual={actual} '
                      f'predicted={predictions} exact_top3={int(top3)} '
                      f'parent_top3={int(parent3)}' +
                      (f' ERROR: {failure}' if failure else ''), flush=True)
    summary = args.output_dir / 'summary.csv'
    with summary.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['missing_rate', 'average_actual_missing_rate', 'examples',
                         'top1_accuracy', 'top3_accuracy', 'parent_top1_accuracy',
                         'parent_top3_accuracy', 'three_valid_ids_rate', 'request_errors'])
        for rate, c in totals.items():
            n = c['n']
            writer.writerow([rate, round(c['missing_sum'] / n, 4), n,
                             round(c['top1'] / n, 4), round(c['top3'] / n, 4),
                             round(c['parent1'] / n, 4), round(c['parent3'] / n, 4),
                             round(c['valid3'] / n, 4), c['errors']])
            print(f'Missing {rate:.0%}: exact top1={c["top1"]/n:.1%}, '
                  f'exact top3={c["top3"]/n:.1%}, '
                  f'parent top1={c["parent1"]/n:.1%}, '
                  f'parent top3={c["parent3"]/n:.1%}, '
                  f'valid-3={c["valid3"]/n:.1%}, errors={c["errors"]}')
    print(f'Saved: {output} and {summary}')
    print('NOTE: Parent-family accuracy is lenient; IDs are format-checked, not catalog-validated.')


if __name__ == '__main__':
    main()
