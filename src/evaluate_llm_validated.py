"""Evaluate Ollama next-technique predictions using an official Enterprise ATT&CK catalog.

Python 3.8+; standard library only. Never uses future incident steps in prompts.
"""
import argparse
import csv
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path
from urllib import request, error

ID_RE = re.compile(r'T\d{4}(?:\.\d{3})?', re.I)
WORD_RE = re.compile(r'[a-z]{3,}')
STOP = {'the','and','for','with','from','into','using','attack','attacker','technique','application','access','create','remote','user','account'}


def load_catalog(path):
    with path.open(encoding='utf-8') as f:
        bundle = json.load(f)
    result = {}
    for obj in bundle.get('objects', []):
        if obj.get('type') != 'attack-pattern' or obj.get('revoked') or obj.get('x_mitre_deprecated'):
            continue
        for ref in obj.get('external_references', []):
            tid = ref.get('external_id', '')
            if ref.get('source_name') == 'mitre-attack' and ID_RE.fullmatch(tid):
                result[tid.upper()] = obj.get('name', '')
                break
    if not result:
        raise ValueError('No active Enterprise ATT&CK techniques found in catalog')
    return result


def load_timelines(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    by_incident = {}
    for row in rows:
        key = (row['scenario_id'], str(row['step']).strip())
        if key in by_incident:
            raise ValueError('Duplicate incident/step in timeline: {}'.format(key))
        by_incident[key] = row
    return by_incident


def select_examples(examples, sample, limit):
    if sample == 'one-per-incident':
        # Pick a representative eligible prefix from each incident (middle eligible prefix).
        grouped = {}
        for row, history in examples:
            grouped.setdefault(row['scenario_id'], []).append((row, history))
        examples = [items[len(items)//2] for items in grouped.values()]
    if limit:
        examples = examples[:limit]
    return examples


def tokens(s):
    return set(WORD_RE.findall(s.lower())) - STOP


def candidates_for(visible, catalog, size):
    if not size:
        return []
    # Only visible past evidence contributes to candidate ranking.
    query = tokens(' '.join(v['name'] + ' ' + v['activity'] for v in visible))
    ranked = []
    for tid, name in catalog.items():
        score = len(query & tokens(name))
        ranked.append((-score, tid))
    ranked.sort()
    return [tid for _, tid in ranked[:size]]


def ask_ollama(args, visible, hidden_count, catalog, candidates):
    lines = []
    for i, v in enumerate(visible, 1):
        lines.append('{}. {} — {}\n   Observed activity: {}'.format(i, v['id'], v['name'], v['activity']))
    candidate_text = ''
    if candidates:
        candidate_text = '\nChoose ONLY from these candidate IDs (with names):\n' + '\n'.join(
            '{} — {}'.format(tid, catalog[tid]) for tid in candidates
        ) + '\n'
    prompt = (
        'You are a cybersecurity analyst. Predict the next SELECTED DOCUMENTED '
        'MITRE ATT&CK Enterprise technique after the observed events. '
        'The observed events are in chronological order; intervening actions may be undocumented. '
        'The attacker may pursue different objectives. Do not assume ransomware. '
        'Return exactly three DISTINCT real ATT&CK IDs, ranked most to least plausible. '
        'Do not repeat observed IDs simply to fill the list. '
        'Return ONLY JSON: {{"predictions": ["T1003", "T1059", "T1021"]}}.\n\n'
        'Observed events:\n{}\n\nEarlier events hidden: {}\n{}'.format(
            '\n'.join(lines), hidden_count, candidate_text
        )
    )
    payload = json.dumps({'model': args.model, 'prompt': prompt, 'stream': False,
                          'format': 'json', 'options': {'temperature': 0, 'num_predict': 256}}).encode()
    req = request.Request(args.url.rstrip('/') + '/api/generate', data=payload,
                          headers={'Content-Type': 'application/json'}, method='POST')
    with request.urlopen(req, timeout=args.timeout) as resp:
        response = json.load(resp)
    raw = response.get('response', '')
    try:
        obj = json.loads(raw)
        values = obj.get('predictions', []) if isinstance(obj, dict) else []
    except (ValueError, TypeError):
        values = []
    if not isinstance(values, list):
        values = []
    formatted, valid, invalid = [], [], []
    for value in values:
        if not isinstance(value, str):
            continue
        tid = value.strip().upper()
        if not ID_RE.fullmatch(tid) or tid in formatted:
            continue
        formatted.append(tid)
        if tid in catalog and (not candidates or tid in candidates):
            valid.append(tid)
        else:
            invalid.append(tid)
    return valid[:3], formatted[:3], invalid, raw


def family(tid):
    return tid.split('.')[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--timelines', type=Path, required=True)
    p.add_argument('--catalog', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, default=Path('results/llm_validated'))
    p.add_argument('--model', default='llama3.2:3b')
    p.add_argument('--url', default='http://127.0.0.1:11434')
    p.add_argument('--missing-rates', default='0,0.3,0.6')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--timeout', type=int, default=180)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--sample', choices=['all','one-per-incident'], default='one-per-incident')
    p.add_argument('--candidate-size', type=int, default=0,
                   help='0=unrestricted output with catalog validation; >0=lexically selected candidate list')
    args = p.parse_args()
    if args.limit < 0 or args.candidate_size < 0:
        p.error('--limit and --candidate-size must be nonnegative')
    try:
        rates = [float(x.strip()) for x in args.missing_rates.split(',')]
    except ValueError:
        p.error('Invalid --missing-rates')
    if not rates or len(rates) != len(set(rates)) or any(not 0 <= r < 1 for r in rates):
        p.error('Rates must be unique values from 0 (inclusive) to 1 (exclusive)')
    catalog = load_catalog(args.catalog)
    timelines = load_timelines(args.timelines)
    with args.input.open(newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    if not rows or not {'scenario_id','observed_techniques','next_technique','target_step'}.issubset(rows[0]):
        p.error('Training examples require scenario_id, observed_techniques, next_technique, target_step')
    examples = []
    for row in rows:
        history = json.loads(row['observed_techniques'])
        if len(history) >= 2:
            examples.append((row, history))
    examples = select_examples(examples, args.sample, args.limit)
    if not examples:
        p.error('No eligible examples')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / 'predictions.csv'
    columns = ['scenario_id','target_step','missing_rate','actual_missing_rate','hidden_count',
               'visible_techniques','actual_next','target_in_candidates','prediction_1','prediction_2',
               'prediction_3','exact_top1','exact_top3','parent_top1','parent_top3',
               'valid_count','formatted_count','invalid_ids','raw_response','error']
    totals = {r: Counter() for r in rates}
    with output.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for idx, (row, history) in enumerate(examples, 1):
            incident = row['scenario_id']
            target_step = int(row['target_step'])
            earlier = sorted((v for (sid, step), v in timelines.items()
                              if sid == incident and int(step) < target_step),
                             key=lambda v: int(v['step']))
            if len(earlier) != len(history) or [v['technique_id'].upper() for v in earlier] != [x.upper() for x in history]:
                raise ValueError('History mismatch for {} target step {}; check timelines and training examples'.format(incident, target_step))
            actual = row['next_technique'].strip().upper()
            target_row = timelines.get((incident, str(target_step)))
            if target_row is None or target_row['technique_id'].upper() != actual:
                raise ValueError('Target mismatch for {} step {}'.format(incident, target_step))
            if actual not in catalog:
                print('WARNING: target {} not active in supplied catalog'.format(actual))
            for rate in rates:
                rng = random.Random('{}:{}:{}:{}'.format(args.seed, incident, target_step, rate))
                n_hide = min(len(history)-1, int(len(history)*rate + 0.5))
                hidden = set(rng.sample(range(len(history)), n_hide))
                visible = []
                for pos, item in enumerate(earlier):
                    if pos not in hidden:
                        tid = item['technique_id'].upper()
                        visible.append({'id':tid, 'name':catalog.get(tid, item.get('technique_name','')),
                                        'activity':item.get('observed_activity','')})
                candidates = candidates_for(visible, catalog, args.candidate_size)
                target_in_candidates = int(not candidates or actual in candidates)
                valid, formatted, invalid, raw, failure = [], [], [], '', ''
                try:
                    valid, formatted, invalid, raw = ask_ollama(args, visible, n_hide, catalog, candidates)
                except (error.URLError, TimeoutError, ValueError, OSError) as exc:
                    failure = str(exc)
                exact1 = bool(valid and valid[0] == actual)
                exact3 = actual in valid
                parent1 = bool(valid and family(valid[0]) == family(actual))
                parent3 = any(family(x) == family(actual) for x in valid)
                c = totals[rate]
                c['n'] += 1
                c['exact1'] += int(exact1)
                c['exact3'] += int(exact3)
                c['parent1'] += int(parent1)
                c['parent3'] += int(parent3)
                c['valid3'] += int(len(valid) == 3)
                c['errors'] += int(bool(failure))
                c['invalid_requests'] += int(bool(invalid))
                c['candidate_coverage'] += target_in_candidates
                c['missing_sum'] += n_hide / len(history)
                writer.writerow(dict(scenario_id=incident, target_step=target_step, missing_rate=rate,
                                     actual_missing_rate=round(n_hide/len(history),4), hidden_count=n_hide,
                                     visible_techniques=json.dumps(visible), actual_next=actual,
                                     target_in_candidates=target_in_candidates,
                                     prediction_1=valid[0] if len(valid)>0 else '',
                                     prediction_2=valid[1] if len(valid)>1 else '',
                                     prediction_3=valid[2] if len(valid)>2 else '',
                                     exact_top1=int(exact1), exact_top3=int(exact3),
                                     parent_top1=int(parent1), parent_top3=int(parent3),
                                     valid_count=len(valid), formatted_count=len(formatted),
                                     invalid_ids=json.dumps(invalid), raw_response=raw, error=failure))
                f.flush()
                print('{}/{} {} missing={:.0%} actual={} valid={} invalid={} exact3={} parent3={}'.format(
                    idx, len(examples), incident, rate, actual, valid, invalid, int(exact3), int(parent3)), flush=True)
    summary = args.output_dir / 'summary.csv'
    with summary.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['missing_rate','examples','average_actual_missing_rate','exact_top1','exact_top3',
                         'parent_top1','parent_top3','three_valid_ids_rate','invalid_id_request_rate',
                         'candidate_target_coverage','request_errors'])
        for rate in rates:
            c = totals[rate]
            n = c['n']
            values = [rate,n,round(c['missing_sum']/n,4)] + [round(c[k]/n,4) for k in
                ('exact1','exact3','parent1','parent3','valid3','invalid_requests','candidate_coverage')] + [c['errors']]
            writer.writerow(values)
            print('Missing {:.0%}: exact top1={:.1%}, exact top3={:.1%}, parent top3={:.1%}, valid3={:.1%}, invalid-ID requests={:.1%}'.format(
                rate,c['exact1']/n,c['exact3']/n,c['parent3']/n,c['valid3']/n,c['invalid_requests']/n))
    print('Saved: {} and {}'.format(output, summary))
    if args.candidate_size:
        print('CAUTION: Candidate recall limits possible accuracy. Report candidate_target_coverage; do not use targets to build candidates.')

if __name__ == '__main__':
    main()
