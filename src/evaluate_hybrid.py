"""Evaluate an LLM fallback using saved incident-held-out RF predictions."""
import argparse
import csv
import json
from pathlib import Path
from urllib.request import Request, urlopen


def read_csv(path):
    with open(path, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def load_catalog(path):
    catalog = {}
    for obj in json.loads(Path(path).read_text(encoding='utf-8'))['objects']:
        if obj.get('type') != 'attack-pattern' or obj.get('revoked') or obj.get('x_mitre_deprecated'):
            continue
        for ref in obj.get('external_references', []):
            if ref.get('source_name') == 'mitre-attack' and ref.get('external_id'):
                catalog[ref['external_id']] = obj['name']
    return catalog


def ask_llm(visible, catalog, model, url):
    # Only visible evidence is sent. No test target or incident identity.
    evidence = '\n'.join(f'{i}. {t} - {catalog.get(t, "Unknown name")}'
                         for i, t in enumerate(visible, 1))
    prompt = ('For defensive incident analysis, forecast the next likely MITRE ATT&CK '
              'technique from these observations in chronological order. '
              'Some observations may be missing. Return three distinct technique IDs '
              'ranked from most to least likely, without names or explanations.\n' + evidence)
    schema = {'type': 'object', 'properties': {'predictions': {'type': 'array',
              'items': {'type': 'string', 'pattern': r'^T[0-9]{4}(\.[0-9]{3})?$'},
              'minItems': 3, 'maxItems': 3}}, 'required': ['predictions']}
    payload = {'model': model, 'prompt': prompt, 'stream': False, 'format': schema,
               'options': {'temperature': 0, 'num_predict': 128, 'num_ctx': 4096}}
    raw = ''
    try:
        req = Request(url.rstrip('/') + '/api/generate', data=json.dumps(payload).encode(),
                      headers={'Content-Type': 'application/json'})
        with urlopen(req, timeout=180) as response:
            raw = json.load(response)['response']
        values = json.loads(raw)['predictions']
        if not isinstance(values, list) or not all(isinstance(t, str) for t in values):
            raise ValueError('Expected a list of technique IDs')
        ids = list(dict.fromkeys(t.strip().upper() for t in values))
        if len(ids) != 3 or any(t not in catalog for t in ids):
            raise ValueError('Expected three distinct active catalog IDs')
        return ids, raw, ''
    except Exception as exc:
        return [], raw, str(exc)


def score(row, predictions):
    actual = row['actual_next']
    return dict(top1=int(bool(predictions) and predictions[0] == actual),
                top3=int(actual in predictions),
                parent_top3=int(any(t.split('.')[0] == actual.split('.')[0] for t in predictions)))


def write_csv(path, rows):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', default='results/random_forest/predictions.csv')
    p.add_argument('--catalog', default='data/reference/enterprise-attack.json')
    p.add_argument('--output-dir', default='results/hybrid')
    p.add_argument('--model', default='llama3.2:3b')
    p.add_argument('--url', default='http://127.0.0.1:11434')
    p.add_argument('--limit', type=int, help='Test only the first N unfamiliar cases (smoke test)')
    p.add_argument('--dry-run', action='store_true', help='Show planned calls without running Ollama')
    args = p.parse_args()
    rows = read_csv(args.input)
    rf = [r for r in rows if r['method'] == 'random_forest']
    markov = [r for r in rows if r['method'] == 'markov']
    if not rf:
        p.error('No random_forest rows found')
    key = lambda r: (r['scenario_id'], r['target_step'], float(r['missing_rate']))
    if len(set(map(key, rf))) != len(rf) or sorted(map(key, rf)) != sorted(map(key, markov)):
        p.error('RF and Markov cases must match uniquely')
    unfamiliar = [r for r in rf if int(r['unfamiliar_input'])]
    print(f'Cases: {len(rf)} | LLM requests planned: {len(unfamiliar)}')
    for rate in sorted({float(r['missing_rate']) for r in rf}):
        print(f'  Missing {rate:.0%}: {sum(float(r["missing_rate"]) == rate for r in unfamiliar)} LLM requests')
    if args.dry_run:
        return
    if args.limit is not None:
        if args.limit < 1: p.error('--limit must be positive')
        rf = unfamiliar[:args.limit]
        selected = set(map(key, rf))
        markov = [r for r in markov if key(r) in selected]
        print('SMOKE TEST: selected unfamiliar cases only; not full evaluation.')
    if not rf: p.error('No selected cases')
    catalog = load_catalog(args.catalog)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    cache = {}
    for i, row in enumerate(rf, 1):
        visible = json.loads(row['visible_techniques'])
        original = json.loads(row['predictions'])
        requested = bool(int(row['unfamiliar_input']))
        ids, raw, error = [], '', ''
        if requested:
            # Identical visible sequences produce identical prompts; reuse response.
            k = tuple(visible)
            if k not in cache:
                cache[k] = ask_llm(visible, catalog, args.model, args.url)
            ids, raw, error = cache[k]
        final = ids if ids else original
        source = 'LLM' if ids else ('RF (LLM failed)' if requested else 'RF')
        metrics = score(row, final)
        result = dict(row, method='hybrid', predictions=json.dumps(final), **{})
        result.update(metrics, fallback=int(requested), prediction_source=source,
                      rf_predictions=json.dumps(original), llm_predictions=json.dumps(ids),
                      llm_error=error, raw_response=raw)
        results.append(result)
        print(f'\n[{i}/{len(rf)}] {row["scenario_id"]} | Step {row["target_step"]} | Missing {float(row["missing_rate"]):.0%}', flush=True)
        print('  Observed: ' + ', '.join(visible))
        print('  Actual: ' + row['actual_next'] + ' - ' + catalog.get(row['actual_next'], ''))
        print('  RF: ' + ', '.join(original))
        if requested: print('  LLM: ' + (', '.join(ids) if ids else 'FAILED: ' + error))
        print('  Final source: ' + source)
        print('  Final: ' + '; '.join(t + ' - ' + catalog.get(t, '') for t in final))
        print('  Top-3: ' + ('CORRECT' if metrics['top3'] else 'INCORRECT'))
        # Save progress after each case, including raw responses for debugging.
        write_csv(out / 'predictions.csv', results)
    summary = []
    print('\n========== EVALUATION SUMMARY ==========')
    print(f'{"Model":16} {"Missing":>8} {"Cases":>6} {"Top-1":>8} {"Top-3":>8} {"Unseen 3":>9}')
    for method, group in [('markov', markov), ('random_forest', rf), ('hybrid', results)]:
        for rate in sorted({float(r['missing_rate']) for r in group}):
            subset = [r for r in group if float(r['missing_rate']) == rate]
            unseen = [r for r in subset if not int(r['target_seen'])]
            known = [r for r in subset if int(r['target_seen'])]
            avg = lambda rr, col: sum(int(r[col]) for r in rr)/len(rr) if rr else ''
            s = dict(method=method, missing_rate=rate, examples=len(subset),
                     top1=avg(subset,'top1'), top3=avg(subset,'top3'), parent_top3=avg(subset,'parent_top3'),
                     unseen_targets=len(unseen), unseen_top3=avg(unseen,'top3'), known_top3=avg(known,'top3'),
                     llm_requests=sum(int(r['fallback']) for r in subset) if method=='hybrid' else '',
                     llm_successes=sum(r['prediction_source']=='LLM' for r in subset) if method=='hybrid' else '',
                     llm_failures=sum(r['prediction_source']=='RF (LLM failed)' for r in subset) if method=='hybrid' else '')
            summary.append(s)
            u = f'{s["unseen_top3"]:.1%}' if unseen else 'N/A'
            print(f'{method:16} {rate:8.0%} {len(subset):6} {s["top1"]:8.1%} {s["top3"]:8.1%} {u:>9}')
    write_csv(out / 'summary.csv', summary)
    print(f'\nLLM requests: {sum(int(r["fallback"]) for r in results)} | Actual API calls: {len(cache)}')
    print(f'Valid LLM outputs: {sum(r["prediction_source"]=="LLM" for r in results)}')
    print(f'Results saved to {out}')


if __name__ == '__main__':
    main()
