"""Simple presentation replay of three saved evaluation cases."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load(path):
    with (ROOT / path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def main():
    rows = load('results/hybrid/predictions.csv')
    baseline = load('results/random_forest/predictions.csv')
    names = {r['technique_id']: r['technique_name'] for r in
             load('data/raw/documented_incident_attack_timelines_10.csv')}
    def key(r):
        return (r['scenario_id'], int(r['target_step']), float(r['missing_rate']))

    index = {(r['method'], key(r)): r for r in baseline}

    def hits(r):
        actual = r['actual_next']
        return tuple(actual in json.loads(x['predictions'])[:3] for x in
                     (index['markov', key(r)], index['random_forest', key(r)], r))

    specs = [
        ('Complete evidence: Markov succeeds', 0, 'RF', (True, False, False)),
        ('Missing evidence: all models succeed', .3, 'RF', (True, True, True)),
        ('Unfamiliar evidence: LLM fallback fails', 0, 'LLM', (True, True, False)),
    ]
    cases = []
    for title, rate, source, expected in specs:
        candidates = [r for r in rows if float(r['missing_rate']) == rate
                      and r['prediction_source'] == source and hits(r) == expected]
        if not candidates:
            raise ValueError(f'No saved case matches: {title}')
        r = next((r for r in candidates if r['scenario_id'] not in
                  {c[1] for c in cases}), candidates[0])
        cases.append((title, *key(r)))

    def label(t):
        name = names.get(t, "User Execution" if t == "T1204" else "Name unavailable in local dataset")
        return f"{t} - {name}"

    print('CYBERATTACK PREDICTION')
    print('Three selected illustrative cases; not a representative sample.')
    for title, incident, step, rate in cases:
        r = next(x for x in rows if x['scenario_id'] == incident
                 and int(x['target_step']) == step and float(x['missing_rate']) == rate)
        print('\n' + '=' * 55)
        print(f'{title} | {incident} | Step {step}')
        print(f'Missing evidence: {rate:.0%} (actual: {float(r["actual_missing_rate"]):.0%})')
        print('\nObserved techniques:')
        for t in json.loads(r['visible_techniques']):
            print('  ' + label(t))
        print('\nModel used:', r['prediction_source'])
        print('Reason:', 'Unfamiliar input; LLM requested.' if r['unfamiliar_input']=='1'
              else 'Familiar input; Random Forest retained.')
        if r['llm_error']:
            print('LLM failed; Random Forest retained.')
        predictions = {}
        for method, name in [('markov', 'Markov Chain'),
                             ('random_forest', 'Random Forest')]:
            match = next(x for x in baseline if x['method'] == method
                         and x['scenario_id'] == incident
                         and int(x['target_step']) == step
                         and float(x['missing_rate']) == rate)
            if (json.loads(match['visible_techniques']) != json.loads(r['visible_techniques'])
                    or match['actual_next'] != r['actual_next']):
                raise ValueError('Baseline and hybrid cases do not match.')
            predictions[name] = json.loads(match['predictions'])
        predictions['Hybrid'] = json.loads(r['predictions'])
        for name, techniques in predictions.items():
            print(f'\n{name} predictions:')
            for i, t in enumerate(techniques, 1):
                print(f'  {i}. {label(t)}')
        input('\nPress Enter to reveal actual next technique...')
        actual = r['actual_next']
        print('Actual:', label(actual))
        print(f'\n{"Model":18} {"Top-1":12} {"Top-3":12}')
        for name, techniques in predictions.items():
            top1 = 'CORRECT' if techniques[:1] == [actual] else 'INCORRECT'
            top3 = 'CORRECT' if actual in techniques[:3] else 'INCORRECT'
            print(f'{name:18} {top1:12} {top3:12}')
        input('Press Enter to continue...')
    print('\nOverall Top-3 accuracy (full experiment):')
    summary = load('results/hybrid/summary.csv')
    for method in ('markov', 'random_forest', 'hybrid'):
        group = [r for r in summary if r['method']==method]
        n = sum(int(r['examples']) for r in group)
        score = sum(int(r['examples'])*float(r['top3']) for r in group)/n
        print(f'  {method.replace("_", " ").title():15} {score:.2%}')
    print('\nThese cases were selected to illustrate model differences, not estimate accuracy.')
    print('Demo complete.')


if __name__ == '__main__':
    try:
        main()
    except (OSError, StopIteration, KeyError, ValueError) as e:
        print('Could not load expected experiment results:', e)
    except (KeyboardInterrupt, EOFError):
        print('\nDemo closed.')
