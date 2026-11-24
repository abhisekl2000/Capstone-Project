"""Incident-held-out Random Forest and Markov next-technique evaluation."""
import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from sklearn.feature_extraction import DictVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline

RATES = (0, 0.3, 0.6)

def mask(history, rate, seed, sid, step):
    n = min(len(history)-1, int(len(history)*rate+0.5))
    rng = random.Random(f'{seed}:{sid}:{step}:{rate}')
    hidden = set(rng.sample(range(len(history)), n))
    return [t for i,t in enumerate(history) if i not in hidden], n

def features(history, missing):
    x = {'last': history[-1], 'second_last': history[-2] if len(history)>1 else 'NONE',
         'observed_count': len(history), 'missing_count': missing}
    x.update({'seen:'+t: 1 for t in history})
    return x

def markov(history, training):
    last = history[-1]
    prior, exact, parent = Counter(), Counter(), Counter()
    for _, _, past, target in training:
        prior[target] += 1
        if past[-1] == last: exact[target] += 1
        if past[-1].split('.')[0] == last.split('.')[0]: parent[target] += 1
    return sorted(prior, key=lambda t: (-exact[t], -parent[t], -prior[t], t))[:3]

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', default='data/processed/training_examples.csv')
    p.add_argument('--timelines', default='data/raw/documented_incident_attack_timelines_10.csv')
    p.add_argument('--output-dir', default='results/random_forest')
    p.add_argument('--sample', choices=['all','one-per-incident'], default='all')
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    with open(args.input, encoding='utf-8-sig') as f:
        rows = [(r['scenario_id'], int(r['target_step']), json.loads(r['observed_techniques']), r['next_technique']) for r in csv.DictReader(f)]
    names = {}
    with open(args.timelines, encoding='utf-8-sig') as f:
        for r in csv.DictReader(f): names[r['technique_id']] = r['technique_name']
    groups = defaultdict(list)
    for row in rows:
        if len(row[2]) >= 2: groups[row[0]].append(row)
    results = []
    print(f'\nRandom Forest evaluation | {len(rows)} labeled examples | {len(groups)} incidents')
    for sid, cases in sorted(groups.items()):
        training = [r for r in rows if r[0] != sid]
        x, y = [], []
        known = {t for _,_,h,_ in training for t in h}
        for s, step, h, target in training:
            for rate in RATES:
                visible, n = mask(h, rate, args.seed, s, step)
                x.append(features(visible,n)); y.append(target)
        model = make_pipeline(DictVectorizer(), RandomForestClassifier(n_estimators=200, random_state=args.seed, n_jobs=-1))
        model.fit(x,y)
        classes = model.classes_
        cases = sorted(cases,key=lambda r:r[1])
        if args.sample == 'one-per-incident': cases = [cases[len(cases)//2]]
        print(f'\n{sid}: training on {len(training)} original examples from other incidents; testing {len(cases)} examples')
        for _, step, h, actual in cases:
            for rate in RATES:
                visible,n = mask(h,rate,args.seed,sid,step)
                probs = model.predict_proba([features(visible,n)])[0]
                ranked = sorted(zip(classes,probs),key=lambda v:(-v[1],v[0]))[:3]
                rf = [str(t) for t,_ in ranked]
                unfamiliar = any(t not in known for t in visible)
                print(f'  Step {step} | missing {rate:.0%} (actual {n/len(h):.0%}) | actual: {actual} {names.get(actual, "")}')
                print('    RF: '+ '; '.join(f'{t} {names.get(t, "")} ({v:.0%})' for t,v in ranked))
                print(f'    Top-3: {"CORRECT" if actual in rf else "INCORRECT"} | target seen in training: {actual in classes}')
                for method,pred in [('random_forest',rf),('markov',markov(visible,training))]:
                    results.append(dict(method=method,scenario_id=sid,target_step=step,missing_rate=rate,actual_missing_rate=n/len(h),visible_techniques=json.dumps(visible),missing_count=n,actual_next=actual,predictions=json.dumps(pred),top1=int(actual==pred[0]),top3=int(actual in pred),parent_top3=int(any(t.split('.')[0]==actual.split('.')[0] for t in pred)),target_seen=int(actual in classes),unfamiliar_input=int(unfamiliar),max_probability=float(ranked[0][1]) if method=='random_forest' else '',fallback=int(unfamiliar or ranked[0][1]<0.5) if method=='random_forest' else ''))
    out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=True)
    with (out/'predictions.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0])); w.writeheader(); w.writerows(results)
    summary=[]
    print('\n================ EVALUATION SUMMARY ================')
    print(f'{"Model":18} {"Missing":>8} {"Cases":>6} {"Top-1":>8} {"Top-3":>8} {"Unseen":>7}')
    for method in ('markov','random_forest'):
        for rate in RATES:
            r=[v for v in results if v['method']==method and v['missing_rate']==rate]; n=len(r)
            s=dict(method=method,missing_rate=rate,examples=n,top1=sum(v['top1'] for v in r)/n,top3=sum(v['top3'] for v in r)/n,parent_top3=sum(v['parent_top3'] for v in r)/n,unseen_targets=sum(not v['target_seen'] for v in r),fallback_requests=sum(v['fallback'] for v in r) if method=='random_forest' else '')
            summary.append(s)
            print(f'{method:18} {rate:8.0%} {n:6} {s["top1"]:8.1%} {s["top3"]:8.1%} {s["unseen_targets"]:7}')
    with (out/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
    print(f'\nResults saved to {out}/predictions.csv and summary.csv')

if __name__ == '__main__':
    main()
