'''
We need to convert our incident timelines into data that an AI model can learn from.
The orginial csv contains chronological sequence of techniques used during each cyberattack.
However, the AI's objective is to predict the next attack technique based on previously observed techniques.
The script prepares our data for that task.

Example:
INCIDENT 1: T1190 -----------------------------> T1136.001 ----> T1003.001 ----> T1021.001
            Exploit Public-Facing Application -> Local Acount -> LSASS Memory -> Remote Desktop Protocol

The script transforms that one incident into multiple input/target pairs
Training Example   |   Input (Known Technique)        | Target (next technique)
1                  |   T1190                          | T1136.001
2                  |   T1190 -> T1136.001             | T1003.001
3                  |   T1190 -> T1136.001-> T1003.001 | T1021.001
'''
import argparse
import json
import pathlib import Path
import pandas as pd

def build_examples(df: pd.DataFrame) -> pd.DataFrame:
    incident_col = 'scenario_id' if 'scenario_id' in df.columns else 'incident_id'
    required = {incident_col, 'step', 'technique_id'}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f'Missing required columns: {sorted(missing)}')
        # check whether any required field is empty
    if df[list(required)].isna().any().any():
        # check for duplicate steps
        raise ValueError('Incident ID, step, and technique ID must not be missing')
    if df.duplicated([incident_col, 'step']).any():
        raise ValueError('Duplicate step numbers found within an indicent; resolve chronology first')

    records = []
    # group the dataset by incident
    for incident, group in df.groupby(incident_col, sort=False):
        group = group.sort_values('step')
        techniques = group['technique_id'].astype(str).tolist()
        steps = group['step'].tolist()

        # generate multiple training examples
        for i in range(1, len(techniques)):
            target_row = group.iloc[i]
            records.append({
                'scenario_id': incident,
                'input_length': i,
                'observed_techniques': json.dumps(techniques[:i]),
                'last_observed_technique': techniques[i-1],
                'target_step': steps[i],
                'next_technique': techniques[i],
                'target_reported_time': target_row.get('reported_time', target_row.get('timestamp_utc', '')),
                'source_url': target_row.get('source_url', ''),
                'chronology_basis': target_row.get('chronology_basis', 'timestamped_report'),
            })
    return pd.DataFrame.from_records(records)

def main():
    parser = argparse.ArugmentParser()
    parser.add_argument('input_csv', type=Path)
    parser.add_argument('output_csv', type=Path)
    args = parser.parse_args()
    df = pd.read_csv(args.input_csv)
    result = build_examples(df)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output_csv, index=False)
    print(f'Created {len(result)} examples from {result.scenario_id.nunique()} incidents: {args.output_csv}')
    print(result[['scenario_id', 'observed_techniques', 'next_technique']].head(4).to_string(index=False))

if __name__ == '__main__':
    main()