# Capstone-Project
AI-Based Next Attack Prediction Under Incomplete Cybersecurity Evidence

# Data Preprocessing
From Capstone-Project, run the following command:
python src/build_training_examples \data/raw/documented_incident_attack_timelines_10.csv \data/processed/training_examples.csv

# Project Structure
```tree
.
├── README.md
├── data
│   ├── processed
│   │   └── training_examples.csv
│   ├── raw
│   │   └── documented_incident_attack_timelines_10.csv
│   └── reference
│       └── enterprise-attack.json
├── results
│   ├── additional_metrics
│   │   ├── macro_f1.png
│   │   ├── metrics.csv
│   │   ├── mrr_at3.png
│   │   └── overall_metrics.png
│   ├── hybrid
│   │   ├── predictions.csv
│   │   └── summary.csv
│   ├── hybrid_test
│   │   ├── predictions.csv
│   │   └── summary.csv
│   ├── presentation_figures
│   │   ├── llm_fallback_impact.png
│   │   ├── llm_repetition.png
│   │   ├── llm_routing.png
│   │   ├── overall_performance.png
│   │   ├── parent_top3_comparison.png
│   │   ├── top1_comparison.png
│   │   └── top3_comparison.png
│   └── random_forest
│       ├── predictions.csv
│       └── summary.csv
└── src
    ├── build_training_examples.py
    ├── demo.py
    ├── evaluate_hybrid.py
    ├── evaluate_metrics.py
    ├── generate_presentation_figures.py
    └── train_random_forest.py
```
## Installation and Environment Setup

### Prerequisites

- Python 3.10 or newer (recommended)
- Git
- pip
- Ollama (required only for hybrid AI evaluation)
- Llama 3.2 3B model (required only for hybrid AI evaluation)

### Clone the Repository

```bash
git clone https://github.com/abhisekl2000/Capstone-Project.git
cd Capstone-Project
```

All subsequent commands should be executed from the root directory of the project.

### Create a Python Virtual Environment

```bash
python3 -m venv .venv
```

Activate the virtual environment on Linux, macOS, or WSL:

```bash
source .venv/bin/activate
```

For Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Install Python Dependencies

```bash
python -m pip install --upgrade pip
python -m pip install pandas numpy scikit-learn matplotlib
```

## Execution Steps

The following commands should be used to execute the complete experimental pipeline in order, assuming the Python environment and Ollama have already been configured.

```bash
# Step 1: Data preprocessing
python src/build_training_examples.py data/raw/documented_incident_attack_timelines_10.csv data/processed/training_examples.csv

# Step 2: Markov Chain and Random Forest evaluation
python src/train_random_forest.py

# Step 3: Verify planned LLM requests
python src/evaluate_hybrid.py --dry-run

# Step 4: Hybrid AI evaluation
python src/evaluate_hybrid.py

# Step 5: Calculate additional evaluation metrics
python src/evaluate_metrics.py

# Step 6: Generate performance graphs
python src/generate_presentation_figures.py

# Step 7: Execute the demonstration
python src/demo.py
```

**Important:** Executing the full experimental pipeline using the default output directories will overwrite the existing experimental results. Newly generated LLM predictions may differ from the saved results.

The demonstration relies on specific outcomes from the original experiment. If these outcomes are not present in the regenerated results, the demonstration may not execute successfully. Preserve the original results before reproducing the experiment.

## Performance Evaluation

The following metrics are calculated:

| Metric | Description |
|---|---|
| Top-1 Accuracy | Percentage of cases where the first prediction matches the actual next technique. |
| Top-3 Accuracy | Percentage of cases where the actual technique appears among the first three predictions. |

## Project Limitations

- The dataset is limited to ten documented cybersecurity incidents.
- The models rely on previously identified MITRE ATT&CK techniques rather than directly processing raw cybersecurity logs.
- Missing evidence is artificially simulated by removing observed attack techniques.
- Actual missing-evidence percentages may differ from the nominal percentages due to the length of individual attack sequences.
- Historical attack sequences do not necessarily represent future attacker behavior.
- The Random Forest and Markov Chain approaches are limited by the attack techniques available in their training data.
- The LLM may generate inaccurate or contextually irrelevant predictions.
- The project is an experimental proof of concept rather than a production-ready cybersecurity prediction system.
