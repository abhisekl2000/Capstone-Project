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
