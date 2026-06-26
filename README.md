# AI-Based SQL Injection Detection using Character-Level BiLSTM with Forensic Evidence Logging

A character-level Bidirectional LSTM that classifies HTTP/SQL payloads as **SQL injection** or **normal**, paired with an ISO/IEC 27037:2012-aligned forensic evidence logger (SHA-256 dual-layer hashing, tamper-evident chain-of-custody) and an interactive Streamlit app for single/batch scanning and reporting.

> Built as an applied exploration of detecting adversarial/obfuscated SQL injection patterns at the character level, with an emphasis on auditable, tamper-evident detection logging.

## Why this model

Most SQLi classifiers report only a prediction. This system additionally produces a tamper-evident forensic record for every detection — each record is SHA-256 hashed at the payload level and at the full-record level, with each record's hash chained to the previous one, so any retroactive edit to a logged detection breaks the chain and is immediately detectable. That makes the output usable as supporting evidence in an investigative or legal workflow, not just a binary score.

The model is also deliberately tuned to minimize **false negatives** — in a security context, a missed attack is far more costly than a false alarm.

## Performance

| Metric | Test set | Obfuscation set (held-out) |
|---|---|---|
| Accuracy | 91.34% | 89.33% |
| Precision (SQLi) | 79.26% | 84.50% |
| Recall (SQLi) | 99.14% | 89.27% |
| F1 (SQLi) | 88.10% | 86.82% |
| ROC-AUC | 0.9870 | 0.9685 |
| False Negative Rate | 0.86% | 10.73% |
| False Positive Rate | 12.38% | 10.62% |

The obfuscation set contains URL-encoded, inline-commented, hex-encoded, and case-mixed payloads not seen during training — used to evaluate robustness against adversarial evasion.

**Architecture:** character-level BiLSTM · max length 300 · vocab size 150 · embedding dim 64 · LSTM units 128 · dropout 0.3 · trained 30 epochs (best checkpoint: epoch 28) · seed 42 for full reproducibility.

## Dataset

57,829 cleaned, deduplicated records built from the Kaggle SQL Injection datasets (v1–v3) and CSIC 2010 HTTP traffic, plus a synthetically generated obfuscation corpus:

| Split | Records | SQLi | Normal |
|---|---|---|---|
| `training_pool.csv` | 40,480 | 13,081 | 27,399 |
| `validation_set.csv` | 8,674 | 2,803 | 5,871 |
| `test_set.csv` | 8,675 | 2,803 | 5,872 |
| `obfuscation_eval_set.csv` | 7,751 | 3,054 | 4,697 |

Preprocessing: lowercasing, multi-pass URL decoding, HTML entity decoding, whitespace normalization, repeated-character collapsing, and SHA-256 exact deduplication. See `data/dataset_summary.txt` for full source attribution.

## Project structure

```
bilstm-character-level-sqli-detector/
├── data/
│   ├── training_pool.csv
│   ├── validation_set.csv
│   ├── test_set.csv
│   ├── obfuscation_eval_set.csv
│   ├── synthetic_sqli_dataset.csv     # synthetic obfuscation corpus
│   └── dataset_summary.txt
├── models/
│   ├── sqli_bilstm_final.keras        # final trained model
│   ├── best_bilstm_model.keras        # best checkpoint (lowest val loss)
│   ├── char_tokenizer.pkl             # fitted character-level tokenizer
│   └── training_config.json           # hyperparameters + training metrics
├── notebook/
│   └── SQLi_BiLSTM_Training.ipynb     # training, evaluation, forensic logger class
├── app/
│   ├── sqli_detector_app.py           # Streamlit GUI (single/batch scan, dashboard)
│   └── test_payloads.txt              # sample payloads for batch-scan testing
├── evaluation/
│   ├── class_distribution.png
│   ├── payload_lengths.png
│   ├── training_curves.png
│   ├── confusion_matrix_test.png
│   ├── confusion_matrix_obfuscation.png
│   └── roc_pr_curves.png
├── forensic_log_sample/
│   └── sample_evidence_log.json       # example evidence chain from a test run
├── requirements.txt
└── README.md
```

## Running the Streamlit app

```bash
pip install -r requirements.txt
cd app
streamlit run sqli_detector_app.py
```

Opens at `http://localhost:8501`. The app requires `sqli_bilstm_final.keras`, `char_tokenizer.pkl`, and `training_config.json` — by default it looks in `../models/`; adjust the paths at the top of `sqli_detector_app.py` if you move things around.

**Tabs:**
- **Single Scan** — classify one payload, with confidence score, attack-type classification (UNION-based, tautology, time-based blind, stacked query, schema enumeration, obfuscated, etc.), severity level, and exportable forensic record.
- **Batch Scan** — upload a `.txt` (one payload per line) or `.csv` (`payload` column) for bulk scanning, with summary stats and an attack-type distribution chart.
- **Forensic Log** — view, filter, and verify the integrity of the evidence chain for the current session; export as JSON/CSV.
- **Dashboard** — training metrics, confusion matrices, hyperparameters, and session statistics.

Detection threshold is adjustable from the sidebar (default 0.50).

## Retraining

1. Open `notebook/SQLi_BiLSTM_Training.ipynb`.
2. Make sure the `data/` folder sits alongside it (or update the paths in the first cell).
3. Run all cells. Approximate training time: 5–6 hours on CPU; no GPU required, though one will speed things up considerably.

All random operations are seeded (`SEED = 42`) for reproducibility.

## Forensic evidence logging

Each detection produces a record containing:
- A unique evidence ID (`EVD-000001`, …) and UTC timestamp (ISO 8601)
- The original payload and its SHA-256 hash (Layer 1)
- Model prediction, confidence, attack classification, and severity
- A SHA-256 hash of the full record (Layer 2)
- A hash of the previous record, chaining each entry to the one before it

Any modification to a record — payload, prediction, or metadata — breaks the hash chain and is detectable on integrity verification, in line with ISO/IEC 27037:2012 principles for digital evidence handling.

## Notes

- Trained on a single (if substantial) combined dataset — not validated against live production traffic. Use as a detection-assist layer, not a sole defense; pair with parameterized queries/prepared statements at the application layer.
- `models/*.keras` and `models/char_tokenizer.pkl` are required for inference — don't move them without updating the paths referenced in `app/sqli_detector_app.py`.

## License

MIT
