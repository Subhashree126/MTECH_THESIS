# Semantic Transition-Based Intrusion Detection for DNP3-Based Smart Grids Using Hidden Markov Models

> **A Protocol-Aware and Interpretable Framework for SCADA Security**
>
> M.Tech Thesis — Indian Institute of Technology Bhilai, 2026
> Subhashree Das | Supervisor: Prof. Santosh Biswas

---

## Overview

This repository contains the implementation of a **Hybrid HMM + Random Forest Intrusion Detection System** for DNP3-based smart grid environments. The system models DNP3 communication as a sequence of protocol state transitions using per-class Gaussian Hidden Markov Models, combined with flow-level behavioral features from the Ithaca DNP3 Intrusion Detection Dataset.

### Key Contributions

- **Empirical finding**: Flow-level DNP3 Parser CSV features suppress attack-specific function codes through statistical aggregation (`mostCommonREQ_FUNC_CODE = 1` in every flow record, even Attacker captures). This is documented and demonstrated for the first time.
- **Packet-level diagnostic extraction (Track B, inference-only)**: PCAP parser using `tshark` that recovers true DNP3 function code sequences (COLD_RESTART, WARM_RESTART, DISABLE_UNSOLICITED, etc.) that flow-level CSV aggregation destroys. Used via `inference.py --pcap` for forensic analysis; not part of the trained RF model's feature set.
- **First HMM application** on the Ithaca DNP3 dataset — per-class Gaussian HMMs model normal and attack-specific protocol state transitions.
- **Zero false negatives** — Recall = 1.0000 across all 8 attack categories.

### Results

| Metric | Value |
|---|---|
| Precision | 0.9944 |
| **Recall** | **1.0000** |
| F1 Score | 0.9972 |
| ROC-AUC | 0.9967 |
| Normal Accuracy | 95.5% |
| False Negatives | **0** |
| False Positives | 9 |

---

## Dataset

This work uses the **Ithaca DNP3 Intrusion Detection Dataset** by Radoglou-Grammatikis et al. (University of Western Macedonia, 2022).

- IEEE Dataport DOI: [10.21227/s7h0-b081](https://doi.org/10.21227/s7h0-b081)
- 9 DNP3 attack scenarios: Cold Restart, Warm Restart, Disable Unsolicited, Initialize Data, Stop Application, Enumerate, Info, MITM-DoS, Replay
- Testbed: 8 slaves (192.168.1.3–.10), 1 master (192.168.1.2), 3 attackers (192.168.1.1, .11, .12)

**Required files** (place in `data/`):
```
data/
├── Custom_DNP3_Parser_Training_Balanced.csv
└── Custom_DNP3_Parser_Testing_Balanced.csv
```

These are found in `Training_Testing_Balanced_CSV_Files/Custom_DNP3_Parser/` in the dataset archive.

---

## Project Structure

```
dnp3-hmm-ids/
├── config.py                     # All paths, hyperparameters, and constants
├── train.py                      # Full training pipeline
├── evaluate.py                   # Evaluation + metrics + plots
├── inference.py                  # Run on new CSV or PCAP files
├── requirements.txt
├── data/                         # Place dataset CSV files here
├── outputs/
│   ├── models/                   # Saved model artifacts
│   └── results/                  # Metrics CSVs and plots
├── preprocessing/
│   ├── pcap_parser.py            # Track B: tshark PCAP extraction
│   ├── sequence_builder.py       # Track B: sliding window sequences
│   └── feature_engineer.py      # Track A: CSV feature engineering
└── models/
    ├── hmm_model.py              # Per-class Gaussian HMM ensemble
    └── rf_classifier.py          # Random Forest second stage
```

---

## Architecture

The training/evaluation pipeline operates entirely on DNP3 Parser CSV features. The PCAP/tshark path (Track B) is a separate, optional inference-only path and is **not** part of the trained model's input.

```
DNP3 Parser CSVs
      |
      v
Feature Engineering
(Track A: 32 features)
      |
      v
Per-Class Gaussian HMM
Scoring (LLR scores, 8-dim)
      |
      v
Combined Feature Matrix
[Track A (32) | HMM LLR scores (8)] = 40 features
      |
      v
Random Forest Classifier
(Binary + Multiclass)
      |
      v
Intrusion Decision
(Normal / Attack)


--- Separate, inference-only path (python inference.py --pcap) ---

Raw PCAP Files
      |
      v
  tshark DNP3 Dissection
      |
      v
  Packet Event Stream
      |
      v
  Sliding Window Sequences   (Track B: diagnostic / forensic use only,
                               not fed into the trained RF model)
```

**Per-class HMMs** are density estimators over a single flow's 32-dimensional Track A feature vector (not sequence models). They compute log-likelihood ratio scores: `LLR_c(x) = log P(x | attack_c HMM) - log P(x | normal HMM)`. Positive LLR means the observation is more consistent with an attack than with normal behavior.

**Random Forest** combines all 40 features (32 Track A + 8 HMM LLR scores) into the final binary and multi-class predictions.

**Track B** (`pcap_parser.py` / `sequence_builder.py`) recovers attack-specific DNP3 function codes (COLD_RESTART=13, WARM_RESTART=14, DISABLE_UNSOLICITED=21, etc.) that flow-level CSV aggregation suppresses. It runs only via `inference.py --pcap` for diagnostic/forensic purposes and does not contribute features to the trained RF model.

---

## Installation

### Prerequisites

```bash
# System dependency: tshark (required for PCAP parsing)
sudo apt-get install tshark      # Ubuntu/Debian
brew install wireshark           # macOS
```

### Python dependencies

```bash
pip install -r requirements.txt
```

---

## Usage

### 1. Configure paths

Edit `config.py` to set your dataset paths:

```python
TRAIN_CSV = "data/Custom_DNP3_Parser_Training_Balanced.csv"
TEST_CSV  = "data/Custom_DNP3_Parser_Testing_Balanced.csv"
PCAP_ROOT = "data/pcaps"   # optional, for Track B PCAP analysis
```

### 2. Train

```bash
python train.py
```

Trains all HMMs and the RF classifier. Saves models to `outputs/models/`.

### 3. Evaluate

```bash
python evaluate.py
```

Runs evaluation on the test set. Saves metrics, per-class rates, and plots to `outputs/results/`.

### 4. Inference on new data

**CSV input** (DNP3 Parser format):
```bash
python inference.py --csv path/to/new_flows.csv
```

**PCAP input** (Track B path, requires tshark):
```bash
python inference.py --pcap path/to/capture.pcap --label UNKNOWN
```

---

## Comparison with Prior Work

All existing papers on the Ithaca DNP3 dataset use pre-computed flow-level CSV features only. None uses HMMs or packet-level extraction.

| Method | Category | F1 / Acc | Protocol-Aware | Interpretable | FN=0 |
|---|---|---|---|---|---|
| Segmented NN | Deep Learning | 99.86% | No | No | No |
| CNN-LSTM | Deep Learning | 99.70% | No | No | No |
| Adaptive AIS | Bio-inspired | 99.68% | No | No | No |
| XGBoost+GB | Ensemble ML | 99.51% | No | No | No |
| Two-Stage ML | ML Pipeline | F1=0.9976 | No | No | No |
| **Proposed HMM+RF** | **HMM+RF** | **F1=0.9972** | **Yes** | **Yes** | **Yes** |

---

## Citation

If you use this code, please cite:

```bibtex
@mastersthesis{das2026dnp3hmm,
  author  = {Subhashree Das},
  title   = {Semantic Transition-Based Intrusion Detection for DNP3-Based
             Smart Grids Using Hidden Markov Models},
  school  = {Indian Institute of Technology Bhilai},
  year    = {2026},
  type    = {M.Tech Thesis}
}
```

Also cite the dataset:

```bibtex
@data{radoglou2022dnp3,
  author    = {Radoglou-Grammatikis, Panagiotis and Kelli, Vasiliki and
               Lagkas, Thomas and Argyriou, Vasileios and Sarigiannidis, Panagiotis},
  title     = {DNP3 Intrusion Detection Dataset},
  publisher = {IEEE Dataport},
  year      = {2022},
  doi       = {10.21227/s7h0-b081}
}
```

---

## License

This project is released for academic use. See [LICENSE](LICENSE) for details.
