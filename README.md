# IoT Intrusion Detection System (IDS) using Machine Learning and Deep Learning

Detecting cyber-attacks on IoT networks from network-flow statistics. The project trains and compares **12 machine learning and deep learning models** on the **CICIoT2023** dataset and finishes with a **real-time detection simulation** that classifies traffic one flow at a time.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-RandomForest%20%7C%20AdaBoost%20%7C%20LogReg-orange)
![Boosting](https://img.shields.io/badge/Boosting-XGBoost%20%7C%20LightGBM-green)
![Deep Learning](https://img.shields.io/badge/Deep%20Learning-TensorFlow%20%7C%20PyTorch-red)
![Dataset](https://img.shields.io/badge/Dataset-CICIoT2023-purple)

---

## Table of Contents

1. [What problem does this solve?](#1-what-problem-does-this-solve)
2. [Key results at a glance](#2-key-results-at-a-glance)
3. [The dataset: CICIoT2023](#3-the-dataset-ciciot2023)
4. [Three ways to frame the problem](#4-three-ways-to-frame-the-problem-2-8-and-34-classes)
5. [Project pipeline](#5-project-pipeline)
6. [Repository structure](#6-repository-structure)
7. [Models explained](#7-models-explained)
8. [Results in detail](#8-results-in-detail)
9. [Real-time detection simulation](#9-real-time-detection-simulation)
10. [Which features matter most?](#10-which-features-matter-most)
11. [How to run the project](#11-how-to-run-the-project)
12. [Known limitations](#12-known-limitations)
13. [Future work](#13-future-work)
14. [References](#14-references)

---

## 1. What problem does this solve?

Smart devices such as cameras, plugs, bulbs, speakers and hubs are now everywhere, but many of them have weak security. Attackers use them to:

- flood networks and knock services offline (**DoS / DDoS**),
- recruit them into botnets (**Mirai**),
- scan networks for weak spots (**Reconnaissance**),
- intercept or redirect traffic (**Spoofing / Man-in-the-Middle**),
- guess passwords (**Brute Force**),
- attack web interfaces (**SQL injection, XSS, command injection**, and similar).

An **Intrusion Detection System (IDS)** watches network traffic and raises an alarm when something looks malicious.

**Goal of this project:** given the statistics of a network flow (packet sizes, timing, TCP flags, protocols, and so on), predict automatically whether the flow is **benign** or an **attack**, and if it is an attack, **which kind**.

> **In plain words:** we show the computer millions of labelled examples of normal and malicious traffic. It learns the patterns, and then it can label traffic it has never seen.

---

## 2. Key results at a glance

| Task | Best model | Accuracy | Macro F1 |
|---|---|---|---|
| **Binary** (Benign vs Attack) | Random Forest | **99.74%** | 0.97 |
| **8-class** (attack category), natural imbalanced data | Random Forest | **99.59%** | 0.83 |
| **34-class** (exact attack type) | Random Forest | **99.45%** | 0.78 |
| **8-class**, balanced data (30k per class) | Random Forest (real-time simulation) | **93.76%** | 0.94 |

**Main takeaways**

- **Tree-based ensembles (Random Forest, XGBoost, LightGBM) beat the deep learning models** on this tabular data, and they train much faster.
- **DDoS, DoS and Mirai are almost perfectly detected** (≈100%). They produce very distinctive traffic.
- **The hardest classes are Web attacks, Brute Force, Reconnaissance and Spoofing.** They are rare and their traffic looks a lot like normal traffic.
- **Accuracy alone is misleading on imbalanced data.** On the natural dataset, 97.6% of rows are attacks, so a model can score 99% accuracy while still missing most rare attacks. That is why this README reports **macro F1** (which treats every class equally) alongside accuracy.

---

## 3. The dataset: CICIoT2023

| Property | Value |
|---|---|
| Source | Canadian Institute for Cybersecurity (CIC), University of New Brunswick |
| Testbed | 105 real IoT devices |
| Attacks | 33 attacks grouped into 7 categories, plus benign traffic (34 labels in total) |
| Files | 169 CSV files |
| Features | 46 numeric flow features + 1 `label` column |
| Download | <https://www.unb.ca/cic/datasets/iotdataset-2023.html> |

> The dataset is **not included** in this repository because it is very large. Download it from the link above.

### 3.1 Data used in the notebooks

To fit in memory, the notebooks read **10% of every CSV file** (`SAMPLING_FRACTION = 0.1`, `random_state = 42`), then remove empty columns, rows with missing values and duplicate rows. The result is **4,668,657 rows × 47 columns**.

Class distribution of that sample (34 labels):

| Label | Rows | Label | Rows |
|---|---:|---|---:|
| DDoS-ICMP_Flood | 721,320 | DDoS-UDP_Fragmentation | 28,807 |
| DDoS-UDP_Flood | 540,649 | DDoS-ACK_Fragmentation | 28,314 |
| DDoS-TCP_Flood | 450,251 | DNS_Spoofing | 17,837 |
| DDoS-PSHACK_Flood | 409,376 | Recon-HostDiscovery | 13,415 |
| DDoS-SYN_Flood | 405,994 | Recon-OSScan | 9,858 |
| DDoS-RSTFINFlood | 403,963 | Recon-PortScan | 8,031 |
| DDoS-SynonymousIP_Flood | 358,676 | DoS-HTTP_Flood | 7,143 |
| DoS-UDP_Flood | 332,135 | VulnerabilityScan | 3,779 |
| DoS-TCP_Flood | 267,386 | DDoS-HTTP_Flood | 2,902 |
| DoS-SYN_Flood | 203,098 | DDoS-SlowLoris | 2,341 |
| **BenignTraffic** | **110,410** | DictionaryBruteForce | 1,304 |
| Mirai-greeth_flood | 99,261 | BrowserHijacking | 577 |
| Mirai-udpplain | 88,671 | CommandInjection | 537 |
| Mirai-greip_flood | 75,259 | SqlInjection | 526 |
| DDoS-ICMP_Fragmentation | 45,090 | XSS | 375 |
| MITM-ArpSpoofing | 30,723 | Backdoor_Malware | 291 |
| | | Recon-PingSweep | 227 |
| | | Uploading_Attack | 131 |

Benign traffic is only **2.4%** of the data. The largest class (DDoS-ICMP_Flood) is about **5,500×** larger than the smallest (Uploading_Attack). This **extreme class imbalance** is the central challenge of the project.

### 3.2 The 46 input features

Each row describes a window of packets in a network flow.

| Group | Features | What they capture |
|---|---|---|
| Flow & timing | `flow_duration`, `Duration`, `IAT`, `Rate`, `Srate`, `Drate` | How long the flow lasts, the time between packets, and packet rates |
| Header | `Header_Length`, `Protocol Type` | Header size and the protocol number |
| TCP flag indicators | `fin_flag_number`, `syn_flag_number`, `rst_flag_number`, `psh_flag_number`, `ack_flag_number`, `ece_flag_number`, `cwr_flag_number` | Which TCP flags are set |
| TCP flag counts | `ack_count`, `syn_count`, `fin_count`, `urg_count`, `rst_count` | How often each flag appears in the flow |
| Application / protocol indicators | `HTTP`, `HTTPS`, `DNS`, `Telnet`, `SMTP`, `SSH`, `IRC`, `TCP`, `UDP`, `DHCP`, `ARP`, `ICMP`, `IPv`, `LLC` | 0/1 flags for the protocol in use |
| Packet-size statistics | `Tot sum`, `Min`, `Max`, `AVG`, `Std`, `Tot size`, `Number` | Sum, min, max, mean and spread of packet lengths; number of packets |
| Incoming vs outgoing statistics | `Magnitue`, `Radius`, `Covariance`, `Variance`, `Weight` | How incoming and outgoing packet sizes compare and vary together |

**Why these features can reveal attacks.** A SYN flood sends huge numbers of packets with the SYN flag set, so `syn_count` and `Rate` spike. A port scan touches many ports with tiny packets, so the size statistics drop. Brute-force and web attacks look much more like normal sessions, which is exactly why they are harder to detect.

---

## 4. Three ways to frame the problem (2, 8 and 34 classes)

The same data is studied at three levels of detail:

| Setting | Classes | Question answered |
|---|---|---|
| **Binary** | 2: `Benign`, `Attack` | *Is this traffic malicious?* |
| **8-class** | `Benign`, `DDoS`, `DoS`, `Mirai`, `Recon`, `Spoofing`, `Web`, `BruteForce` | *What kind of attack is it?* |
| **34-class** | Every original label | *Exactly which attack is it?* |

The 34 original labels are grouped into the 8 categories like this:

| Category | Original labels |
|---|---|
| **Benign** | BenignTraffic |
| **DDoS** | ACK_Fragmentation, HTTP_Flood, ICMP_Flood, ICMP_Fragmentation, PSHACK_Flood, RSTFINFlood, SlowLoris, SYN_Flood, SynonymousIP_Flood, TCP_Flood, UDP_Flood, UDP_Fragmentation |
| **DoS** | TCP_Flood, SYN_Flood, UDP_Flood, HTTP_Flood |
| **Mirai** | greip_flood, greeth_flood, udpplain |
| **Recon** | PingSweep, OSScan, PortScan, HostDiscovery, VulnerabilityScan |
| **Spoofing** | MITM-ArpSpoofing, DNS_Spoofing |
| **Web** | SqlInjection, CommandInjection, Backdoor_Malware, Uploading_Attack, XSS, BrowserHijacking |
| **BruteForce** | DictionaryBruteForce |

---

## 5. Project pipeline

```mermaid
flowchart LR
    A[CICIoT2023<br/>169 CSV files] --> B[Sample 10% of each file<br/>and combine]
    B --> C[Clean: drop empty columns,<br/>NaN rows, duplicates]
    C --> D[Map labels:<br/>2, 8 or 34 classes]
    D --> E[Stratified train/test split<br/>80% / 20%]
    E --> F[StandardScaler<br/>fit on train only]
    F --> G[Train model]
    G --> H[Evaluate: accuracy, precision,<br/>recall, F1, confusion matrix, ROC]
    H --> I[Feature importance]
    G --> J[Real-time simulation:<br/>predict flow by flow]
```

**Step by step**

1. **Load.** Read every CSV in the dataset folder and keep a random 10% of each one.
2. **Clean.** Drop columns that are completely empty, rows with missing values and duplicate rows.
3. **Label.** Keep the 34 original labels, or map them to 8 categories or to binary.
4. **Split.** Use 80% for training and 20% for testing. The split is *stratified*, so every class keeps the same proportion in both parts.
5. **Scale.** Standardize every feature to mean 0 and standard deviation 1. The scaler is fit on the training set only, so no information leaks from the test set.
6. **Train.** Fit a model (see [Section 7](#7-models-explained)).
7. **Evaluate.** Report accuracy, macro precision, recall and F1, the per-class report, the confusion matrix and ROC curves.
8. **Explain.** Rank which features the model relied on most.

### Balanced datasets

Several notebooks use pre-built **balanced** subsets, so that rare attacks are not drowned out:

| File | Composition | Used by |
|---|---|---|
| `balanced_dataset.csv` | 8 classes × 25,000 rows = 200,000 | `random8class.ipynb` (Random Forest + 5-fold CV) |
| `balanced_dataset1.csv` | Benign 175,000 + 7 attack classes × 25,000 = 350,000 | `random8class.ipynb` (1D-CNN, XGBoost) |
| `balanced_dataset3.csv` | 8 classes × 30,000 rows = 240,000 | DNN, MLP, RNN, CNN+LSTM, TabNet, AdaBoost, Logistic Regression, real-time simulation |

> The script that created these CSVs is **not** in this repository. To rebuild a similar file, see [Section 11.3](#113-recreate-the-balanced-dataset).

---

## 6. Repository structure

| Notebook | Model | Data | Classes |
|---|---|---|---|
| `randombinary.ipynb` | Random Forest | Full 10% sample | 2 |
| `ligthgbmbinary.ipynb` | LightGBM | Full 10% sample | 2 |
| `random8class.ipynb` | Random Forest, plus 1D-CNN and XGBoost on balanced data | Full sample + balanced sets | 8 |
| `xgboost8class.ipynb` | XGBoost (with train/test learning curves) | Full 10% sample | 8 |
| `ligthgbm8.ipynb` | LightGBM | Full 10% sample | 8 |
| `random34class.ipynb` | Random Forest | Full 10% sample | 34 |
| `lightgbm34class.ipynb` | LightGBM | Full 10% sample | 34 |
| `random.ipynb` | Random Forest per IoT device category (needs a `device` column; otherwise runs on all traffic) | Full 10% sample | 34 |
| `Logistic Regression.ipynb` | Multinomial Logistic Regression | `balanced_dataset3.csv` | 8 |
| `adaboost.ipynb` | AdaBoost | `balanced_dataset3.csv` | 8 |
| `MLP.ipynb` | Deep Multi-Layer Perceptron (Keras) | `balanced_dataset3.csv` | 8 |
| `DNN.ipynb` | Deep Neural Network tuned with Keras Tuner | `balanced_dataset3.csv` | 8 |
| `RNN.ipynb` | Recurrent Neural Network (PyTorch) + SMOTE | `balanced_dataset3.csv` | 8 |
| `lstm+cnn.ipynb` | Hybrid CNN + LSTM (Keras) | `balanced_dataset3.csv` | 8 |
| `tabnet.ipynb` | TabNet (attention-based model for tables) | `balanced_dataset3.csv` | 8 |
| `realtime simulation.ipynb` | Random Forest, flow-by-flow prediction | `balanced_dataset3.csv` | 8 |

---

## 7. Models explained

### Classical machine learning

| Model | How it works, in one line | Configuration used |
|---|---|---|
| **Logistic Regression** | Draws straight-line boundaries between classes; a simple baseline. | multinomial, `max_iter=1000` |
| **Random Forest** | Many decision trees vote; each tree sees a random part of the data. | 100 trees (200 in the real-time simulation), `n_jobs=-1` |
| **AdaBoost** | Builds small trees one after another, each focusing on the previous one's mistakes. | 400 trees of depth 3, `learning_rate=0.7` |
| **XGBoost** | Gradient-boosted trees: each new tree corrects the remaining error. | 200 trees, depth 8, `lr=0.1`, `subsample=0.8`, `colsample_bytree=0.8`, `tree_method='hist'` |
| **LightGBM** | A faster gradient-boosting library that grows trees leaf by leaf. | 64 leaves, `lr=0.05`, feature and bagging fraction 0.8, up to 200 rounds with early stopping |

### Deep learning

| Model | Architecture | Training |
|---|---|---|
| **MLP** | Dense 512 → 256 → 128 → 64 (ReLU, Dropout 0.3) → Softmax | Adam `lr=1e-4`, batch 128, up to 100 epochs, early stopping, ReduceLROnPlateau |
| **DNN (auto-tuned)** | 2–5 dense layers with 32–256 units and dropout 0.1–0.5, chosen automatically | Keras Tuner **Hyperband** searches layers, units, dropout and learning rate |
| **1D-CNN** | Conv1D 32 → Pool → Conv1D 64 → Pool → Dense 128 → Dense 64 → Softmax | Adam, 10 epochs, batch 32 |
| **CNN + LSTM hybrid** | Two parallel branches, Conv1D (128 → 64) and LSTM (128 → 64), concatenated → Dense 256 → 128 → Softmax | Adam `lr=1e-3`, up to 50 epochs, early stopping |
| **RNN (PyTorch)** | Simple RNN → Dropout 0.3 → Linear | Grid search over hidden size {32, 64} and layers {1, 2} with 5-fold CV; cosine LR schedule; SMOTE oversampling; outlier clipping (IQR); removal of features correlated above 0.8; two engineered ratio features |
| **TabNet** | Attention-based network built for tabular data (`n_d=n_a=32`, 5 decision steps) | Adam `lr=1e-2`, batch 2048, class weights (BruteForce ×2, Recon ×2, Web ×1.5), log-transform of `Rate`, `Srate` and `IAT` |

---

## 8. Results in detail

> These numbers come from the saved notebook outputs, recorded **before** the fixes listed in [Section 12.1](#121-fixes-applied-to-the-code). Re-run the notebooks to refresh them.

### 8.1 Full (imbalanced) 10% sample, 20% test set

| Notebook | Task | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---|---:|---:|---:|---:|
| `randombinary` | Binary RF | **0.9974** | 0.97 | 0.98 | **0.97** |
| `ligthgbmbinary` | Binary LightGBM | 0.9964 | 0.95 | 0.98 | 0.96 |
| `random8class` | 8-class RF | **0.9959** | 0.958 | 0.789 | **0.834** |
| `xgboost8class` | 8-class XGBoost | 0.9953 | 0.889 | 0.745 | 0.777 |
| `ligthgbm8` | 8-class LightGBM | 0.9940 | 0.734 | 0.729 | 0.729 |
| `random34class` | 34-class RF | **0.9945** | 0.917 | 0.755 | **0.780** |

> **Reading the binary scores.** The binary Random Forest's scikit-learn "F1" of 0.9987 treats *malicious* as the positive class. The more honest view is the per-class one: **Benign** gets precision 0.93, recall 0.96 and F1 0.95; **Malicious** gets 1.00 / 1.00 / 1.00.

**8-class Random Forest: per-class performance**

| Class | Precision | Recall | F1 | Test rows |
|---|---:|---:|---:|---:|
| Benign | 0.91 | 0.98 | 0.94 | 22,082 |
| BruteForce | 0.99 | **0.40** | 0.57 | 261 |
| DDoS | 1.00 | 1.00 | 1.00 | 679,537 |
| DoS | 1.00 | 1.00 | 1.00 | 161,953 |
| Mirai | 1.00 | 1.00 | 1.00 | 52,638 |
| Recon | 0.88 | 0.79 | 0.83 | 6,306 |
| Spoofing | 0.90 | 0.86 | 0.88 | 9,712 |
| Web | 0.99 | **0.29** | 0.45 | 487 |

Even with 99.6% overall accuracy, the model catches only **40% of brute-force** and **29% of web attacks**. They are simply too rare in the natural data. This is the motivation for the balanced experiments below.

**34-class: the hardest labels** (Random Forest recall): Uploading_Attack 0.00, Backdoor_Malware 0.07, Recon-PingSweep 0.07, XSS 0.08 and SqlInjection 0.11. All of them have fewer than 600 rows in the sample.

### 8.2 Balanced dataset (`balanced_dataset3.csv`, 8 classes × 30,000)

With every class equally common, accuracy and macro F1 become a fair comparison.

| Model | Test Accuracy | Macro F1 |
|---|---:|---:|
| **Random Forest** (real-time simulation, 10% test) | **0.9376** | **0.94** |
| AdaBoost | 0.8539 | 0.85 |
| DNN (Keras Tuner) | 0.79 | 0.79 |
| CNN + LSTM | 0.7834 | 0.78 |
| MLP | 0.7796 | 0.78 |
| TabNet | 0.77 | 0.77 |
| RNN (PyTorch) | 0.75 | 0.76 |
| Logistic Regression | 0.66 | 0.66 |

Other balanced experiments in `random8class.ipynb`:

| Model | Data | Accuracy | Macro F1 |
|---|---|---:|---:|
| Random Forest, `class_weight='balanced'` | `balanced_dataset.csv` (8 × 25k) | 0.93 | 0.93 |
| ↳ 5-fold cross-validation | same | **0.924 ± 0.004** | n/a |
| XGBoost | `balanced_dataset1.csv` (350k) | 0.94 | 0.92 |
| 1D-CNN | `balanced_dataset1.csv` (350k) | 0.81 | 0.73 |

**Observations**

- **Random Forest is the strongest and most consistent model** in every setting.
- Every model detects **Mirai almost perfectly** (F1 ≈ 1.00). Even Logistic Regression scores 0.99.
- Once the data is balanced, **Web and BruteForce recall jumps** (for Random Forest, from 0.29/0.40 to about 0.95/0.97). Most of the earlier weakness came from imbalance, not from the model.
- **Recon and Spoofing stay the hardest**, at F1 0.86–0.88 even for the best model. They are often confused with Benign traffic.
- The **deep learning models stall at about 75–79%**. Each row is a single, independent flow summary, so there is no real sequence for RNNs or LSTMs to exploit, and gradient-boosted or bagged trees usually handle this kind of tabular data better.

---

## 9. Real-time detection simulation

`realtime simulation.ipynb` imitates a live IDS:

1. Train a Random Forest (200 trees) on 90% of `balanced_dataset3.csv` (216,000 flows).
2. Feed the remaining **24,000 flows one at a time**, as if they were arriving from the network.
3. For each flow, print the true label and the predicted label:

```
Real-time anomaly detection simulation started...

Row 1: True -> Benign, Predicted -> Benign
Row 2: True -> BruteForce, Predicted -> BruteForce
Row 3: True -> Benign, Predicted -> Benign
Row 4: True -> Recon, Predicted -> Recon
Row 5: True -> Spoofing, Predicted -> Recon
...
Simulation finished.
Simulation Accuracy: 93.76%
```

**Per-class results of the simulation**

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Benign | 0.88 | 0.92 | 0.90 |
| BruteForce | 0.93 | 0.97 | 0.95 |
| DDoS | 1.00 | 1.00 | 1.00 |
| DoS | 1.00 | 1.00 | 1.00 |
| Mirai | 1.00 | 1.00 | 1.00 |
| Recon | 0.91 | 0.83 | 0.86 |
| Spoofing | 0.93 | 0.84 | 0.88 |
| Web | 0.86 | 0.95 | 0.90 |
| **Overall** | **0.94** | **0.94** | **0.94** |

This shows that a trained model can label each incoming flow on its own, which is how a deployed IDS would be used.

---

## 10. Which features matter most?

Random Forest feature importance (top 10, 8-class model on the full sample):

| Rank | Feature | Importance | Meaning |
|---:|---|---:|---|
| 1 | `IAT` | **0.497** | Inter-arrival time between packets |
| 2 | `Min` | 0.048 | Smallest packet length in the flow |
| 3 | `flow_duration` | 0.043 | How long the flow lasts |
| 4 | `Magnitue` | 0.037 | Combined size of incoming and outgoing packets |
| 5 | `AVG` | 0.037 | Average packet length |
| 6 | `Protocol Type` | 0.034 | Protocol number |
| 7 | `Max` | 0.031 | Largest packet length |
| 8 | `Header_Length` | 0.031 | Header size |
| 9 | `Tot sum` | 0.029 | Total bytes |
| 10 | `Tot size` | 0.025 | Packet size |

`IAT` is the top feature in **every** Random Forest experiment (binary, 8-class, 34-class and balanced). Packet timing and packet size are the strongest signals of malicious behaviour. TCP-flag counters (`rst_count`, `urg_count`, `syn_count`) also rank highly, especially in the binary model.

---

## 11. How to run the project

### 11.1 Install the requirements

Python 3.11 was used (Anaconda).

```bash
git clone https://github.com/bodapatisaikrishna/IOT-Intrusion-Detection-System-.git
```

```bash
cd IOT-Intrusion-Detection-System-
```

```bash
pip install pandas numpy scikit-learn matplotlib seaborn xgboost lightgbm imbalanced-learn tensorflow keras-tuner torch pytorch-tabnet shap jupyter
```

### 11.2 Download the dataset

1. Download **CICIoT2023** (the CSV version) from <https://www.unb.ca/cic/datasets/iotdataset-2023.html>.
2. Put all 169 CSV files in one folder.
3. In each notebook, change the path near the top to your own location:
   - `DATASET_PATH = '...'` in the notebooks that read the full dataset (`randombinary`, `random8class`, `random34class`, `xgboost8class`, `ligthgbm*`, `lightgbm34class`, `random`)
   - `pd.read_csv('...balanced_dataset3.csv')` or `file_path = '...'` in the notebooks that read a balanced dataset

> **Memory tip.** Loading 10% of the dataset gives about 4.7 million rows and needs a lot of RAM. If the kernel crashes, lower `SAMPLING_FRACTION` to `0.05` or `0.02`.

### 11.3 Recreate the balanced dataset

This snippet is a reconstruction of how a file like `balanced_dataset3.csv` can be built, not the original script. Classes with fewer than 30,000 rows (BruteForce, Web) are oversampled with replacement.

```python
import glob, os
import pandas as pd

DATASET_PATH = "path/to/CICIoT2023"          # folder with the 169 CSV files
N_PER_CLASS = 30_000

category_map = {
    "BenignTraffic": "Benign",
    **{k: "DDoS" for k in ["DDoS-ACK_Fragmentation", "DDoS-HTTP_Flood", "DDoS-ICMP_Flood",
        "DDoS-ICMP_Fragmentation", "DDoS-PSHACK_Flood", "DDoS-RSTFINFlood", "DDoS-SlowLoris",
        "DDoS-SYN_Flood", "DDoS-SynonymousIP_Flood", "DDoS-TCP_Flood", "DDoS-UDP_Flood",
        "DDoS-UDP_Fragmentation"]},
    **{k: "DoS" for k in ["DoS-TCP_Flood", "DoS-SYN_Flood", "DoS-UDP_Flood", "DoS-HTTP_Flood"]},
    **{k: "Recon" for k in ["Recon-PingSweep", "Recon-OSScan", "Recon-PortScan",
        "Recon-HostDiscovery", "VulnerabilityScan"]},
    **{k: "Web" for k in ["SqlInjection", "CommandInjection", "Backdoor_Malware",
        "Uploading_Attack", "XSS", "BrowserHijacking"]},
    "DictionaryBruteForce": "BruteForce",
    "MITM-ArpSpoofing": "Spoofing", "DNS_Spoofing": "Spoofing",
    **{k: "Mirai" for k in ["Mirai-greip_flood", "Mirai-greeth_flood", "Mirai-udpplain"]},
}

df = pd.concat(pd.read_csv(f) for f in glob.glob(os.path.join(DATASET_PATH, "*.csv")))
df = df.dropna().drop_duplicates()
df["label"] = df["label"].map(category_map)
df = df.dropna(subset=["label"])

balanced = (df.groupby("label", group_keys=False)
              .apply(lambda g: g.sample(N_PER_CLASS, replace=len(g) < N_PER_CLASS, random_state=42)))
balanced.to_csv("balanced_dataset3.csv", index=False)
```

### 11.4 Run the notebooks

```bash
jupyter notebook
```

Suggested reading order:

1. `randombinary.ipynb`: the simplest version of the problem
2. `random8class.ipynb`: attack categories, imbalanced and balanced
3. `random34class.ipynb`: fine-grained attack types
4. `xgboost8class.ipynb` and `ligthgbm8.ipynb`: boosting comparison
5. `MLP.ipynb`, `DNN.ipynb`, `lstm+cnn.ipynb`, `RNN.ipynb`, `tabnet.ipynb`: deep learning comparison
6. `realtime simulation.ipynb`: the live-detection demo

---

## 12. Known limitations

These are worth knowing before you reuse the code or the numbers.

### 12.1 Fixes applied to the code

| Issue | Notebooks | Fix |
|---|---|---|
| `VulnerabilityScan` rows (3,779) were silently dropped, because the label map used the wrong key `Recon-VulnerabilityScan` | `random8class`, `xgboost8class`, `ligthgbm8`, `ligthgbmbinary` | Key corrected to `VulnerabilityScan`, so these rows are now mapped to **Recon** / **Attack** |
| Early stopping used the **test set** | `ligthgbm8`, `ligthgbmbinary`, `lightgbm34class`, `tabnet` | Early stopping now uses a 10% validation split taken from the training data |
| SMOTE ran **before** the train/test split (synthetic test rows), the best epoch was picked on **test** accuracy, and fill values, clipping bounds, scaler and correlation filter were fit on all data | `RNN` | Split first; every preprocessing step and SMOTE are fit on training data only; checkpoints are chosen on a validation split |
| Scaler fit on all data before the split | `MLP`, `DNN`, `lstm+cnn`, `tabnet` | Split first, then fit the scaler on training data only (`lstm+cnn` split is now stratified too) |
| Variables that only existed from an earlier run (`feature_names`, `y_test_proba`) | `randombinary`, `random8class` | Defined in the cell, so the notebooks run top to bottom |
| Typo `'Be2nign'` | `random8class` | Corrected to `'Benign'` |
| Devices assigned **at random** because CICIoT2023 has no `device` column | `random` | No random devices any more; without a `device` column, all traffic is analysed as one group |
| Report showed class numbers 0–7 | `adaboost` | Shows class names |

> **Important:** the saved outputs inside the notebooks, and the numbers in [Section 8](#8-results-in-detail), come from the runs **before** these fixes. Re-run the notebooks to get updated results. Expect small changes for LightGBM, TabNet, MLP, DNN and CNN+LSTM, a larger (probably lower) change for the RNN, and slightly better Recon numbers in the 8-class and binary runs now that `VulnerabilityScan` is included.

### 12.2 Remaining limitations

- **Hard-coded paths.** Every notebook points to a local folder, so you must edit the paths (see [11.2](#112-download-the-dataset)).
- **Balanced CSVs are not included,** and neither is the script that produced them.
- **`lightgbm34class.ipynb` has no saved results.** Its saved output stops before training finished.
- **Duplicates across the split.** Similar flows can still appear in both train and test, which can make scores look better than they would on traffic from a new network.
- **`IAT` dominates.** It carries about 50% of the importance in some models. Before trusting the model on another network, check whether `IAT` reflects real attack behaviour or an artefact of how the dataset was captured.
- **Simulation is offline.** The real-time demo replays CSV rows; it does not capture live packets.

---

## 13. Future work

- Train on 100% of the data with out-of-core tools (Dask, Polars, or LightGBM on files).
- Use SMOTE, class weights or focal loss on the **full** imbalanced data, instead of separate balanced subsets.
- Run hyperparameter search for Random Forest, XGBoost and LightGBM.
- Use a **hierarchical IDS**: a binary detector first, then an attack-type classifier only for flagged traffic.
- Explain predictions with **SHAP** for each class.
- Deploy as a live service: capture packets (Scapy, CICFlowMeter), extract the same 46 features and serve the model through FastAPI.
- Test on another IoT dataset (for example TON_IoT or Bot-IoT) to check generalization.
- Save the trained models (`joblib`) and add a `requirements.txt`.

---

## 14. References

- E. C. P. Neto, S. Dadkhah, R. Ferreira, A. Zohourian, R. Lu, A. A. Ghorbani. **"CICIoT2023: A Real-Time Dataset and Benchmark for Large-Scale Attacks in IoT Environment."** *Sensors*, 23(13), 5941, 2023.
- CICIoT2023 dataset: <https://www.unb.ca/cic/datasets/iotdataset-2023.html>
- Libraries: [scikit-learn](https://scikit-learn.org), [XGBoost](https://xgboost.readthedocs.io), [LightGBM](https://lightgbm.readthedocs.io), [TensorFlow/Keras](https://www.tensorflow.org), [PyTorch](https://pytorch.org), [pytorch-tabnet](https://github.com/dreamquark-ai/tabnet), [imbalanced-learn](https://imbalanced-learn.org)

---

**Author:** [@bodapatisaikrishna](https://github.com/bodapatisaikrishna)

If you found this project useful, please consider giving it a ⭐.
