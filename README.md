# Baron — Federated Edge Video Anomaly Detection

Baron is a distributed, privacy-preserving visual surveillance system in which low-cost physical edge camera nodes collaboratively learn normal scene patterns using **label-free, one-class Federated Learning**—avoiding cloud video streaming, recurring fees, and anomaly-labeled training data.

---

## Project Structure

```text
Baron/
├── configs/
│   └── config.yaml          # All hyperparameters, thresholds, TLS & paths in one place
├── data/                    # Ignored by git (.gitignore)
│   ├── ucsd_ped2/           # UCSD Ped2 (Train/ & Test/)
│   └── shanghaitech/        # ShanghaiTech Campus (training/ & testing/)
├── src/
│   ├── config.py            # YAML config loader & path/device resolution
│   ├── capture/             # Webcam capture, 128x128 grayscale + frame diff, dataset loaders
│   ├── model/               # PyTorch 2-channel CAE, frame-diff baseline, worst-patch + 8/10 scorer, ONNX
│   ├── fl/                  # Flower ClientApp (SuperNode), ServerApp (SuperLink), TLS cert helpers
│   ├── alerts/              # MQTT TLS publisher, Python Alert Ingestion Service, SQLite & edge runner
│   └── dashboard/           # Streamlit live UI
├── experiments/             # Scripts for E1–E6 + plotting
├── requirements.txt
└── README.md
```

---

## Setup

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### Datasets (Optional for Local Smoke Tests)

Place datasets under `data/` (git-ignored):
- **UCSD Ped2**: `data/ucsd_ped2/Train/Train001/*.tif` and `data/ucsd_ped2/Test/Test001/*.tif` (+ `Test001_gt/` or `UCSDped2.m`)
- **ShanghaiTech**: `data/shanghaitech/training/frames/` and `data/shanghaitech/testing/frames/` (+ `test_frame_mask/*.npy`)

If datasets are absent and `experiments.synthetic_fallback: true` in `configs/config.yaml`, Baron automatically generates deterministic multi-scene synthetic surveillance clips for testing.

---

## Running Components

### 1. TLS-Encrypted Federated Learning (Flower SuperLink / SuperNode)

Generate self-signed TLS certificates and print the `flower-superlink` / `flower-supernode` commands:

```bash
python -m src.fl.server_app --init-certs
```

Or run the federated training simulation (FedAvg / FedProx across ≥3 nodes):

```bash
python -m src.fl.run_simulation --dataset ucsd_ped2 --rounds 10 --clients 3
```

### 2. Alert Ingestion Service (Mosquitto MQTT TLS -> SQLite)

Start Mosquitto (TLS port `8883`) and run:

```bash
python -m src.alerts.ingestion_service
```

### 3. Live Edge Camera Node (ONNX Runtime + Per-Node Percentile + 8-of-10 Trigger)

```bash
python -m src.alerts.edge_runner --camera-id cam-01 --synthetic --max-frames 200
```

### 4. Streamlit Live Dashboard

```bash
streamlit run src/dashboard/app.py
```

---

## Empirical Experiments (E1–E6)

| No. | Experiment | Comparison | Measured Metrics | Script |
|---|---|---|---|---|
| **E1** | Training strategy on local scenes | Local-only, Centralized, FedAvg, FedAvg + local fine-tuning | Live-computable ROC AUC, F1, false alarms/hr | `experiments/e1_training_strategies.py` |
| **E2** | Detector baseline (UCSD Ped2 & ShanghaiTech) | 2-ch CAE (worst-patch) vs. simple frame differencing | Live ROC AUC + per-video min-max normalized AUC | `experiments/e2_detector_baseline.py` |
| **E3** | Cross-scene heterogeneity (13 scenes & local) | FedAvg vs. FedProx | Per-scene ROC AUC and mean AUC | `experiments/e3_cross_scene_heterogeneity.py` |
| **E4** | Cold-start adaptation | Global-model initialization vs. training from scratch | Local epochs to reach 95% of scratch final AUC | `experiments/e4_cold_start_adaptation.py` |
| **E5** | Network traffic & privacy verification | Federated traffic vs. 2 Mbps & 200 kbps video streaming | Bytes captured (Wireshark/serialized) + zero-raw-video check | `experiments/e5_network_privacy_audit.py` |
| **E6** | Edge inference & training performance | PyTorch vs. ONNX Runtime | FPS, alert latency (seconds), local training time/round | `experiments/e6_edge_performance.py` |

Run all experiments and generate plots in `artifacts/plots/`:

```bash
python -m experiments.run_all --dataset ucsd_ped2
# Or quick smoke run:
python -m experiments.run_all --dataset ucsd_ped2 --quick
```
