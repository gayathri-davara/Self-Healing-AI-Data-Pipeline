# Self-Healing AI Data Pipeline

### An Adaptive Framework for Bottleneck Detection and Performance Recovery in Deep Learning Training

A self-healing AI data pipeline that monitors deep learning training performance, detects data-loading bottlenecks, and automatically tests configuration changes to improve data delivery to the GPU.

---

## 1. Project Overview

Deep learning models require a continuous supply of training data to keep the GPU productively occupied.

During training:
- The CPU loads and preprocesses images.
- DataLoader workers prepare batches in parallel.
- Prepared batches are transferred to GPU memory.
- The GPU performs forward propagation, loss calculation, backpropagation, and weight updates.

When CPU-side data preparation becomes slower than GPU computation, the GPU may have to wait for the next batch. This reduces training efficiency and throughput.

Our project addresses this problem by developing a **Self-Healing AI Data Pipeline** that monitors runtime performance, identifies possible bottlenecks, and automatically tests alternative pipeline configurations.

## 2. Project Objectives

1. Develop a baseline deep learning training pipeline.
2. Monitor CPU/GPU utilization, data-wait time, and training throughput.
3. Detect and diagnose performance degradation during training.
4. Automatically test pipeline configuration changes, such as worker count and augmentation placement.
5. Evaluate configuration changes and retain beneficial adjustments while rolling back unsuccessful ones.

## 3. Proposed Architecture

The architecture consists of two connected paths.

**A. Training Data Path**

1. Imagenette dataset
2. DataLoader
3. Parallel CPU workers
4. Image preprocessing and batching
5. Pinned host memory and batch transfer
6. GPU-based CNN training

**B. Monitoring and Self-Healing Path**

1. Runtime performance monitoring
2. Bottleneck detection
3. Performance diagnosis
4. Adaptive controller
5. Configuration adjustment
6. Performance evaluation
7. Keep or rollback decision

```mermaid
flowchart TD
    A[Imagenette Dataset] --> B[DataLoader]
    B --> C[Parallel CPU Workers]
    C --> D[Preprocessing and Batching]
    D --> E[Pinned Host Memory]
    E --> F[CUDA Transfer]
    F --> G[GPU CNN Training]

    G --> H[Runtime Monitor]
    H --> I[Bottleneck Detection]
    I --> J[Diagnosis]
    J --> K[Adaptive Controller]
    K --> L[Try Configuration Change]
    L --> M[Evaluate Throughput]
    M --> N{Improvement >= 5%?}
    N -->|Yes| O[Keep Configuration]
    N -->|No| P[Rollback Configuration]
    O --> H
    P --> H
```

The controller changes data-pipeline settings; it does not change the CNN model architecture.

## 4. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| PyTorch | Deep learning and CNN training |
| CUDA | GPU computation |
| Kornia | GPU-based image augmentation |
| NumPy | Numerical operations |
| Pandas | Experiment data analysis |
| Matplotlib | Result visualization |
| Streamlit | Interactive monitoring dashboard |
| Plotly | Interactive charts |
| psutil | CPU and system monitoring |
| pynvml | NVIDIA GPU monitoring |

## 5. Dataset

This project uses the **Imagenette** image classification dataset.

Dataset details:

| Parameter | Value |
|---|---:|
| Dataset | Imagenette |
| Training images | 9,469 |
| Validation images | 3,925 |
| Image dimensions | 128 × 128 |
| Image channels | RGB |
| Task | Image classification |

The dataset is prepared locally using `prepare_data.py`.

The downloaded dataset is not included in this GitHub repository because of its size. It is downloaded and prepared when the setup script is executed.

## 6. How the Project Works

### Step 1: Data Preparation

The dataset is downloaded and prepared for model training.

### Step 2: Baseline Training

A baseline CNN training pipeline is executed using a fixed configuration.

The baseline provides reference measurements for comparison.

### Step 3: Runtime Monitoring

The monitoring module collects performance information, including:

- Data-wait time
- Training step time
- Images processed per second
- CPU utilization
- GPU utilization
- Current worker configuration
- Augmentation device

### Step 4: Bottleneck Detection

The system examines recent performance measurements to identify possible data-loading slowdowns.

The configured data-wait trigger is greater than 15% over the rolling monitoring window.

### Step 5: Adaptive Diagnosis

The system investigates possible causes, such as CPU pressure and slow data preparation.

### Step 6: Configuration Adjustment

The adaptive controller tests possible changes, including:

- Increasing the number of data-loading workers.
- Moving image augmentation from CPU to GPU.

### Step 7: Evaluation and Recovery

The system compares throughput after the configuration change.

- If throughput improves by at least 5%, the change is retained.
- If the improvement is insufficient or performance becomes worse, the previous configuration is restored.

### Step 8: Dashboard Visualization

The Streamlit dashboard displays training performance, bottleneck information, and recovery events.

## 7. Experimental Results

The project was evaluated using baseline and adaptive training experiments.

### Baseline and Adaptive Comparison

| Metric | Baseline | Adaptive |
|---|---:|---:|
| Training steps | 1,500 | 1,500 |
| Validation accuracy | 70.42% | 68.84% |
| Final-step throughput | 855.7 images/s | 856.6 images/s |
| Automatic recovery | No | Yes |

### Bottleneck Analysis

| Condition | Data-wait share | Throughput |
|---|---:|---:|
| Normal | 38% | 858.60 images/s |
| CPU overload | 93% | 642.35 images/s |

The experiment shows that CPU overload increased data waiting and reduced throughput.

### Adaptive Recovery Observation

Two slowdown episodes were recorded during adaptive training.

**First episode:**
- Detected at step 322.
- Data-wait share: 20%.
- CPU utilization: 80%.
- Increasing workers from 2 to 4 produced only a 2% throughput improvement, so the change was rolled back.
- Moving augmentation to GPU caused throughput to decrease, so that trial was also rolled back.

**Second episode:**
- Detected at step 957.
- Data-wait share: approximately 98.8%.
- CPU utilization: approximately 99.3%.
- Initial throughput: 9.07 images/s.
- GPU augmentation was retained at step 997.
- Throughput increased to 149.57 images/s, a reported improvement of approximately 1,549% over the stalled rate.
- The original settings were restored later at step 1237.

### Results Interpretation

The experiments demonstrate that the pipeline can detect performance degradation, test configuration changes, and roll back unsuccessful adjustments.

The severe slowdown episode showed a substantial throughput recovery. However, the recovered throughput remained below the healthy reference rate.

These are single-run experimental results, not statistical averages across repeated runs.

**Important measurement limitation:** Data-wait share is an indicator of time spent waiting for input data. It is not the same as GPU idle time. Direct GPU idle-time reduction has not yet been established by these experiments.

## 8. Project Structure

```text
Self-Healing-AI-Data-Pipeline/
│
├── benchmarks/
│   └── Benchmark and plotting scripts
│
├── dashboard/
│   └── app.py
│
├── data/
│   └── Dataset files (downloaded locally)
│
├── pipeline/
│   ├── data.py
│   ├── model.py
│   ├── monitor.py
│   ├── gpu.py
│   ├── diagnose.py
│   ├── controller.py
│   ├── actions.py
│   └── memory.py
│
├── results/
│   ├── baseline.csv
│   ├── baseline_summary.json
│   ├── adaptive.csv
│   ├── adaptive_summary.json
│   └── adaptive_events.jsonl
│
├── stress/
│   └── CPU stress utilities
│
├── check_problem.py
├── prepare_data.py
├── train_baseline.py
├── train_adaptive.py
├── colab_run.ipynb
├── requirements.txt
├── .gitignore
└── README.md
```

## 9. Installation and Setup

### Prerequisites

- Python 3.11 recommended
- NVIDIA GPU recommended
- Compatible NVIDIA drivers
- CUDA-enabled PyTorch installation for GPU training
- Git

### Step 1: Clone the Repository

```bash
git clone https://github.com/gayathri-davara/Self-Healing-AI-Data-Pipeline.git
```

### Step 2: Navigate to the Project

```bash
cd Self-Healing-AI-Data-Pipeline
```

### Step 3: Create a Virtual Environment

Windows:

```powershell
python -m venv .venv
```

Activate it:

```powershell
.venv\Scripts\Activate.ps1
```

### Step 4: Install Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Make sure PyTorch is installed with a CUDA-compatible build if GPU training is required. Follow the official PyTorch installation instructions for your system.

### Step 5: Prepare the Dataset

```powershell
python prepare_data.py
```

This downloads and prepares the Imagenette dataset.

## 10. Running the Project

Run the following commands from the project root directory.

### A. Run Baseline Training

```powershell
python train_baseline.py --workers 2 --name baseline
```

### B. Run Adaptive Training

```powershell
python train_adaptive.py --workers 2 --name adaptive
```

### C. Analyze Bottlenecks

```powershell
python check_problem.py results/baseline.csv
```

### D. Launch the Dashboard

```powershell
python -m streamlit run dashboard/app.py
```

The dashboard opens in your browser and displays available experiment information.

## 11. Important Output Files

| File | Description |
|---|---|
| `baseline.csv` | Baseline training measurements |
| `adaptive.csv` | Adaptive training measurements |
| `baseline_summary.json` | Baseline experiment summary |
| `adaptive_summary.json` | Adaptive experiment summary |
| `adaptive_events.jsonl` | Adaptive controller decisions |

These files help analyze training performance, bottlenecks, and recovery behaviour.

## 12. Key Features

- Parallel CPU data loading
- GPU-based CNN training
- Runtime performance monitoring
- Data-loading bottleneck detection
- Adaptive worker configuration
- CPU/GPU augmentation switching
- Automatic trial evaluation
- Keep and rollback mechanism
- Recovery event logging
- Interactive Streamlit dashboard

## 13. Limitations

The current implementation has the following limitations:

1. GPU idle-time reduction has not been directly measured.
2. Experiments have not yet been repeated across multiple random seeds.
3. RAM and GPU memory usage are not recorded as complete per-step measurements.
4. Adaptive training accuracy was slightly lower than baseline accuracy in the reported single runs.
5. A completed hand-tuned benchmark comparison is not available.
6. The recovered throughput during the severe slowdown remained below the healthy reference rate.

## 14. Future Enhancements

- Directly measure GPU idle time and utilization.
- Improve bottleneck diagnosis and adaptive decision-making.
- Add RAM and GPU memory monitoring.
- Perform repeated experiments using multiple random seeds.
- Compare baseline, hand-tuned, and adaptive configurations under identical conditions.
- Evaluate the pipeline using larger datasets and different GPU hardware.
- Explore multi-GPU and distributed training environments.

## 15. Expected Outcome

The project demonstrates a monitoring-driven and adaptive data pipeline that can identify performance degradation, test alternative configurations, and recover from unsuccessful adjustments.

The long-term goal is to reduce avoidable GPU waiting and improve deep learning training efficiency through automatic pipeline optimization.

## 16. References

- [PyTorch DataLoader Documentation](https://docs.pytorch.org/docs/stable/data.html)
- [PyTorch Datasets and DataLoaders Tutorial](https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html)
- [PyTorch CUDA Documentation](https://docs.pytorch.org/docs/stable/cuda.html)
- [Kornia Documentation](https://kornia.readthedocs.io/)
- [Streamlit Documentation](https://docs.streamlit.io/)

---

## Author

**Project:** Self-Healing AI Data Pipeline

**GitHub Repository:**  
https://github.com/gayathri-davara/Self-Healing-AI-Data-Pipeline

