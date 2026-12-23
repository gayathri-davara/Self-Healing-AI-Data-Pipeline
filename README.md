# Self-Healing AI Data Pipeline

### An Adaptive and Fault-Tolerant Data Pipeline for Efficient Deep Learning Training

---

## 1. Project Overview

The **Self-Healing AI Data Pipeline** is designed to identify data-loading bottlenecks during deep learning model training and automatically adjust pipeline configurations to improve training throughput.

In deep learning applications, GPUs depend on a continuous supply of training data. When CPU preprocessing, data loading, or memory transfers become slow, the GPU may wait for data instead of performing computations.

This project implements an adaptive pipeline that monitors training performance, detects slowdowns, diagnoses potential bottlenecks, and attempts configuration changes to recover performance.

The system uses a CNN model trained on the Imagenette dataset and provides a Streamlit dashboard for monitoring and visualizing pipeline performance.

## 2. Problem Statement

During deep learning training, inefficient data loading and preprocessing can cause delays in delivering batches to the GPU.

This can increase data-wait time, reduce training throughput, and affect overall pipeline efficiency.

Traditional pipelines generally use fixed configurations and may not respond automatically when runtime conditions change.

Therefore, an adaptive data pipeline is required to monitor performance, detect bottlenecks, and dynamically adjust pipeline configurations.

## 3. Objectives

1. Develop a parallel AI data pipeline for efficient deep learning training.
2. Monitor CPU, GPU, and data-loading performance during training.
3. Identify bottlenecks responsible for pipeline slowdowns.
4. Implement an adaptive controller to modify pipeline configurations automatically.
5. Evaluate baseline and adaptive pipeline performance using measurable metrics.

## 4. System Architecture

The proposed system consists of two major workflows:

**Training workflow:**

Imagenette Dataset → DataLoader → CPU Workers → Batch Preparation → Pinned Memory → CUDA Transfer → CNN Model Training.

**Adaptive feedback workflow:**

Performance Monitoring → Bottleneck Detection → Diagnosis → Adaptive Controller → Configuration Trial → Performance Evaluation → Keep or Rollback.

The adaptive controller evaluates configuration changes and retains them only when the measured improvement satisfies the defined threshold.

## 5. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| PyTorch | Deep learning model and training |
| CUDA | GPU acceleration |
| NVIDIA GPU | Model computation |
| Imagenette | Training and validation dataset |
| Kornia | GPU-based image augmentation |
| DataLoader | Parallel data loading |
| psutil | CPU and system monitoring |
| NVIDIA monitoring tools | GPU monitoring |
| Pandas | Experimental data processing |
| Matplotlib | Performance visualization |
| Streamlit | Interactive monitoring dashboard |

## 6. Dataset

The project uses the **Imagenette dataset**, a subset of ImageNet containing 10 image classes.

Dataset configuration:

- Training images: 9,469
- Validation images: 3,925
- Image dimensions: 128 × 128
- Image format: RGB

The dataset is prepared and organized before training begins.

## 7. Working Methodology

### Step 1: Dataset Preparation

The Imagenette dataset is downloaded, extracted, and prepared for training and validation.

### Step 2: Baseline Training

The CNN model is trained using the initial pipeline configuration without adaptive changes.

Performance metrics such as throughput, data-wait time, and validation accuracy are recorded.

### Step 3: Runtime Monitoring

The monitoring module collects pipeline performance information, including:

- Data-loading wait time
- Training throughput
- CPU utilization
- GPU monitoring information

### Step 4: Bottleneck Detection

The system evaluates the rolling data-wait percentage.

A slowdown is detected when the data-wait share exceeds the configured threshold of 15% over a rolling 30-step window.

### Step 5: Adaptive Configuration

The adaptive controller attempts configuration changes such as:

- Increasing DataLoader worker count.
- Moving image augmentation from CPU to GPU.

### Step 6: Performance Evaluation

The system evaluates the new configuration against the previous performance.

A configuration change is retained when throughput improves by at least 5%.

Otherwise, the system rolls back the change.

### Step 7: Dashboard Visualization

The Streamlit dashboard presents training metrics, bottleneck information, recovery events, and experimental comparisons.

## 8. Experimental Results

The following results were obtained from the recorded baseline and adaptive training experiments.

| Metric | Baseline | Adaptive |
|---|---:|---:|
| Training steps | 1500 | 1500 |
| Validation accuracy | 70.42% | 68.84% |
| Final-step throughput | 855.7 images/s | 856.6 images/s |
| Final workers | 2 | 2 |
| Final augmentation | CPU | CPU |

**Note:** Final-step throughput is not the average throughput across the complete training run.

### Baseline Stress Experiment

| Metric | Normal | Stress |
|---|---:|---:|
| Data-wait share | 38% | 93% |
| Throughput | 858.60 images/s | 642.35 images/s |

Under stress conditions, data-wait share increased by 55 percentage points, while throughput decreased by approximately 25.2%.

### Adaptive Recovery Experiment

During adaptive training, the system detected two slowdown episodes.

**First episode:**
- The controller increased the worker count from 2 to 4.
- Throughput improvement was only 2%.
- The change was rolled back because it did not meet the 5% improvement threshold.
- GPU augmentation was also tested and rolled back after throughput decreased.

**Second episode:**
- The system detected a severe CPU-related slowdown.
- Data-wait share reached approximately 98.8%.
- Throughput dropped to 9.07 images/s.
- GPU augmentation was attempted.
- The system retained the change after throughput increased to 149.57 images/s.
- Recovery was recorded after 40 steps.

The recovered throughput was still below the healthy reference throughput. Therefore, this represents partial recovery rather than complete restoration.

## 9. Project Screenshots

The following screenshots demonstrate the actual project execution, dashboard, monitoring, and experimental results.

### 9.1 Adaptive Training Execution

Shows the adaptive training process, slowdown detection, configuration changes, and recovery decisions.

![Adaptive Training Execution](screenshots/adaptive_training_run.webp)

### 9.2 Dashboard Overview

Displays the project dashboard with important performance metrics and pipeline information.

![Dashboard Overview](screenshots/dashboard_overview.webp)

### 9.3 Recovery Timeline

Shows the sequence of bottleneck detection, configuration trials, rollback, and recovery events.

![Recovery Timeline](screenshots/recovery_timeline.webp)

### 9.4 Hardware Monitoring

Displays hardware monitoring information collected during pipeline execution.

![Hardware Monitoring](screenshots/hardware_monitoring.webp)

### 9.5 Results Comparison

Shows the performance comparison and experimental results of the pipeline.

![Results Comparison](screenshots/results_comparison.webp)

## 10. Project Structure

```text
Self-Healing-AI-Data-Pipeline/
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
├── dashboard/
│   └── app.py
│
├── benchmarks/
│   └── plot_results.py
│
├── stress/
│
├── screenshots/
│   ├── adaptive_training_run.webp
│   ├── dashboard_overview.webp
│   ├── hardware_monitoring.webp
│   ├── recovery_timeline.webp
│   ├── results_comparison.webp
│   └── README_snippet.md
│
├── results/
│   ├── baseline.csv
│   ├── baseline_summary.json
│   ├── adaptive.csv
│   ├── adaptive_summary.json
│   ├── adaptive_events.jsonl
│   └── adaptive_memory.json
│
├── prepare_data.py
├── train_baseline.py
├── train_adaptive.py
├── check_problem.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 11. Installation and Execution

### Prerequisites

- Python 3.11 recommended
- NVIDIA GPU
- Compatible NVIDIA drivers
- CUDA-enabled PyTorch installation
- Git

### Step 1: Clone the Repository

```bash
git clone https://github.com/gayathri-davara/Self-Healing-AI-Data-Pipeline.git
```

### Step 2: Open the Project Directory

```bash
cd Self-Healing-AI-Data-Pipeline
```

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 4: Activate the Environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

Install the CUDA-compatible PyTorch build appropriate for your NVIDIA driver and CUDA environment if it is not included in the requirements installation.

### Step 6: Prepare the Dataset

```bash
python prepare_data.py
```

### Step 7: Run Baseline Training

```bash
python train_baseline.py --workers 2 --name baseline
```

### Step 8: Run Adaptive Training

```bash
python train_adaptive.py --workers 2 --name adaptive
```

### Step 9: Check Pipeline Bottlenecks

```bash
python check_problem.py results/baseline.csv
```

### Step 10: Launch the Dashboard

```bash
python -m streamlit run dashboard/app.py
```

The dashboard will open in your browser.

## 12. Key Features

- Parallel data loading using PyTorch DataLoader.
- Runtime performance monitoring.
- Data-wait bottleneck detection.
- Adaptive worker configuration.
- CPU and GPU augmentation trials.
- Automatic keep-or-rollback decisions.
- Recovery event logging.
- Baseline and adaptive performance comparison.
- Interactive Streamlit dashboard.

## 13. Limitations

- The experiments were conducted using a limited number of configurations.
- Adaptive recovery was partial in the recorded stress experiment.
- Validation accuracy differed slightly between baseline and adaptive runs.
- RAM and GPU memory usage were not recorded as per-step metrics.
- GPU idle time was not directly measured. Data-wait share is used as a pipeline performance indicator and should not be interpreted as an exact GPU idle-time measurement.
- Results are based on individual experimental runs and require repeated trials for stronger statistical conclusions.

## 14. Future Enhancements

- Add direct GPU utilization and idle-time measurement.
- Monitor RAM and GPU memory usage continuously.
- Implement more advanced bottleneck prediction.
- Evaluate additional worker and batch-size configurations.
- Introduce more adaptive preprocessing strategies.
- Conduct repeated experiments for statistical reliability.
- Extend the system to larger datasets and deep learning models.

## 15. Conclusion

The Self-Healing AI Data Pipeline demonstrates an adaptive approach to identifying and responding to data-loading bottlenecks during deep learning training.

By combining runtime monitoring, bottleneck diagnosis, adaptive configuration changes, and rollback mechanisms, the system can respond to certain pipeline slowdowns without requiring manual intervention.

The experimental results demonstrate successful bottleneck detection and partial recovery under stress conditions.

The project establishes a foundation for developing more efficient, adaptive, and self-managing AI training pipelines.

## 16. References

1. PyTorch Documentation – https://pytorch.org/docs/stable/index.html
2. PyTorch Data Loading Documentation – https://pytorch.org/docs/stable/data.html
3. NVIDIA CUDA Documentation – https://docs.nvidia.com/cuda/
4. Kornia Documentation – https://kornia.readthedocs.io/
5. Streamlit Documentation – https://docs.streamlit.io/
6. Imagenette Dataset – https://github.com/fastai/imagenette

---

## Developed As Part of the PGC Course Project

**Project Title:** Self-Healing AI Data Pipeline

**Institution:** KLE Technological University

**Academic Year:** 2026–2027

**GitHub Repository:**  
https://github.com/gayathri-davara/Self-Healing-AI-Data-Pipeline
