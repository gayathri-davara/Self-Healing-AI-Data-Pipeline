# Self-healing data pipeline

Parallel AI Data Pipeline for Eliminating GPU Idle Time.

The pipeline watches how long training waits for data. When the wait is high it
identifies a likely cause, tries a fix, keeps it only if throughput improves by
at least 5%, rolls it back otherwise, and remembers what worked.

Dataset: **Imagenette** (10-class subset of ImageNet, real JPEG photos, downloaded
automatically). It is the only dataset in the project.

## Setup (Windows PowerShell)

    python -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install -r requirements.txt

For an NVIDIA GPU, install the CUDA build of PyTorch using the command from
pytorch.org. Check with:

    python -c "import torch; print(torch.cuda.is_available())"

## Run, in order (from the project folder)

    python prepare_data.py                          # 1. download and check the dataset
    python train_baseline.py --name baseline        # 2. default pipeline with CPU overload
    python check_problem.py results/baseline.csv    # 3. must say REPRODUCED
    python train_adaptive.py                        # 4. self-healing pipeline
    streamlit run dashboard/app.py                  #    live view, in a second terminal
    python benchmarks/run_all.py --tuned-workers 4  # 5. default vs hand-tuned vs adaptive
    python benchmarks/plot_results.py               # 6. chart, recovery table, accuracy

The CPU overload will make the computer sluggish while it is on.
Add `--smoke-test` to any training command to use random images and check that the
code runs. Never use smoke-test numbers as results.

## Colab

Upload `colab_run.ipynb` to Google Colab (T4 GPU) and run the cells in order.

## Limits

- Fixes available: worker count and CPU/GPU augmentation. Without a GPU, only workers.
- Causes are inferred from wait time and CPU usage only.
- CPU and GPU augmentation are similar but not pixel-identical, so compare the
  validation accuracy printed at the end of each run.
- DALI is not included in the comparison.
