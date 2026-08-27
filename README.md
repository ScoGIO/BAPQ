# BAPQ: Bandwidth-Aware Pruning and Quantization for Federated Learning

This project provides a PyTorch-based federated learning training pipeline with the following core features:

- BAPQ dynamic uplink bit-width adjustment;
- ADMM-based structured pruning;
- Fixed-bit quantization and multiple communication strategies;
- Non-IID client data partitioning;
- Communication-cost and client-bandwidth simulation.

## Project Structure

```text
.
├── README.md
├── requirements.txt
├── main/
│   ├── train.py                 # Training entry point
│   ├── train_argument.py        # Command-line arguments
│   ├── Simulator.py             # Federated training, pruning, quantization, and communication simulation
│   ├── dataset_utils.py         # Dataset configuration and downloading
│   ├── Split_Data.py            # Non-IID data partitioning
│   ├── client/                  # Client-side logic
│   ├── server/                  # Server-side and ADMM pruning logic
│   ├── model/                   # Models and quantization layers
│   ├── utils/                   # Shared utilities
│   └── scripts/
│       └── run_bapq_resnet18_cifar10_ablation.sh
└── tests/                       # Regression tests for pruning, quantization, and communication strategies
```

## Environment Setup

Use a dedicated Python virtual environment. Install mutually compatible builds of PyTorch and torchvision for your CPU or CUDA environment.

```bash
python -m venv .venv

# Linux/macOS
source .venv/bin/activate

# Windows PowerShell
# .venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt
```

## Running the Project

Run all training commands from the `main/` directory. The selected dataset is downloaded automatically on the first run.

```bash
cd main

# Default training
python -m train

# BAPQ dynamic quantization
python -m train \
  --dynamic_bitwidth true \
  --bitwidth_strategy bapq

# ADMM pruning with BAPQ
python -m train \
  --enable_admm_pruning true \
  --dynamic_bitwidth true \
  --bitwidth_strategy bapq

# Fixed 8-bit uplink quantization
python -m train \
  --dynamic_bitwidth false \
  --m_bit_up 8
```

On a Slurm-based cluster, use `main/scripts/run_bapq_resnet18_cifar10_ablation.sh` to run the BAPQ ablation experiments. 

## Common Arguments

Arguments are defined in `main/train_argument.py`:

- Dataset and model: `--dataset`, `--model`, `--data_root`
- Federated training: `--num_clients`, `--schedulingsize`, `--comm_rounds`, `--local_epoch`, `--batch_size`, `--learning_rate`, `--alpha`
- Quantization and communication: `--dynamic_bitwidth`, `--bitwidth_strategy`, `--m_bit_up`, `--m_bit_down`, `--uplink_mbps_min`, `--uplink_mbps_max`, `--bandwidth_seed`
- Pruning: `--enable_admm_pruning`, `--admm_lambda`, `--admm_rho`, `--admm_start_round`, `--cap_alpha`, `--layer_alphas`, `--layer_rhos`
- Sparsification: `--enable_topk_sparsification`, `--topk_ratio`

Supported datasets include MNIST, Fashion-MNIST, CIFAR-10, CIFAR-100, and Tiny ImageNet. For the authoritative list of available models, datasets, and communication strategies, run:

```bash
cd main
python -m train --help
```
