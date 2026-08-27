# BAPQ：面向联邦学习的带宽感知剪枝与量化

本项目是一个基于 PyTorch 的联邦学习训练实现，核心功能包括：

- BAPQ 动态上行位宽调整；
- ADMM 结构化剪枝；
- 固定位宽量化及多种通信策略；
- 非独立同分布（non-IID）客户端数据划分；
- 通信开销与客户端带宽模拟。

这是从原始压缩包整理出的精简版本。仓库不再携带 CIFAR-10 数据、历史实验输出、Slurm 日志、图表、二次归档、未被训练入口引用的外部 CaP 代码，以及旧模拟器副本。训练时，`torchvision` 会把所需数据集下载到 `--data_root` 指定的位置。

## 目录结构

```text
.
├── README.md
├── requirements.txt
├── main/
│   ├── train.py                 # 训练入口
│   ├── train_argument.py        # 命令行参数
│   ├── Simulator.py             # 联邦训练、剪枝、量化与通信模拟
│   ├── dataset_utils.py         # 数据集配置和下载
│   ├── Split_Data.py            # non-IID 数据划分
│   ├── client/                  # 客户端逻辑
│   ├── server/                  # 服务端与 ADMM 剪枝逻辑
│   ├── model/                   # 模型和量化层
│   ├── utils/                   # 公共工具
│   └── scripts/
│       └── run_bapq_resnet18_cifar10_ablation.sh
└── tests/                       # 剪枝、量化和通信策略回归测试
```

## 环境准备

建议使用独立的 Python 虚拟环境，并根据本机 CPU/CUDA 环境安装相互匹配的 PyTorch 与 torchvision：

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell
# .venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt
```

## 运行

所有训练命令都从 `main/` 目录执行。首次运行会自动下载数据集。

```bash
cd main

# 默认训练
python -m train

# BAPQ 动态量化
python -m train \
  --dynamic_bitwidth true \
  --bitwidth_strategy bapq

# ADMM 剪枝 + BAPQ
python -m train \
  --enable_admm_pruning true \
  --dynamic_bitwidth true \
  --bitwidth_strategy bapq

# 固定 8-bit 上行量化
python -m train \
  --dynamic_bitwidth false \
  --m_bit_up 8
```

集群环境可使用 `main/scripts/run_bapq_resnet18_cifar10_ablation.sh` 运行 BAPQ 消融实验。脚本已使用相对路径，不再依赖原作者机器上的绝对目录。

## 常用参数

参数定义集中在 `main/train_argument.py`：

- 数据与模型：`--dataset`、`--model`、`--data_root`
- 联邦训练：`--num_clients`、`--schedulingsize`、`--comm_rounds`、`--local_epoch`、`--batch_size`、`--learning_rate`、`--alpha`
- 量化与通信：`--dynamic_bitwidth`、`--bitwidth_strategy`、`--m_bit_up`、`--m_bit_down`、`--uplink_mbps_min`、`--uplink_mbps_max`、`--bandwidth_seed`
- 剪枝：`--enable_admm_pruning`、`--admm_lambda`、`--admm_rho`、`--admm_start_round`、`--cap_alpha`、`--layer_alphas`、`--layer_rhos`
- 稀疏化：`--enable_topk_sparsification`、`--topk_ratio`

支持的数据集包括 MNIST、Fashion-MNIST、CIFAR-10、CIFAR-100 和 Tiny ImageNet；支持的模型和通信策略以 `python -m train --help` 的输出为准。

## 测试

在项目根目录执行：

```bash
python -m pytest -q
```

完整训练需要下载数据并安装 PyTorch；仅做代码语法检查可执行：

```bash
python -m compileall -q main tests
```
