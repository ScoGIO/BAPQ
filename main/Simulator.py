import torch
import random
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader 
from torchvision.transforms import ToTensor
import numpy as np
import copy
import time as time_module
from model import CNN_model
from server import Server_Class
from Split_Data import Non_iid_split
from client import Client_Class
from utils import*
from utils.fedbalancer import find_peak_ddle
from fair import client_bid, estimate_quality, fair_aggregate, fallback_quality_proxy, select_winners

# --- helper: 读取模型里权重/激活的位宽 ---
from model.quantization import Conv2d_Q, Linear_Q, activation_quantize_fn

def _infer_bitwidth_from_model(model):
    """返回 (w_bit, a_bit)。
    若不同层不一致，返回集合以便你能看到具体分布。"""
    w_bits, a_bits = set(), set()
    for m in model.modules():
        if isinstance(m, (Conv2d_Q, Linear_Q)) and getattr(m, "n_bit", None) is not None:
            w_bits.add(m.n_bit)
        # activation_quantize_fn 是 nn.Module 子类，直接 isinstance 即可
        if isinstance(m, activation_quantize_fn) and getattr(m, "n_bit", None) is not None:
            a_bits.add(m.n_bit)

    def _unpack(s):
        if len(s) == 0:
            return None
        if len(s) == 1:
            return next(iter(s))
        return s  # 有多种位宽时返回集合，便于发现不一致

    return _unpack(w_bits), _unpack(a_bits)


def _select_reference_client(
    sampled_clients,
    per_client_times,
    reference_client_index,
    ddle_start_from_first_completion=False,
):
    if not sampled_clients:
        return 0
    if reference_client_index == "short":
        completion_pairs = []
        for cid in sampled_clients:
            if cid in per_client_times:
                completion_pairs.append((per_client_times[cid], cid))
        if not completion_pairs:
            return sampled_clients[0]
        completion_pairs.sort(key=lambda pair: (pair[0], pair[1]))
        return completion_pairs[0][1]
    if isinstance(reference_client_index, bool) and reference_client_index:
        completion_pairs = []
        for cid in sampled_clients:
            if cid in per_client_times:
                completion_pairs.append((per_client_times[cid], cid))
        if not completion_pairs:
            return sampled_clients[0]
        completion_pairs.sort(key=lambda pair: (pair[0], pair[1]))
        completion_times = [time for time, _ in completion_pairs]
        if ddle_start_from_first_completion:
            min_time = completion_pairs[0][0]
            epsilon = 1e-6
            completion_times = [max(time - min_time, 0.0) + epsilon for time in completion_times]
            _, _, completed_count, _ = find_peak_ddle(completion_times, t_min=epsilon)
        else:
            _, _, completed_count, _ = find_peak_ddle(completion_times)
        ref_position = max(0, min(completed_count - 1, len(completion_pairs) - 1))
        return completion_pairs[ref_position][1]
    ref_index = int(reference_client_index)
    ref_index = max(0, min(ref_index, len(sampled_clients) - 1))
    return sampled_clients[ref_index]

# ---- 量化工具 ----
def _quantize_tensor_uniform(tensor: torch.Tensor, bitwidth: int) -> torch.Tensor:
    """Return a cloned tensor quantised to the given bitwidth using uniform rounding."""
    if bitwidth is None or bitwidth >= 32:
        return tensor.detach().clone()
    if not torch.is_floating_point(tensor):
        return tensor.detach().clone()
    if bitwidth <= 1:
        return torch.sign(tensor).detach().clone()
    scale = float(2 ** (bitwidth - 1))
    quantised = torch.round(tensor * scale) / scale
    return quantised.detach().clone()


def _quantize_state_dict(state_dict, bitwidth: int):
    """Clone and quantise a state dict tensor-by-tensor."""
    return {name: _quantize_tensor_uniform(param, bitwidth) for name, param in state_dict.items()}

# ---- 传输开销估算工具 ----
def _bits_for_state_dict(sd, bitwidth=32, include_scale=False):
    """估算整模一份需要的比特数，仅统计非零权重。include_scale=True 时，每个张量额外+32bit记录scale。"""
    total = 0
    for p in sd.values():
        nnz = torch.count_nonzero(p).item()
        total += nnz * bitwidth
        if include_scale and nnz > 0:
            total += 32  # 记录一个float32 scale，简化模型
    return total

def _bits_for_delta(local_sd, global_sd, m_bit=8, include_scale=True):
    """估算 delta = local - global 上传的比特数（仅统计非零元素；m_bit 定点 + 每张量一个scale）。"""
    total = 0
    for k, w_local in local_sd.items():
        # 简化：不实际量化，只按非零元素数 * m_bit 计价；外加scale开销
        nnz = torch.count_nonzero(w_local).item()
        total += nnz * m_bit
        if include_scale and nnz > 0:
            total += 32
    return total

def _seconds_for_transmit(bits, mbps, base_rtt_ms=0.0):
    """按“bits / (mbps*1e6) + RTT”估算秒数；mbps=None/0 -> 0秒（不模拟）。"""
    if not mbps or mbps <= 0:
        return 0.0
    return bits / (mbps * 1e6) + (base_rtt_ms / 1000.0)


def _is_complement_sparsification_strategy(args) -> bool:
    strategy = str(getattr(args, "bitwidth_strategy", "")).lower().strip()
    return strategy in {"cs", "complement_sparsification", "complement-sparsification"}


def _bits_for_uploaded_difference(model_difference, bitwidth=32, include_scale=True):
    total = 0
    for diff in model_difference.values():
        nnz = torch.count_nonzero(diff).item()
        total += nnz * bitwidth
        if include_scale and nnz > 0:
            total += 32
    return total


class Simulator():
    def __init__(self, args, logger, local_tr_data_loaders, local_te_data_loaders, device):
        self.args = args
        self.logger = logger
        self.Clients_list = None
        self.Clients_list = None
        self.Server = None
        self.local_tr_data_loaders = local_tr_data_loaders
        self.local_te_data_loaders = local_te_data_loaders
        self.device = device

        # --- 新增：位宽去抖参数与冷却轮数（不依赖外部 args，保持兼容） ---
        self._levels = (2, 4, 8, 16, 32)
        self._mu = 0.2          # 安全系数：阈值 = Δt * (1 + μ)
        self._cooldown = 2      # 冷却轮数：避免频繁抖动
        self._stabilize_rounds = 10  # 全体客户端连续若干轮不变则固定
        self._last_change = {}  # 记录每个 cid 上次改变位宽的轮次
        self._stable_rounds = 0  # 连续未发生任何客户端改变的轮数
        self._quantization_frozen = False  # 是否已经停止动态量化

        # ---- AdaGQ 状态 ----
        init_levels = int(getattr(self.args, "adagq_init_levels", 0))
        if init_levels <= 0:
            # 若未显式给出，用当前上行 bit 宽近似：s = 2^b - 1
            init_bit = int(getattr(self.args, "m_bit_up", 32) or 32)
            init_levels = max(2, (2 ** init_bit) - 1)
        self.global_levels = init_levels
        self.client_levels = {}
        self.client_time_history = {}
        self.client_comm_history = {}
        self.client_bit_history = {}
        self.prev_round_loss = None
        self.prev_global_state = None
        self.prev_grad_norm = 0.0
        self.fair_quality_history = {}
        self.fair_runtime_history = {}

    def initialization(self, model):

        loss = nn.CrossEntropyLoss()

        self.Server = Server_Class.Server(self.args, model)
        w_bit, a_bit = _infer_bitwidth_from_model(self.Server.global_model)
        self.logger.info(
            "[Init] Global model quantization: weight_bit=%s activation_bit=%s",
            w_bit,
            a_bit,
        )

        self.Clients_list = [Client_Class.Client(self.args, copy.deepcopy(self.Server.global_model), loss,
                                        client_id, tr_loader, te_loader, self.device, scheduler=None)
                                        for (client_id, (tr_loader, te_loader)) in enumerate(zip(self.local_tr_data_loaders, self.local_te_data_loaders))]

        if self.Clients_list:
            w_bit_client, a_bit_client = _infer_bitwidth_from_model(self.Clients_list[0].model)
            self.logger.info(
                "[Init] Client[0] model quantization: weight_bit=%s activation_bit=%s",
                w_bit_client,
                a_bit_client,
            )

        # 初始化 AdaGQ 客户端档位记录
        for cid in range(self.args.num_clients):
            self.client_levels[cid] = self.global_levels
            self.client_time_history[cid] = []
            self.client_comm_history[cid] = []
            self.client_bit_history[cid] = []

    # ---- AdaGQ 辅助函数 ----
    def _bitwidth_from_levels(self, levels: int) -> int:
        return int(np.log2(max(int(levels), 2))) + 1

    def _loss_with_quantised_model(self, client: Client_Class.Client, bitwidth: int) -> float:
        model_copy = copy.deepcopy(self.Server.global_model)
        quant_sd = _quantize_state_dict(model_copy.state_dict(), bitwidth)
        model_copy.load_state_dict(quant_sd)
        model_copy.to(self.device)
        model_copy.eval()

        total_loss = 0.0
        total = 0

        te_loader = getattr(client, "te_loader", None)
        if te_loader is None:
            te_loader = getattr(client, "te_data_loader", None)
        if te_loader is None:
            te_loader = self.local_te_data_loaders[client.client_id]

        with torch.no_grad():
            for data, target in te_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = model_copy(data)
                loss = F.cross_entropy(output, target, reduction="sum")
                total_loss += loss.item()
                total += target.size(0)

        return float(total_loss / max(total, 1))

    def _gradient_norm(self, new_state):
        if self.prev_global_state is None:
            return 0.0
        norm_sq = 0.0
        for k, v in new_state.items():
            if k not in self.prev_global_state:
                continue
            diff = (v - self.prev_global_state[k]).float()
            norm_sq += diff.norm().item() ** 2
        return float(np.sqrt(norm_sq))

    def _estimate_tcp(self, cid: int) -> float:
        history = self.client_time_history.get(cid, [])
        if not history:
            return 0.0
        return float(np.mean(history))

    def _estimate_transmission_coeff(self, cid: int) -> float:
        comm_hist = self.client_comm_history.get(cid, [])
        bit_hist = self.client_bit_history.get(cid, [])
        if not comm_hist or not bit_hist:
            return 0.0
        return float(comm_hist[-1] / max(bit_hist[-1], 1e-9))

    def _derive_client_bits(self, reference_cid: int, ref_bits: int):
        bits = {}
        coeff_ref = self._estimate_transmission_coeff(reference_cid)
        tcp_ref = self._estimate_tcp(reference_cid)
        for cid in range(self.args.num_clients):
            coeff_j = self._estimate_transmission_coeff(cid)
            tcp_j = self._estimate_tcp(cid)
            if coeff_j <= 0 or coeff_ref <= 0:
                bits[cid] = ref_bits
                continue
            bj = (tcp_ref - tcp_j + ref_bits * coeff_ref) / coeff_j
            bits[cid] = max(1, int(round(bj)))
        return bits

    def _evaluate_client_loss(self, client: Client_Class.Client) -> float:
        model = client.model
        model.eval()
        total_loss = 0.0
        total = 0
        with torch.no_grad():
            for data, target in client.te_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = model(data)
                loss = F.cross_entropy(output, target, reduction="sum")
                total_loss += loss.item()
                total += target.size(0)
        return float(total_loss / max(total, 1))

    def _solve_cata_bitwidths(
        self,
        sampled_clients,
        train_time_map,
        client_bandwidths,
        delta_norm_sq_map,
        beta_map,
        param_count_map,
        deadline_budget=None,
    ):
        raw_bits = getattr(self.args, "cata_bits", [2, 4, 8, 16, 32])
        allowed_bits = sorted({int(b) for b in raw_bits if int(b) > 0})
        if not allowed_bits:
            allowed_bits = [2, 4, 8, 16, 32]

        if not sampled_clients:
            return {}

        p_global = float(sum(param_count_map.get(cid, 0.0) for cid in sampled_clients))
        p_global = max(p_global, 1.0)
        sqrt_pg = float(np.sqrt(p_global))

        candidate_times = set()
        for cid in sampled_clients:
            t_cp = float(train_time_map.get(cid, 0.0))
            bw_mbps = float(client_bandwidths.get(cid, 0.0) or 0.0)
            p_i = float(param_count_map.get(cid, 0.0))
            if bw_mbps <= 0 or p_i <= 0:
                continue
            rate = bw_mbps * 1e6
            for b in allowed_bits:
                candidate_times.add(t_cp + (p_i * float(b)) / max(rate, 1e-9))

        if not candidate_times:
            return {cid: max(allowed_bits) for cid in sampled_clients}

        g_full = 0.0
        for cid in sampled_clients:
            g_full += float(delta_norm_sq_map.get(cid, 0.0) * beta_map.get(cid, 0.0))
        g_full = max(g_full, 1e-12)

        def _best_feasible_bit(cid, t_budget):
            t_cp = float(train_time_map.get(cid, 0.0))
            bw_mbps = float(client_bandwidths.get(cid, 0.0) or 0.0)
            p_i = float(param_count_map.get(cid, 0.0))
            if bw_mbps <= 0 or p_i <= 0:
                return min(allowed_bits)
            rate = bw_mbps * 1e6
            feasible = [
                b for b in allowed_bits
                if t_cp + (p_i * float(b)) / max(rate, 1e-9) <= t_budget + 1e-12
            ]
            return max(feasible) if feasible else min(allowed_bits)

        best_score = -float("inf")
        best_assignment = None
        candidate_budget_list = sorted(candidate_times)
        if deadline_budget is not None:
            candidate_budget_list = [
                t_budget for t_budget in candidate_budget_list
                if t_budget <= float(deadline_budget) + 1e-12
            ]
            if not candidate_budget_list:
                candidate_budget_list = [min(candidate_times)]
        for t_budget in candidate_budget_list:
            assign = {}
            penalty = 0.0
            for cid in sampled_clients:
                b = _best_feasible_bit(cid, t_budget)
                assign[cid] = int(b)
                quant_term = min(p_global * (2.0 ** (-2.0 * b)), sqrt_pg * (2.0 ** (-1.0 * b)))
                penalty += quant_term * float(delta_norm_sq_map.get(cid, 0.0)) * float(beta_map.get(cid, 0.0))
            progress = max(g_full - penalty, 1e-12)
            score = progress / max(float(t_budget), 1e-12)
            if score > best_score:
                best_score = score
                best_assignment = assign

        return best_assignment if best_assignment is not None else {cid: min(allowed_bits) for cid in sampled_clients}

    def _apply_ddle_budget_to_cata_bits(
        self,
        sampled_clients,
        client_bits,
        train_time_map,
        test_time_map,
        param_count_map,
        client_bandwidths,
        down_secs,
    ):
        """Refine CATA bitwidths using a DDL-E selected reference completion time."""
        if not sampled_clients:
            return client_bits

        raw_bits = getattr(self.args, "cata_bits", [2, 4, 8, 16, 32])
        allowed_bits = sorted({int(b) for b in raw_bits if int(b) > 0})
        if not allowed_bits:
            allowed_bits = [2, 4, 8, 16, 32]

        base_rtt_ms = float(getattr(self.args, "base_rtt_ms", 0.0))

        def _estimate_total_time(cid, bitwidth):
            p_i = float(param_count_map.get(cid, 0.0))
            bw_mbps = float(client_bandwidths.get(cid, 0.0) or 0.0)
            rate = bw_mbps * 1e6
            if p_i <= 0 or bw_mbps <= 0:
                up_secs = 0.0
            else:
                up_secs = _seconds_for_transmit(
                    p_i * float(bitwidth),
                    bw_mbps,
                    base_rtt_ms,
                )
            return (
                float(down_secs)
                + float(test_time_map.get(cid, 0.0))
                + float(train_time_map.get(cid, 0.0))
                + float(up_secs)
            )

        est_times = {}
        for cid in sampled_clients:
            est_times[cid] = _estimate_total_time(cid, int(client_bits.get(cid, min(allowed_bits))))

        ref_cid = _select_reference_client(
            sampled_clients,
            est_times,
            getattr(self.args, "reference_client_index", 0),
            getattr(self.args, "ddle_start_from_first_completion", False),
        )
        ref_time = float(est_times.get(ref_cid, 0.0))

        ddle_bits = {}
        for cid in sampled_clients:
            feasible = [
                b for b in allowed_bits
                if _estimate_total_time(cid, int(b)) <= ref_time + 1e-12
            ]
            ddle_bits[cid] = max(feasible) if feasible else min(allowed_bits)

        self.logger.info(
            "[CATA+DDLE] ref_cid=%s, ref_time=%.3fs, bits=%s",
            ref_cid,
            ref_time,
            ", ".join(f"{cid}:{ddle_bits[cid]}" for cid in sampled_clients),
        )
        return ddle_bits

    def _run_bapq(self):
        best_acc = 0.0
        acc_history = []
        total_spent = 0.0   # 累积总耗时
        completed_rounds = 0

        # 设置随机带宽 seed
        if getattr(self.args, "random_bandwidth", False):
            random.seed(self.args.bandwidth_seed)

        downlink_mbps = getattr(self.args, "downlink_mbps", None)
        m_bit_down    = getattr(self.args, "m_bit_down", 32)
        base_rtt_ms   = getattr(self.args, "base_rtt_ms", 0.0)

        # ==== 初始化每个客户端的带宽（固定不变） ====
        client_bandwidths = {}
        for cid in range(self.args.num_clients):
            if getattr(self.args, "random_bandwidth", False):
                bw = random.uniform(self.args.uplink_mbps_min,
                                    self.args.uplink_mbps_max)
            else:
                bw = getattr(self.args, "uplink_mbps", None)
            client_bandwidths[cid] = bw

        allowed_bits = [2, 4, 8, 16, 32]
        def _snap_bapq_bitwidth(value: int) -> int:
            return min(allowed_bits, key=lambda b: abs(b - value))

        def _bapq_step(cur_bit: int, faster: bool) -> int:
            if cur_bit not in allowed_bits:
                cur_bit = _snap_bapq_bitwidth(cur_bit)
            idx = allowed_bits.index(cur_bit)
            if faster:
                idx = min(idx + 1, len(allowed_bits) - 1)
            else:
                idx = max(idx - 1, 0)
            return allowed_bits[idx]

        # ==== 初始化每个客户端的默认 bit 宽 ====
        base_bit = int(getattr(self.args, "m_bit_up", 32))
        base_bit = _snap_bapq_bitwidth(base_bit)
        client_bitwidths = {cid: base_bit for cid in range(self.args.num_clients)}

        for rounds in np.arange(self.args.comm_rounds):
            completed_rounds = int(rounds) + 1
            avg_acc, avg_loss = [], []
            self.logger.info("-"*30 + f"Epoch start {rounds}" + "-"*30)

            self.Server.start_round(int(rounds))
            self.logger.info(f"[Round {rounds}] Stage={self.Server.stage}")

            sampled_clients = self.Server.sample_clients()
            sampled_clients = sorted(sampled_clients)

            # ===== 下行耗时（download: server -> client）=====
            gsd = self.Server.global_model.state_dict()
            downlink_bitwidth = int(m_bit_down if m_bit_down is not None else getattr(self.args, "m_bit", 32))
            down_payload = _quantize_state_dict(gsd, downlink_bitwidth)
            down_bits = _bits_for_state_dict(gsd, bitwidth=m_bit_down, include_scale=False)
            # 下行耗时（download: server -> client）
            down_secs = _seconds_for_transmit(down_bits, downlink_mbps, base_rtt_ms)
            summary_prev = self.Server.get_latest_comm_summary()
            sim_down_bits_val = summary_prev.get("simulated_downlink_bits") if summary_prev else None
            if sim_down_bits_val is None:
                sim_down_bits = float(down_bits)
            else:
                sim_down_bits = float(sim_down_bits_val)
            down_mb_dense = down_bits / 1e6
            down_mb_sim = sim_down_bits / 1e6
            self.Server.broadcast(self.Clients_list, sampled_clients, payload_sd=down_payload)
            self.logger.info(
                f"[Round {rounds}] Downlink: dense={down_mb_dense:.2f} Mb, "
                f"kept={down_mb_sim:.2f} Mb, "
                f"time={down_secs:.4f}s @ {downlink_mbps or 0} Mb/s"
            )

            per_client_logs = []
            per_client_times = {}
            train_time_map = {}
            test_time_map = {}
            upload_time_map = {}
            configured_bw_map = {}
            effective_bw_map = {}
            upload_bits_map = {}

            # ===== 每客户端循环 =====
            for client_idx in sampled_clients:
                # test
                acc, loss, te_time = self.Clients_list[client_idx].local_test()
                avg_acc.append(acc); avg_loss.append(loss)

                # 设定带宽
                client_uplink_mbps = client_bandwidths[client_idx]

                # 上传 bit 宽由 BAPQ 动态决定
                cur_bit = client_bitwidths[client_idx]

                # train
                train_profile = self.Clients_list[client_idx].local_training(
                    rounds, uplink_bitwidth=cur_bit
                )
                tr_time = float(train_profile.get("train_time", 0.0))

                # 模拟上传时间（当前档）
                local_sd = self.Clients_list[client_idx].model.state_dict()
                if _is_complement_sparsification_strategy(self.args):
                    effective_up_bits = float(
                        _bits_for_uploaded_difference(
                            self.Clients_list[client_idx].model_difference,
                            bitwidth=cur_bit,
                            include_scale=True,
                        )
                    )
                else:
                    effective_up_bits = float(
                        _bits_for_delta(
                            local_sd,
                            gsd,
                            m_bit=cur_bit,
                            include_scale=True,
                        )
                    )

                up_secs = _seconds_for_transmit(effective_up_bits, client_uplink_mbps, base_rtt_ms)
                base_rtt_secs = base_rtt_ms / 1000.0
                payload_secs = max(up_secs - base_rtt_secs, 1e-9)
                effective_uplink = (
                    (effective_up_bits / 1e6) / payload_secs if client_uplink_mbps else 0.0
                )

                # 保存时间统计
                client_total_time = down_secs + te_time + tr_time + up_secs
                per_client_times[client_idx] = client_total_time
                train_time_map[client_idx] = tr_time
                test_time_map[client_idx] = te_time
                upload_time_map[client_idx] = up_secs
                configured_bw_map[client_idx] = client_uplink_mbps
                effective_bw_map[client_idx] = effective_uplink
                upload_bits_map[client_idx] = effective_up_bits

                payload_mb = effective_up_bits / 1e6
                total_time = client_total_time
                per_client_logs.append(
                    f"cid={client_idx} local_test(acc={acc:.4f}, loss={loss:.6f}) "
                    f"total={total_time:.3f}s download={down_secs:.3f}s test={te_time:.3f}s "
                    f"train={tr_time:.3f}s uplink={up_secs:.3f}s "
                    f"({payload_mb:.2f}Mb @ {client_uplink_mbps:.2f}Mb/s, bw={cur_bit})"
                )

            # 聚合前：向服务器汇报通信统计
            comm_stats = {}
            for cid in sampled_clients:
                comm_stats[cid] = {
                    "train_time": train_time_map.get(cid, 0.0),
                    "test_time": test_time_map.get(cid, 0.0),
                    "upload_time": upload_time_map.get(cid, 0.0),
                    "configured_uplink_mbps": configured_bw_map.get(cid, None),
                    "effective_uplink_mbps": effective_bw_map.get(cid, None),
                    "upload_bits": upload_bits_map.get(cid, 0.0),
                }

            self.Server.record_comm_stats(comm_stats)

            # 聚合前保存旧全局状态以估计梯度范数
            self.prev_global_state = copy.deepcopy(self.Server.global_model.state_dict())

            # 聚合
            self.Server.aggregation(self.Clients_list, sampled_clients)

            # 聚合后：更新通信权重 C_e
            self.Server.compute_comm_cost()
            comm_summary = self.Server.get_latest_comm_summary()
            if comm_summary.get("bandwidths"):
                bw_list = ", ".join(f"{bw:.2f}" for bw in comm_summary["bandwidths"])
                self.logger.info(
                    f"[Round {rounds}] Updated C_e via {comm_summary['mode']} reduction: "
                    f"factor={comm_summary['factor']:.6f}, bw=[{bw_list}]"
                )
                inv = [1.0 / max(bw, 1e-8) for bw in comm_summary["bandwidths"]]
                if comm_summary["mode"] == "weighted":
                    weights = comm_summary.get("weights", [])
                    total_w = sum(weights) if weights else 0.0
                    if total_w > 0:
                        expected_factor = sum((w / total_w) * inv_i for w, inv_i in zip(weights, inv))
                    else:
                        expected_factor = sum(inv) / len(inv)
                else:
                    expected_factor = max(inv)
                assert abs(comm_summary["factor"] - expected_factor) <= max(1e-6, 1e-3 * expected_factor + 1e-6), (
                    "Computed communication weight factor does not match expected aggregation"
                )

            # ===== 基于 BAPQ 的 bit 宽更新 =====
            if getattr(self.args, "dynamic_bitwidth", False) and per_client_times:
                ref_cid = _select_reference_client(
                    sampled_clients,
                    per_client_times,
                    getattr(self.args, "reference_client_index", 0),
                    getattr(self.args, "ddle_start_from_first_completion", False),
                )
                ref_time = per_client_times.get(ref_cid, None)
                for cid, tcost in per_client_times.items():
                    if ref_time is None:
                        continue
                    if tcost <= ref_time:
                        client_bitwidths[cid] = _bapq_step(client_bitwidths[cid], True)
                    else:
                        client_bitwidths[cid] = _bapq_step(client_bitwidths[cid], False)

                self.logger.info(
                    f"[Round {rounds}] BAPQ update: ref_cid={ref_cid}, ref_time={ref_time:.3f}s"
                )

            prev_stage = self.Server.stage
            mask_changed, _ = self.Server.admm_update()
            # 默认不计服务器时间开销
            server_compute_time = 0.0
            if mask_changed:
                self.logger.info(f"[Round {rounds}] Structured mask updated")
            if prev_stage != self.Server.stage:
                self.logger.info(f"[Round {rounds}] Stage transition → {self.Server.stage}")

            # ===== 计算浪费时间 =====
            if per_client_times:
                max_t = max(per_client_times.values())
                min_t = min(per_client_times.values())
                waste_time = max_t - min_t
            else:
                waste_time = 0.0

            # ===== 日志 =====
            for line in per_client_logs:
                self.logger.info(f"[Round {rounds}] {line}")

            if per_client_times:
                client_time_summaries = []
                for cid in sorted(per_client_times):
                    client_time_summaries.append(
                        "cid={} total={:.3f}s (test={:.3f}s, train={:.3f}s, uplink={:.3f}s)".format(
                            cid,
                            per_client_times[cid],
                            test_time_map.get(cid, 0.0),
                            train_time_map.get(cid, 0.0),
                            upload_time_map.get(cid, 0.0),
                        )
                    )

            avg_acc_round = float(np.mean(avg_acc)) if avg_acc else 0.0
            acc_history.append(avg_acc_round)

            # per_client_times 已经包含 down_secs，不能在 spent 里重复累加
            simulated_clients = max(per_client_times.values()) if per_client_times else 0.0
            spent = simulated_clients + server_compute_time
            total_spent += spent
            # 为避免误解，额外打印各阶段耗时构成
            if self.logger is not None:
                self.logger.info(
                    f"[Round {rounds}] Time breakdown -> download(included, server->client)={down_secs:.3f}s, "
                    f"client_max_total={simulated_clients:.3f}s, server={server_compute_time:.3f}s"
                )
            self.logger.info(
                f"round: {rounds}, avg_acc={avg_acc_round:.3f}, spent={spent:.2f}s， waste_time={waste_time:.2f}"
            )

            if avg_acc_round > best_acc:
                best_acc = avg_acc_round
            avg_acc_stop = float(getattr(self.args, "avg_acc_stop", 100.0))
            if avg_acc_round >= avg_acc_stop:
                self.logger.info(
                    f"[Round {rounds}] Early stop: avg_acc {avg_acc_round:.3f} "
                    f">= {avg_acc_stop:.3f}"
                )
                break

        # ==== 最终输出 ====
        self.logger.info(">>>>> Training finished")
        self.logger.info(
            f"Total wall-clock time (simulated, {completed_rounds} rounds): {total_spent:.2f}s"
        )
        self.logger.info(f"Best test accuracy {best_acc:.4f}")

    def _run_adagq(self):
        best_acc = 0.0
        acc_history = []
        total_spent = 0.0   # 累积总耗时
        completed_rounds = 0

        # 设置随机带宽 seed
        if getattr(self.args, "random_bandwidth", False):
            random.seed(self.args.bandwidth_seed)

        downlink_mbps = getattr(self.args, "downlink_mbps", None)
        m_bit_down    = getattr(self.args, "m_bit_down", 32)
        base_rtt_ms   = getattr(self.args, "base_rtt_ms", 0.0)

        # ==== 初始化每个客户端的带宽（固定不变） ====
        client_bandwidths = {}
        for cid in range(self.args.num_clients):
            if getattr(self.args, "random_bandwidth", False):
                bw = random.uniform(self.args.uplink_mbps_min,
                                    self.args.uplink_mbps_max)
            else:
                bw = getattr(self.args, "uplink_mbps", None)
            client_bandwidths[cid] = bw

        # ==== 初始化每个客户端的默认 bit 宽 ====
        client_bitwidths = {cid: self._bitwidth_from_levels(self.client_levels[cid])
                            for cid in range(self.args.num_clients)}

        for rounds in np.arange(self.args.comm_rounds):
            completed_rounds = int(rounds) + 1
            avg_acc, avg_loss = [], []
            self.logger.info("-"*30 + f"Epoch start {rounds}" + "-"*30)

            self.Server.start_round(int(rounds))
            self.logger.info(f"[Round {rounds}] Stage={self.Server.stage}")

            sampled_clients = self.Server.sample_clients()
            sampled_clients = sorted(sampled_clients)

            # ===== 下行耗时（download: server -> client）=====
            gsd = self.Server.global_model.state_dict()
            downlink_bitwidth = int(m_bit_down if m_bit_down is not None else getattr(self.args, "m_bit", 32))
            down_payload = _quantize_state_dict(gsd, downlink_bitwidth)
            down_bits = _bits_for_state_dict(gsd, bitwidth=m_bit_down, include_scale=False)
            down_secs = _seconds_for_transmit(down_bits, downlink_mbps, base_rtt_ms)
            summary_prev = self.Server.get_latest_comm_summary()
            sim_down_bits_val = summary_prev.get("simulated_downlink_bits") if summary_prev else None
            if sim_down_bits_val is None:
                sim_down_bits = float(down_bits)
            else:
                sim_down_bits = float(sim_down_bits_val)
            down_mb_dense = down_bits / 1e6
            down_mb_sim = sim_down_bits / 1e6
            self.Server.broadcast(self.Clients_list, sampled_clients, payload_sd=down_payload)
            self.logger.info(
                f"[Round {rounds}] Downlink: dense={down_mb_dense:.2f} Mb, "
                f"kept={down_mb_sim:.2f} Mb, "
                f"time={down_secs:.4f}s @ {downlink_mbps or 0} Mb/s"
            )

            per_client_logs = []
            per_client_times = {}
            train_time_map = {}
            test_time_map = {}
            upload_time_map = {}
            configured_bw_map = {}
            effective_bw_map = {}
            upload_bits_map = {}
            losses = []
            losses_prime = []
            per_client_upload = {}
            per_client_bits = {}

            # AdaGQ 辅助档位 s'
            s_prime = max(2, self.global_levels // 2)

            # ===== 每客户端循环 =====
            for client_idx in sampled_clients:
                # test
                acc, loss, te_time = self.Clients_list[client_idx].local_test()
                avg_acc.append(acc); avg_loss.append(loss)

                # AdaGQ：估计使用当前/辅助量化的损失
                cur_levels = self.client_levels.get(client_idx, self.global_levels)
                cur_bit = self._bitwidth_from_levels(cur_levels)
                aux_bit = self._bitwidth_from_levels(s_prime)
                losses.append(self._loss_with_quantised_model(self.Clients_list[client_idx], cur_bit))
                losses_prime.append(self._loss_with_quantised_model(self.Clients_list[client_idx], aux_bit))

                # train
                train_profile = self.Clients_list[client_idx].local_training(
                    rounds, uplink_bitwidth=cur_bit
                )
                tr_time = float(train_profile.get("train_time", 0.0))

                # 设定带宽
                client_uplink_mbps = client_bandwidths[client_idx]

                # 上传 bit 宽由 Server 动态决定
                client_bitwidths[client_idx] = cur_bit

                # 模拟上传时间（当前档）
                local_sd = self.Clients_list[client_idx].model.state_dict()
                if _is_complement_sparsification_strategy(self.args):
                    effective_up_bits = float(
                        _bits_for_uploaded_difference(
                            self.Clients_list[client_idx].model_difference,
                            bitwidth=cur_bit,
                            include_scale=True,
                        )
                    )
                else:
                    effective_up_bits = float(
                        _bits_for_delta(
                            local_sd,
                            gsd,
                            m_bit=cur_bit,
                            include_scale=True,
                        )
                    )

                up_secs = _seconds_for_transmit(effective_up_bits, client_uplink_mbps, base_rtt_ms)
                base_rtt_secs = base_rtt_ms / 1000.0
                payload_secs = max(up_secs - base_rtt_secs, 1e-9)
                effective_uplink = (
                    (effective_up_bits / 1e6) / payload_secs if client_uplink_mbps else 0.0
                )

                # 保存时间统计
                client_total_time = down_secs + te_time + tr_time + up_secs
                per_client_times[client_idx] = client_total_time
                train_time_map[client_idx] = tr_time
                test_time_map[client_idx] = te_time
                upload_time_map[client_idx] = up_secs
                configured_bw_map[client_idx] = client_uplink_mbps
                effective_bw_map[client_idx] = effective_uplink
                upload_bits_map[client_idx] = effective_up_bits
                per_client_upload[client_idx] = up_secs
                per_client_bits[client_idx] = cur_bit

                self.client_time_history[client_idx].append(tr_time)
                self.client_comm_history[client_idx].append(up_secs)
                self.client_bit_history[client_idx].append(cur_bit)

                payload_mb = effective_up_bits / 1e6
                total_time = client_total_time
                per_client_logs.append(
                    f"cid={client_idx} local_test(acc={acc:.4f}, loss={loss:.6f}) "
                    f"total={total_time:.3f}s download={down_secs:.3f}s test={te_time:.3f}s "
                    f"train={tr_time:.3f}s uplink={up_secs:.3f}s "
                    f"({payload_mb:.2f}Mb @ {client_uplink_mbps:.2f}Mb/s, bw={cur_bit})"
                )

            # 聚合前：向服务器汇报通信统计
            comm_stats = {}
            for cid in sampled_clients:
                comm_stats[cid] = {
                    "train_time": train_time_map.get(cid, 0.0),
                    "test_time": test_time_map.get(cid, 0.0),
                    "upload_time": upload_time_map.get(cid, 0.0),
                    "configured_uplink_mbps": configured_bw_map.get(cid, None),
                    "effective_uplink_mbps": effective_bw_map.get(cid, None),
                    "upload_bits": upload_bits_map.get(cid, 0.0),
                }

            self.Server.record_comm_stats(comm_stats)

            # 聚合前保存旧全局状态以估计梯度范数
            self.prev_global_state = copy.deepcopy(self.Server.global_model.state_dict())

            # 聚合
            self.Server.aggregation(self.Clients_list, sampled_clients)

            # 聚合后：更新通信权重 C_e
            self.Server.compute_comm_cost()
            comm_summary = self.Server.get_latest_comm_summary()
            if comm_summary.get("bandwidths"):
                bw_list = ", ".join(f"{bw:.2f}" for bw in comm_summary["bandwidths"])
                self.logger.info(
                    f"[Round {rounds}] Updated C_e via {comm_summary['mode']} reduction: "
                    f"factor={comm_summary['factor']:.6f}, bw=[{bw_list}]"
                )
                inv = [1.0 / max(bw, 1e-8) for bw in comm_summary["bandwidths"]]
                if comm_summary["mode"] == "weighted":
                    weights = comm_summary.get("weights", [])
                    total_w = sum(weights) if weights else 0.0
                    if total_w > 0:
                        expected_factor = sum((w / total_w) * inv_i for w, inv_i in zip(weights, inv))
                    else:
                        expected_factor = sum(inv) / len(inv)
                else:
                    expected_factor = max(inv)
                assert abs(comm_summary["factor"] - expected_factor) <= max(1e-6, 1e-3 * expected_factor + 1e-6), (
                    "Computed communication weight factor does not match expected aggregation"
                )

            # ===== 基于 AdaGQ 的 bit 宽更新 =====
            if getattr(self.args, "dynamic_bitwidth", False) and per_client_times:
                Lk_bar = float(np.mean(losses)) if losses else 0.0
                Lk_bar_prime = float(np.mean(losses_prime)) if losses_prime else 0.0
                Lk_minus1 = self.prev_round_loss if self.prev_round_loss is not None else Lk_bar

                Tk = max(per_client_times.values()) if per_client_times else 0.0
                scaled_times = []
                for cid in sampled_clients:
                    b_curr = per_client_bits[cid]
                    b_prime = self._bitwidth_from_levels(s_prime)
                    tcm_curr = per_client_upload[cid]
                    tcm_prime = (b_prime / max(b_curr, 1e-6)) * tcm_curr
                    scaled_times.append(per_client_times[cid] - tcm_curr + tcm_prime)
                Tk_prime = max(scaled_times) if scaled_times else Tk

                Rk = (Lk_minus1 - Lk_bar) / max(Tk, 1e-6)
                Rk_prime = (Lk_minus1 - Lk_bar_prime) / max(Tk_prime, 1e-6)
                # Eq.(9): 先根据 R_k 与 R'_k 的比较得到方向更新的 ŝ_{k+1}
                sign_grad = 1 if Rk_prime > Rk else -1
                if sign_grad == 1:
                    s_hat = max(2, int(self.global_levels / 2))
                else:
                    s_hat = min(int(self.global_levels * 2), int(getattr(self.args, "adagq_max_levels", 64)))

                # Eq.(10): 再用梯度范数变化执行校准
                g_norm = self._gradient_norm(self.Server.global_model.state_dict())
                eta = float(getattr(self.args, "adagq_eta", 0.5))
                delta_log = np.log2((g_norm + 1e-9) / (self.prev_grad_norm + 1e-9))
                sk1 = s_hat + eta * delta_log
                max_levels = int(getattr(self.args, "adagq_max_levels", 64))
                self.global_levels = int(np.clip(round(sk1), 2, max_levels))
                self.prev_grad_norm = g_norm
                self.prev_round_loss = Lk_bar

                # Eq.(12/13): 计算各客户端 bit 宽
                ref_cid = _select_reference_client(
                    sampled_clients,
                    per_client_times,
                    getattr(self.args, "reference_client_index", 0),
                    getattr(self.args, "ddle_start_from_first_completion", False),
                )
                ref_bits = self._bitwidth_from_levels(self.global_levels)
                client_bits = self._derive_client_bits(ref_cid, ref_bits)
                for cid in range(self.args.num_clients):
                    self.client_levels[cid] = max(2, (2 ** client_bits.get(cid, ref_bits)) - 1)
                    client_bitwidths[cid] = self._bitwidth_from_levels(self.client_levels[cid])

                self.logger.info(
                    f"[Round {rounds}] AdaGQ update: R={Rk:.6f}, R'={Rk_prime:.6f}, "
                    f"sign={sign_grad}, s_hat={s_hat}, eta={eta:.4f}, g_norm={g_norm:.4f}, s->{self.global_levels}"
                )

            prev_stage = self.Server.stage
            mask_changed, _ = self.Server.admm_update()
            # 默认不计服务器时间开销
            server_compute_time = 0.0
            if mask_changed:
                self.logger.info(f"[Round {rounds}] Structured mask updated")
            if prev_stage != self.Server.stage:
                self.logger.info(f"[Round {rounds}] Stage transition → {self.Server.stage}")

            # ===== 计算浪费时间 =====
            if per_client_times:
                max_t = max(per_client_times.values())
                min_t = min(per_client_times.values())
                waste_time = max_t - min_t
            else:
                waste_time = 0.0

            # ===== 日志 =====
            for line in per_client_logs:
                self.logger.info(f"[Round {rounds}] {line}")

            if per_client_times:
                client_time_summaries = []
                for cid in sorted(per_client_times):
                    client_time_summaries.append(
                        "cid={} total={:.3f}s (test={:.3f}s, train={:.3f}s, uplink={:.3f}s)".format(
                            cid,
                            per_client_times[cid],
                            test_time_map.get(cid, 0.0),
                            train_time_map.get(cid, 0.0),
                            upload_time_map.get(cid, 0.0),
                        )
                    )

            avg_acc_round = float(np.mean(avg_acc)) if avg_acc else 0.0
            acc_history.append(avg_acc_round)

            # per_client_times 已经包含 down_secs，不能在 spent 里重复累加
            simulated_clients = max(per_client_times.values()) if per_client_times else 0.0
            spent = simulated_clients + server_compute_time
            total_spent += spent
            # 为避免误解，额外打印各阶段耗时构成
            if self.logger is not None:
                self.logger.info(
                    f"[Round {rounds}] Time breakdown -> download(included, server->client)={down_secs:.3f}s, "
                    f"client_max_total={simulated_clients:.3f}s, server={server_compute_time:.3f}s"
                )
            self.logger.info(
                f"round: {rounds}, avg_acc={avg_acc_round:.3f}, spent={spent:.2f}s， waste_time={waste_time:.2f}"
            )

            if avg_acc_round > best_acc:
                best_acc = avg_acc_round
            avg_acc_stop = float(getattr(self.args, "avg_acc_stop", 100.0))
            if avg_acc_round >= avg_acc_stop:
                self.logger.info(
                    f"[Round {rounds}] Early stop: avg_acc {avg_acc_round:.3f} "
                    f">= {avg_acc_stop:.3f}"
                )
                break

        # ==== 最终输出 ====
        self.logger.info(">>>>> Training finished")
        self.logger.info(
            f"Total wall-clock time (simulated, {completed_rounds} rounds): {total_spent:.2f}s"
        )
        self.logger.info(f"Best test accuracy {best_acc:.4f}")

    def _run_cata(self):
        best_acc = 0.0
        total_spent = 0.0
        completed_rounds = 0

        if getattr(self.args, "random_bandwidth", False):
            random.seed(self.args.bandwidth_seed)

        downlink_mbps = getattr(self.args, "downlink_mbps", None)
        m_bit_down = getattr(self.args, "m_bit_down", 32)
        base_rtt_ms = getattr(self.args, "base_rtt_ms", 0.0)
        client_bandwidths = {}
        for cid in range(self.args.num_clients):
            if getattr(self.args, "random_bandwidth", False):
                bw = random.uniform(self.args.uplink_mbps_min, self.args.uplink_mbps_max)
            else:
                bw = getattr(self.args, "uplink_mbps", None)
            client_bandwidths[cid] = bw

        prev_global_direction = None
        eps = 1e-12

        for rounds in np.arange(self.args.comm_rounds):
            completed_rounds = int(rounds) + 1
            avg_acc, avg_loss = [], []
            self.logger.info("-"*30 + f"Epoch start {rounds}" + "-"*30)

            self.Server.start_round(int(rounds))
            sampled_clients = sorted(self.Server.sample_clients())
            gsd = self.Server.global_model.state_dict()

            downlink_bitwidth = int(m_bit_down if m_bit_down is not None else getattr(self.args, "m_bit", 32))
            down_payload = _quantize_state_dict(gsd, downlink_bitwidth)
            down_bits = _bits_for_state_dict(gsd, bitwidth=m_bit_down, include_scale=False)
            down_secs = _seconds_for_transmit(down_bits, downlink_mbps, base_rtt_ms)
            self.Server.broadcast(self.Clients_list, sampled_clients, payload_sd=down_payload)

            pre_loss_map = {}
            post_loss_map = {}
            train_time_map = {}
            test_time_map = {}
            local_state_map = {}
            delta_norm_sq_map = {}
            delta_vec_map = {}
            param_count_map = {}
            per_client_acc = {}

            for client_idx in sampled_clients:
                acc, loss, te_time = self.Clients_list[client_idx].local_test()
                avg_acc.append(acc)
                avg_loss.append(loss)
                per_client_acc[client_idx] = float(acc)
                pre_loss_map[client_idx] = float(loss)
                test_time_map[client_idx] = float(te_time)

                train_profile = self.Clients_list[client_idx].local_training(rounds)
                train_time_map[client_idx] = float(train_profile.get("train_time", 0.0))

                post_loss_map[client_idx] = self._evaluate_client_loss(self.Clients_list[client_idx])
                local_sd = self.Clients_list[client_idx].model.state_dict()
                local_state_map[client_idx] = local_sd
                vecs = []
                norm_sq = 0.0
                p_cnt = 0
                for name, w_local in local_sd.items():
                    delta = (w_local - gsd[name]).float()
                    vecs.append(delta.reshape(-1))
                    norm_sq += float(torch.sum(delta * delta).item())
                    p_cnt += int(delta.numel())
                delta_norm_sq_map[client_idx] = norm_sq
                delta_vec_map[client_idx] = torch.cat(vecs) if vecs else torch.zeros(1, device=self.device)
                param_count_map[client_idx] = float(p_cnt)

            beta_map = {}
            direction_cos_map = {}
            direction_score_map = {}
            for cid in sampled_clients:
                u_val = max(0.001, float(pre_loss_map.get(cid, 0.0) - post_loss_map.get(cid, 0.0)))
                if prev_global_direction is None:
                    cos_val = float("nan")
                    d_val = 1.0
                else:
                    cur_vec = delta_vec_map[cid]
                    denom = float(cur_vec.norm().item() * prev_global_direction.norm().item())
                    if denom <= eps:
                        cos_val = 0.0
                        d_val = 0.0
                    else:
                        cos_val = float(torch.dot(cur_vec, prev_global_direction).item() / denom)
                        d_val = max(0.01, (cos_val + 1)/2)
                direction_cos_map[cid] = cos_val
                direction_score_map[cid] = d_val
                beta_map[cid] = float(param_count_map.get(cid, 0.0) * u_val * d_val)

            client_bits = self._solve_cata_bitwidths(
                sampled_clients=sampled_clients,
                train_time_map=train_time_map,
                client_bandwidths=client_bandwidths,
                delta_norm_sq_map=delta_norm_sq_map,
                beta_map=beta_map,
                param_count_map=param_count_map,
            )
            if getattr(self.args, "dynamic_bitwidth", False):
                client_bits = self._apply_ddle_budget_to_cata_bits(
                    sampled_clients=sampled_clients,
                    client_bits=client_bits,
                    train_time_map=train_time_map,
                    test_time_map=test_time_map,
                    param_count_map=param_count_map,
                    client_bandwidths=client_bandwidths,
                    down_secs=down_secs,
                )

            per_client_times = {}
            upload_time_map = {}
            configured_bw_map = {}
            effective_bw_map = {}
            upload_bits_map = {}
            for cid in sampled_clients:
                cur_bit = int(client_bits.get(cid, int(getattr(self.args, "m_bit_up", 32))))
                self.Clients_list[cid].requantize_model_difference(cur_bit)
                local_sd = local_state_map[cid]
                up_bits = float(_bits_for_delta(local_sd, gsd, m_bit=cur_bit, include_scale=True))
                up_secs = _seconds_for_transmit(up_bits, client_bandwidths[cid], base_rtt_ms)
                payload_secs = max(up_secs - (base_rtt_ms / 1000.0), 1e-9)
                eff_uplink = (up_bits / 1e6) / payload_secs if client_bandwidths[cid] else 0.0

                client_total_time = down_secs + test_time_map[cid] + train_time_map[cid] + up_secs
                per_client_times[cid] = client_total_time
                upload_time_map[cid] = up_secs
                configured_bw_map[cid] = client_bandwidths[cid]
                effective_bw_map[cid] = eff_uplink
                upload_bits_map[cid] = up_bits

                self.logger.info(
                    f"[Round {rounds}] cid={cid} local_test(acc={per_client_acc[cid]:.4f}, "
                    f"loss={pre_loss_map[cid]:.6f}) total={client_total_time:.3f}s "
                    f"download={down_secs:.3f}s test={test_time_map[cid]:.3f}s train={train_time_map[cid]:.3f}s "
                    f"uplink={up_secs:.3f}s ({up_bits/1e6:.2f}Mb @ {client_bandwidths[cid]:.2f}Mb/s, "
                    f"bw={cur_bit}, beta={beta_map[cid]:.4e})"
                )
                self.logger.info(
                    f"[Round {rounds}] cid={cid} loss(prev->cur)="
                    f"{pre_loss_map[cid]:.6f}->{post_loss_map[cid]:.6f} "
                    f"(delta={pre_loss_map[cid] - post_loss_map[cid]:.6f}), "
                    f"direction(cos,score)={direction_cos_map[cid]:.6f},{direction_score_map[cid]:.6f}"
                )

            comm_stats = {}
            for cid in sampled_clients:
                comm_stats[cid] = {
                    "train_time": train_time_map.get(cid, 0.0),
                    "test_time": test_time_map.get(cid, 0.0),
                    "upload_time": upload_time_map.get(cid, 0.0),
                    "configured_uplink_mbps": configured_bw_map.get(cid, None),
                    "effective_uplink_mbps": effective_bw_map.get(cid, None),
                    "upload_bits": upload_bits_map.get(cid, 0.0),
                }
            self.Server.record_comm_stats(comm_stats)

            self.prev_global_state = copy.deepcopy(self.Server.global_model.state_dict())
            self.Server.aggregation(self.Clients_list, sampled_clients)
            self.Server.compute_comm_cost()

            merged = None
            for cid in sampled_clients:
                if merged is None:
                    merged = delta_vec_map[cid].detach().clone()
                else:
                    merged = merged + delta_vec_map[cid]
            prev_global_direction = merged if merged is not None else prev_global_direction

            prev_stage = self.Server.stage
            mask_changed, _ = self.Server.admm_update()
            server_compute_time = 0.0
            if mask_changed:
                self.logger.info(f"[Round {rounds}] Structured mask updated")
            if prev_stage != self.Server.stage:
                self.logger.info(f"[Round {rounds}] Stage transition → {self.Server.stage}")

            avg_acc_round = float(np.mean(avg_acc)) if avg_acc else 0.0
            simulated_clients = max(per_client_times.values()) if per_client_times else 0.0
            # per_client_times 已经包含 down_secs，不能在 spent 里重复累加
            spent = simulated_clients + server_compute_time
            total_spent += spent
            self.logger.info(
                f"round: {rounds}, avg_acc={avg_acc_round:.3f}, spent={spent:.2f}s"
            )

            if avg_acc_round > best_acc:
                best_acc = avg_acc_round
            avg_acc_stop = float(getattr(self.args, "avg_acc_stop", 100.0))
            if avg_acc_round >= avg_acc_stop:
                self.logger.info(
                    f"[Round {rounds}] Early stop: avg_acc {avg_acc_round:.3f} >= {avg_acc_stop:.3f}"
                )
                break

        self.logger.info(">>>>> Training finished")
        self.logger.info(
            f"Total wall-clock time (simulated, {completed_rounds} rounds): {total_spent:.2f}s"
        )
        self.logger.info(f"Best test accuracy {best_acc:.4f}")

    def _run_cs(self):
        original_dynamic = getattr(self.args, "dynamic_bitwidth", False)
        self.args.dynamic_bitwidth = False
        self.logger.info(
            "[CS] Running Complement Sparsification with sparsity=%s and fixed uplink bitwidth=%s",
            getattr(self.args, "cs_sparsity", None) if getattr(self.args, "cs_sparsity", None) is not None else getattr(self.args, "cap_alpha", 0.0),
            getattr(self.args, "m_bit_up", getattr(self.args, "m_bit", 32)),
        )
        try:
            return self._run_bapq()
        finally:
            self.args.dynamic_bitwidth = original_dynamic

    def _run_efsgd(self):
        original_dynamic = getattr(self.args, "dynamic_bitwidth", False)
        self.args.dynamic_bitwidth = False
        self.logger.info(
            "[EFSGD] Running error-feedback SGD with fixed uplink bitwidth=%s",
            getattr(self.args, "m_bit_up", getattr(self.args, "m_bit", 32)),
        )
        try:
            return self._run_bapq()
        finally:
            self.args.dynamic_bitwidth = original_dynamic

    def FedAvg(self):
        strategy = str(getattr(self.args, "bitwidth_strategy", "adagq")).lower().strip()
        if strategy == "bapq":
            return self._run_bapq()
        if strategy == "adagq":
            return self._run_adagq()
        if strategy == "cata":
            return self._run_cata()
        if strategy in {"efsgd", "error_feedback_sgd", "error-feedback-sgd"}:
            return self._run_efsgd()
        if strategy in {"cs", "complement_sparsification", "complement-sparsification"}:
            return self._run_cs()
        if strategy == "fair":
            return self._run_fair()
        raise ValueError(f"Unsupported bitwidth strategy: {strategy}")


    def _run_fair(self):
        total_spent = 0.0
        best_acc = 0.0
        rho = float(getattr(self.args, "fair_rho", 0.9))
        eta = float(getattr(self.args, "fair_eta", 1.0))
        min_quality = float(getattr(self.args, "fair_min_quality", 0.0))
        budget = getattr(self.args, "fair_budget", None)
        bid_mode = getattr(self.args, "fair_bid_mode", "constant")
        downlink_mbps = getattr(self.args, "downlink_mbps", None)
        m_bit_down = getattr(self.args, "m_bit_down", 32)
        base_rtt_ms = getattr(self.args, "base_rtt_ms", 0.0)
        uplink_bitwidth = int(getattr(self.args, "m_bit_up", getattr(self.args, "m_bit", 32)) or 32)

        if getattr(self.args, "random_bandwidth", False):
            random.seed(self.args.bandwidth_seed)
        client_bandwidths = {}
        for cid in range(self.args.num_clients):
            if getattr(self.args, "random_bandwidth", False):
                client_bandwidths[cid] = random.uniform(self.args.uplink_mbps_min, self.args.uplink_mbps_max)
            else:
                client_bandwidths[cid] = getattr(self.args, "uplink_mbps", None)

        for rounds in np.arange(self.args.comm_rounds):
            avg_acc, avg_loss = [], []
            self.logger.info("-"*30 + f"FAIR epoch start {rounds}" + "-"*30)
            self.Server.start_round(int(rounds))
            candidates = sorted(self.Server.sample_clients())
            q_hat = {
                cid: estimate_quality(
                    self.fair_quality_history.get(cid, []),
                    int(rounds),
                    fallback_quality_proxy(self.Clients_list[cid], min_quality),
                    rho,
                )
                for cid in candidates
            }
            bids = {
                cid: client_bid(
                    self.Clients_list[cid],
                    bid_mode,
                    runtime=self.fair_runtime_history.get(cid),
                )
                for cid in candidates
            }
            selected, payments = select_winners(q_hat, bids, budget)
            if not selected and candidates:
                selected = [candidates[0]]
                payments = {selected[0]: bids[selected[0]]}
            self.logger.info(f"[FAIR][Round {rounds}] candidates={candidates} selected={selected} q_hat={q_hat} bids={bids} payments={payments}")

            gsd = self.Server.global_model.state_dict()
            down_payload = _quantize_state_dict(gsd, int(m_bit_down if m_bit_down is not None else getattr(self.args, "m_bit", 32)))
            down_bits = _bits_for_state_dict(gsd, bitwidth=m_bit_down, include_scale=False)
            down_secs = _seconds_for_transmit(down_bits, downlink_mbps, base_rtt_ms)
            self.Server.broadcast(self.Clients_list, selected, payload_sd=down_payload)
            self.logger.info(
                f"[FAIR][Round {rounds}] Downlink: {down_bits/1e6:.2f} Mb, "
                f"time={down_secs:.4f}s @ {downlink_mbps or 0} Mb/s"
            )

            quality_weights = {}
            comm_stats = {}
            per_client_times = {}
            for cid in selected:
                acc, initial_loss, te_time = self.Clients_list[cid].local_test()
                avg_acc.append(acc); avg_loss.append(initial_loss)
                profile = self.Clients_list[cid].local_training(rounds, uplink_bitwidth=uplink_bitwidth)
                train_time = float(profile.get("train_time", 0.0))
                final_loss = self._evaluate_client_loss(self.Clients_list[cid])
                data_size = len(self.Clients_list[cid].tr_loader.dataset)
                # FAIR uses the round-start loss; this repository records it via local_test before training.
                improvement = max(float(initial_loss) - float(final_loss), 0.0)
                quality = max(improvement * float(data_size), min_quality)
                self.fair_quality_history.setdefault(cid, []).append((int(rounds), quality))
                quality_weights[cid] = quality

                local_sd = self.Clients_list[cid].model.state_dict()
                if _is_complement_sparsification_strategy(self.args):
                    upload_bits = float(
                        _bits_for_uploaded_difference(
                            self.Clients_list[cid].model_difference,
                            bitwidth=uplink_bitwidth,
                            include_scale=True,
                        )
                    )
                else:
                    upload_bits = float(
                        _bits_for_delta(
                            local_sd,
                            gsd,
                            m_bit=uplink_bitwidth,
                            include_scale=True,
                        )
                    )
                uplink_mbps = client_bandwidths.get(cid, getattr(self.args, "uplink_mbps", None))
                upload_secs = _seconds_for_transmit(upload_bits, uplink_mbps, base_rtt_ms)
                base_rtt_secs = float(base_rtt_ms) / 1000.0
                payload_secs = max(upload_secs - base_rtt_secs, 1e-9)
                effective_uplink = (upload_bits / 1e6) / payload_secs if uplink_mbps else 0.0
                total_time = down_secs + float(te_time) + train_time + upload_secs
                per_client_times[cid] = total_time
                self.fair_runtime_history[cid] = total_time
                comm_stats[cid] = {
                    "train_time": train_time,
                    "test_time": float(te_time),
                    "upload_time": upload_secs,
                    "configured_uplink_mbps": uplink_mbps,
                    "effective_uplink_mbps": effective_uplink,
                    "upload_bits": upload_bits,
                }
                self.logger.info(
                    f"[FAIR][Round {rounds}] cid={cid} loss={float(initial_loss):.6f}->{final_loss:.6f} "
                    f"q={quality:.6f} total={total_time:.3f}s download={down_secs:.3f}s "
                    f"test={float(te_time):.3f}s train={train_time:.3f}s uplink={upload_secs:.3f}s "
                    f"({upload_bits/1e6:.2f}Mb @ {uplink_mbps or 0:.2f}Mb/s, bw={uplink_bitwidth})"
                )

            self.Server.record_comm_stats(comm_stats)
            aggregation_start = time_module.perf_counter()
            result = fair_aggregate(
                self.Server,
                self.Clients_list,
                selected,
                quality_weights,
                eta=eta,
                enable_filter=bool(getattr(self.args, "fair_enable_filter", True)),
            )
            aggregation_time = time_module.perf_counter() - aggregation_start
            self.Server.compute_comm_cost()
            self.logger.info(
                f"[FAIR][Round {rounds}] filtered={result['filtered']} kept={result['kept']} "
                f"quality_weights={quality_weights} effective_aggregation_weights={result.get('effective_weights', {})}"
            )

            avg_acc_round = float(np.mean(avg_acc)) if avg_acc else 0.0
            simulated_clients = max(per_client_times.values()) if per_client_times else 0.0
            spent = simulated_clients + aggregation_time
            total_spent += spent
            best_acc = max(best_acc, avg_acc_round)
            self.logger.info(
                f"round: {rounds}, avg_acc={avg_acc_round:.3f}, spent={spent:.2f}s "
                f"(clients={simulated_clients:.2f}s, aggregation={aggregation_time:.3f}s)"
            )
            if avg_acc_round >= float(getattr(self.args, "avg_acc_stop", 100.0)):
                break
        self.logger.info(f"FAIR finished: best_acc={best_acc:.3f}, total_spent={total_spent:.2f}s")

    def _log_clients_bitwidth(self, round_idx, client_indices):
        rows = []
        for cid in client_indices:
            w_bit, a_bit = _infer_bitwidth_from_model(self.Clients_list[cid].model)
            rows.append(f"{cid}: w{w_bit}/a{a_bit}")
        msg = f"[Round {round_idx}] Bitwidth per client -> " + " | ".join(rows)
        # 你有 logger 就用 logger，否则用 print
        if hasattr(self, "logger") and self.logger is not None:
            self.logger.info(msg)
        else:
            print(msg)
