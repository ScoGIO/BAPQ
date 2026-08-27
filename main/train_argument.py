import argparse
import json


def _parse_layer_mapping(text, *, lower=None, upper=None, value_name="value"):
    """Parse a mapping from layer names to floating-point values."""
    if text is None:
        return {}

    if isinstance(text, dict):
        mapping = text
    else:
        payload = text.strip()
        if not payload:
            return {}
        if payload.startswith("{"):
            try:
                mapping = json.loads(payload)
            except json.JSONDecodeError as exc:
                raise argparse.ArgumentTypeError(
                    f"Invalid JSON for layer {value_name}s: {exc}"
                )
        else:
            mapping = {}
            for segment in payload.split(','):
                segment = segment.strip()
                if not segment:
                    continue
                if ':' not in segment:
                    raise argparse.ArgumentTypeError(
                        "Layer values must be provided as 'layer:float' pairs or JSON object"
                    )
                name, value = segment.split(':', 1)
                mapping[name.strip()] = value.strip()

    result = {}
    for name, value in mapping.items():
        try:
            parsed = float(value)
        except (TypeError, ValueError) as exc:
            raise argparse.ArgumentTypeError(
                f"Invalid {value_name} for layer '{name}': {exc}"
            )
        if lower is not None and parsed < lower:
            raise argparse.ArgumentTypeError(
                f"Layer '{name}' {value_name} must be >= {lower}, got {parsed}"
            )
        if upper is not None and parsed > upper:
            raise argparse.ArgumentTypeError(
                f"Layer '{name}' {value_name} must be <= {upper}, got {parsed}"
            )
        result[str(name)] = parsed

    return result


def _parse_layer_alphas(text):
    return _parse_layer_mapping(text, lower=0.0, upper=1.0, value_name="alpha")


def _parse_layer_rhos(text):
    return _parse_layer_mapping(text, lower=0.0, value_name="rho")

def _str2bool(value):
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y"}:
        return True
    if text in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")

def _parse_reference_client_index(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() == "short":
        return "short"
    try:
        return int(value)
    except (TypeError, ValueError):
        return _str2bool(value)


def parser():
   #This creates the parser
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=["Base_CNN", "resnet18", "resnet18_q", "vgg16", "mobilenetv2"], default="resnet18", #This adds an argument to the parser
        help='Which model to use') #These arguments can be access with args.name, where args = parser.parse_args()
    parser.add_argument(
        '--dataset',
        choices=['mnist', 'fashion-mnist', 'cifar10', 'cifar100', 'tinyimagenet', 'tinyimagenet200'],
        default='cifar10'
    )
    parser.add_argument('--data_root', default='data', 
        help='the directory to save the dataset')
    parser.add_argument('--log_root', default='log', 
        help='the directory to save the logs or other imformations (e.g. images)')
    parser.add_argument('--model_root', default='checkpoint', help='the directory to save the models')
    parser.add_argument('--load_checkpoint', default='./model/default/model.pth')
    parser.add_argument('--affix', default='natural_train', help='the affix for the save folder')
    

    ## Training realted 
    parser.add_argument('--num_clients', '-N', type=int, default=10, help='number of clients')
    parser.add_argument('--n_bit', type = int, default = 32, help = 'quantization level for local training')
    parser.add_argument('--m_bit', type = int, default = 32, help = 'quantization level for transmission')
    parser.add_argument('--schedulingsize', type=int, default = 10, help = 'how many clients will be sampled')
    parser.add_argument('--batch_size', '-b', type=int, default=32, help='batch size')
    parser.add_argument('--comm_rounds', '-m_e', type=int, default=100, 
        help='the maximum communication rounds')
    parser.add_argument('--learning_rate', '-lr', type=float, default=0.01, help='learning rate')
    parser.add_argument('--lr_decay', type=float, default=0.998,
        help='multiplicative decay factor applied to the learning rate after each local epoch')
    parser.add_argument('--momentum', type=float, default=0.9, help="SGD momentum(defalt: 0.9)")
    parser.add_argument('--gpu', '-g', default='0', help='which gpu to use')
    parser.add_argument('--seed', default=1, help='The random seed')
    parser.add_argument('--alpha', type=float, default=10.0, help="Dirichelet concentration parameter")
    parser.add_argument('--weight_decay', type=float, default=0., help="SGD weight decay(defalt: 0.)")
    parser.add_argument('--local_epoch', type=int, default = 1, help = "number of local iterations (default = 5)")
    parser.add_argument('--admm_lambda', type=float, default=1e-4, help='L1 regularizer weight for ADMM stage')
    parser.add_argument('--admm_rho', type=float, default=1e-2, help='Quadratic penalty weight for ADMM stage')
    parser.add_argument('--admm_start_round', type=int, default=0,
        help='Begin executing ADMM updates from this round (0 starts immediately)')
    parser.add_argument('--cap_alpha', type=float, default=0.2,
        help='Maximum structured sparsity (α) allowed per layer (0 ≤ α ≤ 1)')
    parser.add_argument(
        '--layer_alphas',
        type=_parse_layer_alphas,
        default=None,
        help=(
            ''''Per-layer sparsity budget (α) override. Accepts JSON (e.g. '
            "'{\"layer\": 0.5}'") or a comma-separated list of "
            'layer:ratio' entries.'"'''
        ),
    )
    parser.add_argument(
        '--layer_rhos',
        type=_parse_layer_rhos,
        default=None,
        help=(
            "Per-layer ADMM quadratic penalty overrides. Accepts JSON (e.g. '"
            "'{\"layer\": 0.01}'') or a comma-separated list of 'layer:value' entries."
        ),
    )
    parser.add_argument('--mask_stable_rounds', type=int, default=3,
        help='Rounds of unchanged mask before freezing structure')
    parser.add_argument(
        '--enable_admm_pruning',
        type=_str2bool,
        nargs='?',
        const=True,
        default=False,
        help='Enable ADMM-based structured pruning (set to false to disable)',
    )
    parser.add_argument(
        '--avg_acc_stop',
        type=float,
        default=100.0,
        help='Stop training early once average accuracy reaches this value',
    )

    ### Network transfer simulation
    parser.add_argument("--random_bandwidth", action="store_true", default=True, 
                    help="whether to assign random uplink bandwidth per client")
    parser.add_argument("--uplink_mbps_min", type=float, default=1.0,
                    help="min uplink bandwidth if random_bandwidth enabled")
    parser.add_argument("--uplink_mbps_max", type=float, default=10.0,
                    help="max uplink bandwidth if random_bandwidth enabled")
    parser.add_argument("--bandwidth_seed", type=int, default=99,
                    help="random seed for bandwidth assignment")
    parser.add_argument("--dynamic_bitwidth", type=_str2bool, nargs='?', const=True, default=True,
                    help="enable dynamic adjustment of uplink bitwidth per client")
    parser.add_argument(
        "--bitwidth_strategy",
        choices=["adagq", "bapq", "cata", "efsgd", "cs", "complement_sparsification", "complement-sparsification", "fair"],
        default="adagq",
        help="communication strategy: adagq, bapq, cata, efsgd (error-feedback SGD), cs (Complement Sparsification), or fair",
    )

    # FAIR quality-aware selection and aggregation
    parser.add_argument('--fair_rho', type=float, default=0.9,
        help='FAIR exponential forgetting factor for quality estimation')
    parser.add_argument('--fair_eta', type=float, default=1.0,
        help='FAIR similarity-filter standard-deviation multiplier')
    parser.add_argument('--fair_budget', type=float, default=None,
        help='FAIR round budget. Defaults to no restriction so existing workflows remain unchanged.')
    parser.add_argument('--fair_bid_mode', choices=['constant', 'data_size', 'runtime'], default='constant',
        help='FAIR synthetic bid source when no explicit client bids exist')
    parser.add_argument('--fair_min_quality', type=float, default=0.0,
        help='Minimum FAIR quality used for numerical stability')
    parser.add_argument('--fair_enable_filter', type=_str2bool, nargs='?', const=True, default=True,
        help='Enable FAIR aggregation similarity filtering')

    parser.add_argument(
        "--cata_bits",
        type=int,
        nargs="+",
        default=[2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32],
        help="candidate uplink bitwidth set for CATA scheduling",
    )
    parser.add_argument("--m_bit_up", type=int, default=32,
                    help="default uplink bitwidth when dynamic_bitwidth is disabled")
    parser.add_argument('--downlink_mbps', type=int, default=50)
    parser.add_argument('--uplink_mbps', type=int, default=10)
    parser.add_argument('--m_bit_down', type=int, default=32)
    parser.add_argument('--base_rtt_ms', type=float, default=0)
    parser.add_argument('--comm_cost_reduction', choices=['max', 'weighted'], default='max',
        help='Rule for aggregating per-client bandwidth into communication weight (max or weighted)')

    parser.add_argument(
        '--cs_sparsity',
        type=float,
        default=None,
        help='Complement Sparsification pruning ratio. Defaults to cap_alpha when unset.',
    )
    parser.add_argument(
        '--cs_warmup_rounds',
        type=int,
        default=5,
        help='Dense FedAvg rounds to run before enabling Complement Sparsification masks.',
    )
    parser.add_argument(
        '--cs_eta_prime',
        type=float,
        default=0.8,
        help='Multiplier applied to aggregated complement updates in Complement Sparsification.',
    )

    parser.add_argument(
        '--enable_topk_sparsification',
        type=_str2bool,
        nargs='?',
        const=True,
        default=False,
        help='Enable top-k gradient sparsification during uplink compression',
    )
    parser.add_argument(
        '--topk_ratio',
        type=float,
        default=0.1,
        help='Fraction of gradient elements to keep when top-k sparsification is enabled',
    )

    # AdaGQ-specific tuning
    parser.add_argument('--adagq_init_levels', type=int, default=128,
        help='Initial global quantization levels (s_0) for AdaGQ simulation')
    parser.add_argument('--adagq_max_levels', type=int, default=64,
        help='Maximum allowed global quantization levels for AdaGQ simulation')
    parser.add_argument('--adagq_eta', type=float, default=0.5,
        help='Step-size coefficient for AdaGQ quantization level updates')
    parser.add_argument(
        '--reference_client_index',
        type=_parse_reference_client_index,
        default=True,
        help=(
            'Reference client selector: integer index in sampled_clients for manual '
            'selection, "short" to choose the fastest client of the round, or True '
            'to choose via the DDL-E peak deadline algorithm'
        ),
    )
    parser.add_argument(
        '--ddle_start_from_first_completion',
        type=_str2bool,
        nargs='?',
        const=True,
        default=True,
        help=(
            'When using DDL-E reference selection, shift completion times so that '
            'the first client completion is treated as t=0.'
        ),
    )

    args = parser.parse_args()
    if args.layer_alphas is None:
        args.layer_alphas = {}
    if getattr(args, 'layer_rhos', None) is None:
        args.layer_rhos = {}
    return args

def print_args(args, logger=None):
    for k, v in vars(args).items():
        if logger is not None:
            logger.info('{:<16} : {}'.format(k, v))
        else:
            print('{:<16} : {}'.format(k, v))
