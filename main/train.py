import os
import logging
from datetime import datetime
import torch

import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


from train_argument import parser, print_args

import random
import copy

from time import time
from model import CNN_model, mobilenetv2, resnet_q, resnet, vgg
from utils import *
from Simulator import Simulator
from Split_Data import Non_iid_split, data_stats
from dataset_utils import build_dataset_setup, normalize_dataset_name


def _normalize_dataset_name(dataset: str) -> str:
    return normalize_dataset_name(dataset)


def _format_dataset_name(dataset: str) -> str:
    mapping = {
        "fashion-mnist": "fmnist",
    }
    normalized = _normalize_dataset_name(dataset)
    if normalized in mapping:
        return mapping[normalized]
    return normalized.replace('-', '')


def _format_prune_ratio(ratio) -> str:
    try:
        value = float(ratio)
    except (TypeError, ValueError):
        return ""
    if value <= 0.0:
        return ""
    text = f"{value:.4f}".rstrip('0').rstrip('.')
    return text


def _build_output_basename(args) -> str:
    dataset = _format_dataset_name(getattr(args, "dataset", ""))
    admm_enabled = bool(getattr(args, "enable_admm_pruning", False))
    prune_ratio = ""
    if admm_enabled:
        prune_ratio = _format_prune_ratio(getattr(args, "cap_alpha", None))
    if admm_enabled:
        admm_part = "admmon"
        if prune_ratio:
            admm_part += prune_ratio
    else:
        admm_part = "admmoff"
    topk_enabled = bool(getattr(args, "enable_topk_sparsification", False))
    dynamic_enabled = bool(getattr(args, "dynamic_bitwidth", False))
    strategy = str(getattr(args, "bitwidth_strategy", "adagq")).lower().strip()
    if topk_enabled:
        dynamic_part = "topk"
    elif strategy == "efsgd":
        dynamic_part = "efsgd"
    elif dynamic_enabled:
        dynamic_part = strategy if strategy in {"bapq", "adagq", "cata", "cs", "complement_sparsification", "fair"} else "adagq"
    else:
        dynamic_part = "fedavg"
    return f"{dataset}_{admm_part}_{dynamic_part}"

def main(args):
    normalized_dataset = _normalize_dataset_name(getattr(args, "dataset", ""))
    if normalized_dataset:
        args.dataset = normalized_dataset
    output_basename = _build_output_basename(args)
    if not getattr(args, "affix", None) or args.affix == 'natural_train':
        args.affix = output_basename
    save_folder = args.affix

    log_folder = os.path.join(args.log_root, save_folder) #return a new path
    model_folder = os.path.join(args.model_root, save_folder)

    makedirs(log_folder)
    makedirs(model_folder)


    setattr(args, 'log_folder', log_folder) #setattr(obj, var, val) assign object attribute to its value, just like args.'log_folder' = log_folder
    setattr(args, 'model_folder', model_folder)

    logger = create_logger(log_folder, output_basename, 'info')
    logger.info("Experiment started at %s", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    print_args(args, logger) #It prints arguments

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset_setup = build_dataset_setup(args.dataset)
    dataset_class = dataset_setup.dataset_class
    num_classes = dataset_setup.num_classes
    in_channels = dataset_setup.in_channels
    image_size = dataset_setup.image_size
    train_transform = dataset_setup.train_transform
    test_transform = dataset_setup.test_transform

    tr_dataset = dataset_class(
        args.data_root,
        train=True,
        transform=train_transform,
        download=True,
    )

    # evaluation during training
    te_dataset = dataset_class(
        args.data_root,
        train=False,
        transform=test_transform,
        download=True,
    )

    Non_iid_tr_datasets, Non_iid_te_datasets = Non_iid_split(
            num_classes, args.num_clients, tr_dataset, te_dataset, args.alpha)
    
    local_tr_data_loaders = [DataLoader(dataset, num_workers = 0,
                                        batch_size = args.batch_size, 
                                        shuffle = True)
                    for dataset in Non_iid_tr_datasets]
    local_te_data_loaders = [DataLoader(dataset, num_workers = 0,
                                        batch_size = args.batch_size, 
                                        shuffle = True)
                    for dataset in Non_iid_te_datasets]

    client_data_counts, client_total_samples = data_stats(Non_iid_tr_datasets, num_classes, args.num_clients)
    client_te_data_counts, client_total_te_samples = data_stats(Non_iid_te_datasets, num_classes, args.num_clients)

    while 1 in np.remainder(client_total_samples, args.batch_size) or 1 in np.remainder(client_total_te_samples, args.batch_size): #There should be more than one sample in a batch
            Non_iid_tr_datasets, Non_iid_te_datasets = Non_iid_split(
            num_classes, args.num_clients, tr_dataset, te_dataset, args.alpha)
            client_data_counts, client_total_samples = data_stats(Non_iid_tr_datasets, num_classes, args.num_clients)
            client_te_data_counts, client_total_te_samples = data_stats(Non_iid_te_datasets, num_classes, args.num_clients)    
    

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.model == "Base_CNN":
        model = CNN_model.Base_CNN(
            n_bit=args.n_bit,
            in_features=in_channels,
            num_classes=num_classes,
            image_size=image_size,
        ).to(device)
    elif args.model == "resnet18_q":
        model = resnet_q.resnet18_q(n_bit=args.n_bit, num_classes=num_classes, in_channels=in_channels).to(device)
    elif args.model == "resnet18":
        model = resnet.resnet18(num_classes=num_classes, in_channels=in_channels).to(device)
    elif args.model == "vgg16":
        model = vgg.build_vgg16(num_classes=num_classes, in_channels=in_channels).to(device)
    elif args.model == "mobilenetv2":
        model = mobilenetv2.mobilenetv2(num_classes=num_classes, in_channels=in_channels).to(device)
    else:
        raise ValueError(f"Unsupported model: {args.model}")

    trainer = Simulator(args, logger, local_tr_data_loaders, local_te_data_loaders, device)
    trainer.initialization(copy.deepcopy(model))
    trainer.FedAvg()

if __name__ == '__main__':
    args = parser()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    random.seed(args.seed)
    main(args)
