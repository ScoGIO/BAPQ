import os
import json
import logging
from datetime import datetime
from typing import List
import sys

path = os.getcwd() #current path
sys.path.append(os.path.abspath(os.path.join(path, os.pardir))) #import the parent directory

from model import quantization
import numpy as np
import torch
import torch.nn as nn
# from binarization import MaskedMLP, MaskedConv2d


def list2cuda(_list):
    array = np.array(_list)
    return numpy2cuda(array)

def numpy2cuda(array):
    tensor = torch.from_numpy(array)

    return tensor2cuda(tensor)

def tensor2cuda(tensor):
    if torch.cuda.is_available():
        tensor = tensor.cuda()

    return tensor

def one_hot(ids, n_class):
    assert len(ids.shape) == 1, 'the ids should be 1-D'

    out_tensor = torch.zeros(len(ids), n_class)

    out_tensor.scatter_(1, ids.cpu().unsqueeze(1), 1.)

    return out_tensor
    
def evaluate(_input, _target, method='mean'):
    correct = (_input == _target).astype(np.float32)
    if method == 'mean':
        return correct.mean()
    else:
        return correct.sum()


def _clear_handlers(logger: logging.Logger) -> None:
    """Detach and close all handlers attached to ``logger``."""

    handlers: List[logging.Handler] = list(logger.handlers)
    for handler in handlers:
        logger.removeHandler(handler)
        handler.close()


def create_logger(save_path='', file_type='', level='debug'):

    if level == 'debug':
        _level = logging.DEBUG
    elif level == 'info':
        _level = logging.INFO
    else:
        _level = logging.INFO

    parts = ["fed_experiment"]
    if save_path:
        parts.append(os.path.abspath(save_path))
    if file_type:
        parts.append(str(file_type))
    logger_name = "|".join(parts)

    logger = logging.getLogger(logger_name)
    logger.setLevel(_level)
    logger.propagate = False

    _clear_handlers(logger)

    cs = logging.StreamHandler() #It is one of the handdlers in logging module. It sends logging output to streams such as sys.stderr or any file-like object
    cs.setLevel(_level)
    logger.addHandler(cs)

    if save_path != '':
        base_name = file_type or 'log'
        name_root, name_ext = os.path.splitext(str(base_name))
        timestamp = datetime.now().strftime('%m%d%H%M')
        if name_ext and name_ext != '.txt':
            # Keep any non-txt extensions while still adding the timestamp.
            file_base = f"{name_root}_{timestamp}{name_ext}"
        else:
            file_base = f"{name_root}_{timestamp}.txt"
        file_name = os.path.join(save_path, file_base)
        fh = logging.FileHandler(file_name, mode='w') #makes your custom logger to log in to a different file
        fh.setLevel(_level)

        logger.addHandler(fh)

    return logger

def makedirs(path):
    if not os.path.exists(path):
        os.makedirs(path)

def load_model(model, file_name):
    model.load_state_dict(
            torch.load(file_name, map_location=lambda storage, loc: storage))

def save_model(model, file_name):
    torch.save(model.state_dict(), file_name)


def topk_sparsify(tensor: torch.Tensor, ratio: float) -> torch.Tensor:
    """Return a top-k sparsified copy of ``tensor``.

    Args:
        tensor: Input tensor to sparsify.
        ratio: Fraction of elements to keep by magnitude (0.0-1.0).
    """
    if tensor.numel() == 0:
        return tensor
    try:
        ratio_value = float(ratio)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid top-k ratio: {ratio}") from exc
    if ratio_value <= 0.0:
        return torch.zeros_like(tensor)
    if ratio_value >= 1.0:
        return tensor

    flat = tensor.reshape(-1)
    k = max(1, int(round(ratio_value * flat.numel())))
    _, indices = torch.topk(flat.abs(), k, largest=True, sorted=False)
    mask = torch.zeros_like(flat, dtype=flat.dtype)
    mask.scatter_(0, indices, 1.0)
    return (flat * mask).reshape_as(tensor)



