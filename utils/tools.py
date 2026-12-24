import os
import torch
import random
import logging
import numpy as np


def log_ini(save_dir):
    log_file = os.path.join(save_dir, "printed_info.txt")
    logging.basicConfig(filename=log_file, level=logging.INFO, format="%(asctime)s %(message)s", filemode="w")
    # Write a log entry immediately
    logging.info("Start logging")


def log_and_print(message):
    print(message)
    logging.info(message)


def set_seed(seed: int):
    """
    Helper function for reproducible behavior to set the seed in ``random``, ``numpy``, ``torch`` and/or ``tf`` (if
    installed).

    Args:
        seed (:obj:`int`): The seed to set.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


def pad_traj_tensor_to_fix_length(traj_list, max_length, pad_value=0.0):
    device = traj_list[0].device
    dtype = traj_list[0].dtype
    padded_trajs = torch.full(size=[len(traj_list), max_length, 2], fill_value=pad_value, dtype=dtype, device=device)
    for i, traj in enumerate(traj_list):
        padded_trajs[i, : traj.shape[0]] = traj
    return padded_trajs


def get_padded_mask(padded_trajs):
    return padded_trajs[:, :, -1].ne(0)


def get_normalized_padded_traj(padded_trajs, padding_masks, mean_lon, mean_lat, std_lon, std_lat):

    mean = padded_trajs.new_tensor([mean_lon, mean_lat]).view(1, 1, 2)
    std = padded_trajs.new_tensor([std_lon, std_lat]).view(1, 1, 2)

    # [B, L] -> [B, L, 1]
    mask = padding_masks.to(device=padded_trajs.device, dtype=padded_trajs.dtype).unsqueeze(-1)

    normalized_trajs = (padded_trajs - mean) / std

    return normalized_trajs * mask
