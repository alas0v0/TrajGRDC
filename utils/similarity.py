# Functions for computing similarity between two trajectory vectors, from SIMformer
# Tool components for calculating similarity
# 1. pairwise_emd2sim: Given pairs of embedding vectors, calculate their pairwise similarity

from torchmetrics.functional.pairwise import pairwise_cosine_similarity
import ot
import torch
from torch import nn
import numpy as np

# Compute DTW and Hausdorff distances
from tslearn.metrics import cdist_dtw
from scipy.spatial.distance import directed_hausdorff
from tslearn.utils import to_time_series_dataset


def chebyshev_distance(v1, v2):
    """
    Compute the Chebyshev distance between two batches of vectors.

    Parameters:
    - A (torch.Tensor): Tensor of shape (batch_size, hidden_dim)
    - B (torch.Tensor): Tensor of shape (batch_size, hidden_dim)

    Returns:
    - torch.Tensor: Tensor of shape (batch_size,) containing the Chebyshev distances
    """
    # calculate the absolute difference between v1 and v2
    diffs = torch.abs(v1 - v2)
    # following the direction of hidden_dim, calculate the maximum value of the absolute difference
    max_diffs = torch.max(diffs, dim=-1).values

    return max_diffs


def chebyshev_distance_matrix(X, block_size=256):
    """
    Compute the Chebyshev distance matrix for a batch of vectors.
    Parameters:
    - X (torch.Tensor): Tensor of shape (batch_size, hidden_dim)
    Returns:
    - torch.Tensor: Distance matrix of shape (batch_size, batch_size),
                    where element [i, j] is the Chebyshev distance between
                    vectors X[i] and X[j].
    """
    # Avoid materializing the full [batch_size, batch_size, hidden_dim]
    # difference tensor, which can exceed GPU memory for a large dataset.
    chunks = []
    for start in range(0, X.shape[0], block_size):
        X_block = X[start : start + block_size].unsqueeze(1)
        diffs = torch.abs(X_block - X.unsqueeze(0))
        chunks.append(torch.max(diffs, dim=2).values)
    return torch.cat(chunks, dim=0)


def pairwise_emd2sim(v1, v2, metric="euc"):
    """
     Given two batches of vectors, calculate the pairwise similarity between them. Supports cos, euc, chebyshev.
     - v1: tensor, shape=(n, d), where n is the number of samples, and d is the feature dimension.
     - v2: tensor, shape=(n, d), where n is the number of samples, and d is the feature dimension.
    - metric: str, method of similarity calculation, named Representation Similarity Function in our paper
         - cos: Cosine similarity
         - euc: Euclidean distance
         - chebyshev: Chebyshev distance
    """
    cos_sim = nn.CosineSimilarity(dim=-1)
    if metric == "cos":
        sim_score = cos_sim(v1, v2)
    if metric == "euc":
        # predict_dis_matrix = torch.norm((v1 - v2), p=2, dim=-1)
        predict_dis_matrix = torch.sqrt(((v1 - v2) ** 2).sum(dim=-1) + 1e-5)
        sim_score = torch.exp(-predict_dis_matrix)  # Map to a similarity space of 0-1
    if metric == "chebyshev":
        sim_score = torch.exp(-chebyshev_distance(v1, v2))
    return sim_score


def pairwise_emd2dist(v1, v2, metric="euc"):
    """Calculate pairwise embedding distance for the selected metric."""
    if metric == "euc":
        # Keep the distance twice differentiable when a sample is paired with
        # itself. Without this term, the Hessian of ||v1 - v2|| at zero is 0/0.
        return torch.sqrt(((v1 - v2) ** 2).sum(dim=-1) + 1e-12)
    if metric == "cos":
        return 1.0 - nn.CosineSimilarity(dim=-1)(v1, v2)
    if metric == "chebyshev":
        return chebyshev_distance(v1, v2)
    raise ValueError(f"Unsupported embedding metric: {metric}")


# def emds2dist(emds, metric="euc"):
#     if metric == "euc":
#         dist_matrix = torch.cdist(emds, emds, p=2)
#     elif metric == "cos":
#         sim_matrix = pairwise_cosine_similarity( emds, zero_diagonal=False, )
#         dist_matrix = 1.0 - sim_matrix
#     elif metric == "chebyshev":
#         dist_matrix = chebyshev_distance_matrix(emds)
#     dist_matrix.fill_diagonal_(0.0)
#     return dist_matrix


def emds2dist(emds, metric="euc", block_size=1024):
    # Real embeddings do not require gradients. Build their relation matrix
    # by rows to avoid simultaneously allocating several full N x N matrices.
    if not emds.requires_grad and metric in ("euc", "cos"):
        with torch.no_grad():
            count = emds.shape[0]
            dist_matrix = emds.new_empty((count, count))
            for start in range(0, count, block_size):
                end = min(start + block_size, count)
                if metric == "euc":
                    block = torch.cdist(emds[start:end], emds, p=2)
                else:
                    block = 1.0 - pairwise_cosine_similarity(emds[start:end], emds, zero_diagonal=False)
                dist_matrix[start:end].copy_(block)
            dist_matrix.fill_diagonal_(0.0)
            return dist_matrix

    if metric == "euc":
        dist_matrix = torch.cdist(emds, emds, p=2)
    elif metric == "cos":
        sim_matrix = pairwise_cosine_similarity(emds, zero_diagonal=False)
        dist_matrix = 1.0 - sim_matrix
    elif metric == "chebyshev":
        dist_matrix = chebyshev_distance_matrix(emds)

    diagonal_mask = torch.eye(dist_matrix.shape[0], dtype=torch.bool, device=dist_matrix.device)
    dist_matrix = dist_matrix.masked_fill(diagonal_mask, 0.0)

    return dist_matrix


def compute_T(C_real, C_syn, p=None, q=None, epsilon=0.5, tol=1e-4, max_iter=300, numItermax=None, verbose=False, use_norm=False):
    if p is None:
        p = torch.full((C_real.shape[0],), 1.0 / C_real.shape[0], dtype=C_real.dtype, device=C_real.device)
    else:
        p = torch.as_tensor(p, dtype=C_real.dtype, device=C_real.device)
        p = torch.clamp(p, min=1e-12)
        p = p / p.sum()

    if q is None:
        q = torch.full((C_syn.shape[0],), 1.0 / C_syn.shape[0], dtype=C_syn.dtype, device=C_syn.device)
    else:
        q = torch.as_tensor(q, dtype=C_real.dtype, device=C_real.device)
        q = torch.clamp(q, min=1e-12)
        q = q / q.sum()

    if use_norm:
        gw_kwargs = {
            "C1": C_real,
            "C2": C_syn.detach(),
            "p": p,
            "q": q,
            "loss_fun": "square_loss",
            "symmetric": True,
            "epsilon": epsilon,
            "stopThr": 1e-7,
            "tol": tol,
            "max_iter": max_iter,
            "verbose": verbose,
            "log": verbose,
        }
        if numItermax is not None:
            gw_kwargs["numItermax"] = numItermax

        result = ot.gromov.entropic_gromov_wasserstein(**gw_kwargs)
        if verbose:
            T, ot_log = result
            errors = ot_log.get("err", [])
            final_error = errors[-1] if errors else None
            print(f"[compute_T] iterations={len(errors)}, " f"final_error={final_error}")
        else:
            T = result
        T = torch.as_tensor(T, dtype=C_syn.dtype, device=C_syn.device)

        return T
    else:
        gw_kwargs = {
            "C1": C_real.detach(),
            "C2": C_syn.detach(),
            "p": p,
            "q": q,
            "symmetric": True,
            "loss_fun": "square_loss",
            "max_iter": max_iter,
            "tol_rel": tol,
            "tol_abs": tol,
            "verbose": verbose,
            "log": verbose,
        }

        result = ot.gromov.gromov_wasserstein(**gw_kwargs)

        if verbose:
            T, ot_log = result
            print(f"[compute_T] iterations={len(ot_log['loss']) - 1}, " f"gw_loss={ot_log['gw_dist']}")
        else:
            T = result

        return torch.as_tensor(T, dtype=C_syn.dtype, device=C_syn.device).detach()


def compute_true_distance(x_syn, metric="dtw"):
    x_syn_numpy = [traj.detach().cpu().numpy() for traj in x_syn]
    if metric == "dtw":
        data = to_time_series_dataset(x_syn_numpy)
        distance_matrix = cdist_dtw(data)

        return torch.tensor(distance_matrix, dtype=torch.float32, device=x_syn[0].device)
    elif metric == "haus":
        n = len(x_syn_numpy)
        distance_matrix = np.zeros((n, n), dtype=np.float32)
        for i in range(n):
            for j in range(i + 1, n):
                traj_i = x_syn_numpy[i]
                traj_j = x_syn_numpy[j]

                # Directed Hausdorff distance from i to j
                d_ij = directed_hausdorff(traj_i, traj_j)[0]

                # Directed Hausdorff distance from j to i
                d_ji = directed_hausdorff(traj_j, traj_i)[0]

                # Symmetric Hausdorff distance
                distance = max(d_ij, d_ji)

                distance_matrix[i, j] = distance
                distance_matrix[j, i] = distance

        return torch.tensor(distance_matrix, dtype=torch.float32, device=x_syn[0].device)

    raise ValueError(f"Unsupported true distance measure: {metric}")
