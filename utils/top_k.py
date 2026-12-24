import torch
import torch.nn.functional as functional


def _distance_block(query, candidates, metric):
    """Compute distances for a query block without building the full matrix."""
    if metric == "chebyshev":
        return (query.unsqueeze(1) - candidates.unsqueeze(0)).abs().amax(dim=-1)
    if metric == "euc":
        return torch.cdist(query, candidates, p=2)
    if metric == "cos":
        query = functional.normalize(query, dim=-1)
        candidates = functional.normalize(candidates, dim=-1)
        return 1.0 - query @ candidates.transpose(0, 1)
    raise ValueError(f"Unsupported embedding metric: {metric}")


def top_k(emds, ground_truth, metric="euc", ground_truth_knn=None, block_size=512):
    """
    emds: tensor, shape=(n, d),  n is the number of samples, d is the feature dimension (128 in this study)
    ground_truth: tensor, shape=(n, n), ground_distance_matrix, ground_truth[i, j] is the distance between i-th and j-th samples
    """

    query_size = ground_truth.shape[0]
    topk_list = [1, 5, 10, 20, 50]
    total_hits = {k: 0 for k in topk_list}
    total_hits["R10@50"] = 0

    if ground_truth_knn is None:
        ground_truth_knn = torch.argsort(ground_truth, dim=1).cpu().numpy()
    max_k = min(50, query_size - 1)
    real_neighbors = torch.as_tensor(ground_truth_knn[:, 1 : max_k + 1], device=emds.device, dtype=torch.long)

    # exp(-distance) has the same ranking as ascending distance. Keep only the
    # nearest 50 neighbors for each query instead of making a full N x N matrix.
    predicted_neighbors = []
    with torch.no_grad():
        for start in range(0, query_size, block_size):
            end = min(start + block_size, query_size)
            distances = _distance_block(emds[start:end], emds, metric)
            row_ids = torch.arange(start, end, device=emds.device)
            distances[torch.arange(end - start, device=emds.device), row_ids] = torch.inf
            predicted_neighbors.append(torch.topk(distances, k=max_k, dim=1, largest=False).indices)
    predicted_neighbors = torch.cat(predicted_neighbors, dim=0)

    # The intersections are small (at most 50 x 50), so batch them on-device
    # instead of moving every row through NumPy.
    for k in topk_list:
        if k > max_k:
            continue
        total_hits[k] = (predicted_neighbors[:, :k].unsqueeze(2) == real_neighbors[:, :k].unsqueeze(1)).any(dim=2).sum().item()
    total_hits["R10@50"] = (predicted_neighbors[:, :max_k].unsqueeze(2) == real_neighbors[:, :10].unsqueeze(1)).any(dim=2).sum().item()

    # Calculate the hit rate.
    for k in topk_list:
        total_hits[k] = total_hits[k] / (k * query_size)
    total_hits["R10@50"] = total_hits["R10@50"] / (10 * query_size)
    # The precision is 6 decimal.
    for k in total_hits.keys():
        total_hits[k] = round(total_hits[k], 6)
    return total_hits
