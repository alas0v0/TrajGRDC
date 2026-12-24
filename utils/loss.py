import torch
import torch.nn as nn
import torch.nn.functional as functional
from utils.tools import log_and_print
from utils.similarity import pairwise_emd2sim, pairwise_emd2dist


def initialize_loss(args):
    if args.loss_type == "mse":
        my_loss = SimpleMSELoss(emb_sim_metric=args.emb_sim_metric, target=args.train_target)
    elif args.loss_type == "triplet":
        my_loss = TripletLoss(args.train_epochs)
    else:
        raise ValueError("Loss Type Error")
    return my_loss


class SimpleMSELoss(nn.Module):
    def __init__(self, emb_sim_metric="euc", target="distance"):
        super(SimpleMSELoss, self).__init__()
        self.emb_sim_metric = emb_sim_metric  # 'cos', 'euc', 'chebyshev'
        self.mse = nn.MSELoss()
        self.target = target
        log_and_print(f"[Loss Function] Using SimpleMSELoss, metric={self.emb_sim_metric}, target={self.target}")

    def forward(self, traj_vecs1, traj_vecs2, target_dist):
        if self.target == "distance":
            pred_dist = pairwise_emd2dist(traj_vecs1, traj_vecs2, self.emb_sim_metric)
        elif self.target == "sim":
            pred_dist = pairwise_emd2sim(traj_vecs1, traj_vecs2, self.emb_sim_metric)

        return self.mse(pred_dist, target_dist)


class TripletLoss(nn.Module):
    def __init__(self, epochs):
        super(TripletLoss, self).__init__()
        self.mlp_r, self.m = 1, 1

        step = epochs // 5
        self.Ls = {step * 0: (0, 10), step * 1: (10, 10), step * 2: (10, 1), step * 3: (5, 0.1), step * 4: (1, 0.01)}

        self.init_loss(0)
        print(f"[Loss Function] Using TripletLoss")

    def init_loss(self, epoch):
        pass

    def forward(self, epoch, p_input, p_target, n_input, n_target, np_input, np_target, p_weights=None, n_weights=None):

        if epoch in self.Ls:
            self.mlp_r, self.m = self.Ls[epoch]

        #############################
        ######### MLP loss ##########
        #############################
        threshold = n_target - p_target
        rank_loss_mlp = functional.relu(p_input - n_input + threshold)

        # TODO: Consider distances other than euc, such as cos or Chebyshev
        positive_mse_loss = (p_input - p_target) ** 2
        negative_mse_loss = (n_input - n_target) ** 2
        np_mse_loss = (np_input - np_target) ** 2

        if p_weights is not None:
            positive_mse_loss *= p_weights
        if n_weights is not None:
            negative_mse_loss *= n_weights

        mse_loss = positive_mse_loss + negative_mse_loss + np_mse_loss

        return (
            torch.mean(self.mlp_r * rank_loss_mlp),
            torch.mean(self.m * torch.sqrt(mse_loss)),
            torch.mean(self.mlp_r * rank_loss_mlp + self.m * torch.sqrt(mse_loss)),
        )


def dm_loss(x_syn_vec, x_real_vec, T, L):
    """
    x_syn_vec: Embeddings of synthetic trajectories, shape: [M, d]
    x_real_vec: Embeddings of real trajectories, shape: [N, d]
    T: Soft correspondence between synthetic and real trajectories, shape: [M, N], T[a, i] corresponds to the term in the Markdown formula: $\pi^*_{ia}$
    """
    if L == 1:
        d = x_syn_vec.shape[1]

        T_sum = T.sum(dim=1, keepdim=True)  # Marginal probability q for synthetic trajectories, shape: [M, 1]
        weighted_real = T @ x_real_vec  # Synthetic trajectories computed through the soft correspondence matrix, shape: [M, N] @ [N, d] -> [M, d]
        weighted_real_squared = T @ x_real_vec.square()  # [M, d]

        weighted_diff = x_syn_vec.square() * T_sum - 2 * x_syn_vec * weighted_real + weighted_real_squared  # [M, d]
        L1 = weighted_diff.sum() / d
        return L1

    elif L == 2:
        d = x_syn_vec.shape[1]

        T_sum = T.sum(dim=1, keepdim=True)  # Marginal probability q for synthetic trajectories, shape: [M, 1]
        weighted_real = T @ x_real_vec  # Synthetic trajectories computed through the soft correspondence matrix, shape: [M, N] @ [N, d] -> [M, d]

        weighted_diff = x_syn_vec * T_sum - weighted_real  # [M, d]
        L2 = weighted_diff.sum() / d
        return L2

    elif L == 3:
        q = T.sum(dim=1, keepdim=True)  # [M, 1]

        # Weighted center of the corresponding real embeddings
        real_center = (T @ x_real_vec) / q.clamp_min(1e-12)  # [M, d]

        d = x_syn_vec.shape[1]
        L3 = (q * (x_syn_vec - real_center).square()).sum() / d

        return L3

    elif L == 4:
        d = x_syn_vec.shape[1]
        q = T.sum(dim=1, keepdim=True)  # [M, 1]
        weighted_real = T @ x_real_vec  # Synthetic trajectories computed through the soft correspondence matrix, shape: [M, N] @ [N, d] -> [M, d]

        L4 = (q * (x_syn_vec - weighted_real).square()).sum() / d
        return L4

    elif L == 5:
        d = x_syn_vec.shape[1]

        # L1 distance for each pair of embeddings:
        # pairwise_l1[a, i] = sum_k |x_syn_vec[a, k] - x_real_vec[i, k]|
        pairwise_l1 = torch.cdist(x_syn_vec, x_real_vec, p=1)  # [M, d]  # [N, d]  # [M, N]

        # T[a, i] = π*_{ia}
        return (T * pairwise_l1).sum() / d

    raise ValueError(f"Unsupported DM loss type: {L}")
