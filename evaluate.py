import time
import torch
import torch.nn as nn
from utils.top_k import top_k
from utils.data_process import TrajData
from dataset import image_encode_soft, image_encode_hard, hard_grid_weights
from dataloader import TrajSimLeaDataLoader
from torch.nn.utils.rnn import pad_sequence
from utils.tools import pad_traj_tensor_to_fix_length, get_normalized_padded_traj, get_padded_mask
from dataset import getWeights

VEC_NORM = True


def test(model, test_dataloader, args):
    dataloader = test_dataloader.get_dataloader()  # Get a torch.utils.data.dataloader.DataLoader instance
    dis_matrix = test_dataloader.get_dis_matrix()  # Get pairwise trajectory distances in the evaluation dataset
    mean_lon, mean_lat, std_lon, std_lat = (test_dataloader.mean_lon, test_dataloader.mean_lat, test_dataloader.std_lon, test_dataloader.std_lat)
    model_name = args.model
    start_time = time.time()
    # 1. Obtain trajectory representation vector
    model.eval()
    emds = torch.zeros(len(dataloader.dataset), args.hidden_dim).to(args.device)  # batch_size * hidden_dim
    with torch.no_grad():
        for batch in dataloader:
            if model_name == "ConvTraj":
                IDs, traj_lons, traj_lats, traj_images = (
                    batch[0].to(args.device),
                    batch[1].to(args.device),
                    batch[2].to(args.device),
                    batch[3].to(args.device),
                )
                traj_vecs = model.encode(traj_lons, traj_lats, traj_images)
            elif model_name == "TrajCL":
                IDs = batch[0].to(args.device)
                # AI: TrajCL uses the new weighted input; batch[1] is (weights, linear_idx).
                weights = batch[1][0].to(args.device)
                linear_idx = batch[1][1].long().to(args.device)
                padded_traj_grid_ids = (weights, linear_idx)
                padded_trajs_emb_p = batch[2].to(args.device)
                traj_lens = batch[3].to(args.device)
                src_padding_mask = batch[4].to(args.device)

                traj_vecs = model(padded_traj_grid_ids, padded_trajs_emb_p, traj_lens, src_padding_mask)

            elif model_name == "DualSIMformer":
                IDs, trajs, weights, linear_idx, trajs_mask = (
                    batch[0].to(args.device),
                    batch[1].to(args.device),
                    batch[2].to(args.device),
                    batch[3].to(args.device),
                    batch[4].to(args.device),
                )
                traj_vecs = model(trajs, weights, linear_idx, trajs_mask)

            elif model_name in ["SIMformer", "GRU", "LSTM", "Linear"]:
                padded_trajs, trajs_mask, IDs = (batch[0].to(args.device), batch[1].to(args.device), batch[2].to(args.device))
                traj_vecs = model.forward(padded_trajs, trajs_mask)  # Encode trajectories as vectors
            else:
                raise ValueError("Unsupported model")
            if VEC_NORM:
                traj_vecs = nn.functional.normalize(traj_vecs, dim=1)  # Revisit whether to apply this
            emds[IDs] = traj_vecs
        # 2. calculate top-k acc
    topk_acc = top_k(emds, dis_matrix, metric=args.emb_sim_metric)
    end_time = time.time()
    return topk_acc, end_time - start_time


def getEmbeddings(model, model_name, trajs, device, traj_data: TrajData, grid_mode="soft", eval_mode=True):
    # trajs list[N]
    if eval_mode:
        model.eval()
    # Transfers preserve autograd back to the original trajectory parameters.
    # Both hard and soft preprocessing now run on the model's device.
    trajs = [traj.to(device) for traj in trajs]
    traj_lens = torch.tensor([traj.size(0) for traj in trajs], device=device)
    if model_name == "ConvTraj":
        padded_trajs = pad_traj_tensor_to_fix_length(trajs, traj_data.max_traj_len, pad_value=0.0)
        trajs_mask = get_padded_mask(padded_trajs)
        if grid_mode == "soft":
            images = image_encode_soft(padded_trajs, trajs_mask, traj_data.grid)
        elif grid_mode == "hard":
            valid_mask = torch.arange(padded_trajs.size(1), device=device)[None, :] < traj_lens[:, None]
            images = image_encode_hard(padded_trajs, valid_mask, traj_data.grid)

        padded_normalized_trajs = get_normalized_padded_traj(
            padded_trajs, trajs_mask, traj_data.mean_lon, traj_data.mean_lat, traj_data.std_lon, traj_data.std_lat
        )
        padded_normalized_trajs = padded_normalized_trajs.to(device)
        images = images.to(device)
        traj_vecs = model.encode(padded_normalized_trajs[:, :, 0:1], padded_normalized_trajs[:, :, 1:2], images)

    elif model_name == "TrajCL":
        # Only coordinates are consumed below; legacy grid IDs were discarded.
        padded_trajs = pad_sequence([traj.float() for traj in trajs], batch_first=True)
        max_len = padded_trajs.size(1)
        trajs_mask = torch.arange(max_len, device=padded_trajs.device).unsqueeze(0) < traj_lens.unsqueeze(1)
        padded_trajs_emb_p = TrajSimLeaDataLoader._generate_spatial_features(padded_trajs, trajs_mask, traj_data.grid)
        padded_trajs = padded_trajs.to(device)
        padded_trajs_emb_p = padded_trajs_emb_p.to(device)
        traj_lens = traj_lens.to(device)
        trajs_mask = trajs_mask.to(device)

        # AI: getEmbeddings must use the same new weighted grid representation as training and test.
        weights, linear_idx = getWeights(padded_trajs, trajs_mask, traj_data.grid)
        weights = weights.to(device)
        linear_idx = linear_idx.long().to(device)

        traj_vecs = model((weights, linear_idx), padded_trajs_emb_p, traj_lens, ~trajs_mask)

    elif model_name == "DualSIMformer":
        trajs_padding = pad_sequence(trajs, batch_first=True)  # Get padded trajectories
        trajs_mask = get_padded_mask(trajs_padding)
        if grid_mode == "soft":
            weights, linear_idx = getWeights(trajs_padding, trajs_mask, traj_data.grid)
        elif grid_mode == "hard":
            valid_mask = torch.arange(trajs_padding.size(1), device=device)[None, :] < traj_lens[:, None]
            weights, linear_idx = hard_grid_weights(trajs_padding, valid_mask, traj_data.grid)

        padded_normalized_trajs = get_normalized_padded_traj(
            trajs_padding, trajs_mask, traj_data.mean_lon, traj_data.mean_lat, traj_data.std_lon, traj_data.std_lat
        )
        padded_normalized_trajs, weights, linear_idx, trajs_mask = (
            padded_normalized_trajs.to(device),
            weights.to(device),
            linear_idx.to(device),
            trajs_mask.to(device),
        )
        traj_vecs = model.forward(padded_normalized_trajs, weights, linear_idx, trajs_mask)

    elif model_name in ["SIMformer", "GRU", "LSTM", "Linear"]:
        padded_trajs = pad_sequence(list(trajs), batch_first=True)  # Get padded trajectories
        trajs_mask = get_padded_mask(padded_trajs)
        padded_trajs = get_normalized_padded_traj(padded_trajs, trajs_mask, traj_data.mean_lon, traj_data.mean_lat, traj_data.std_lon, traj_data.std_lat)
        padded_trajs, trajs_mask = padded_trajs.to(device), trajs_mask.to(device)
        traj_vecs = model.forward(padded_trajs, trajs_mask)  # Encode trajectories as vectors

    if VEC_NORM:
        traj_vecs = nn.functional.normalize(traj_vecs, dim=1)  # Revisit whether to apply this
    return traj_vecs


def getEmbeddingsFromFull(model, model_name, trajs, args, traj_data: TrajData, batch_size=128, required_grad=False):
    embedding_batches = []
    model.eval()
    grad_context = torch.enable_grad() if required_grad else torch.no_grad()
    with grad_context:
        for start in range(0, len(trajs), batch_size):
            batch_trajs = trajs[start : start + batch_size]
            batch_embeddings = getEmbeddings(model, model_name, batch_trajs, args.device, traj_data, args.grid_mode)
            embedding_batches.append(batch_embeddings)
    return torch.cat(embedding_batches, dim=0)
