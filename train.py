import time
import torch
import torch.nn as nn

VEC_NORM = True


def train_one_epoch_convtraj(model, train_dataloader, optimizer, criterion, device, epoch):
    dataloader = train_dataloader.get_dataloader()
    start_time = time.time()
    model.train()
    epoch_loss = 0
    for idx, batch in enumerate(dataloader):
        inputs_lon_array, inputs_lat_array, inputs_lon_lat_image_array, distance_array = batch

        anchor_embedding, positive_embedding, negative_embedding = model(inputs_lon_array, inputs_lat_array, inputs_lon_lat_image_array)

        # Revisit whether to apply this
        if VEC_NORM:
            anchor_embedding = nn.functional.normalize(anchor_embedding, dim=1)
            positive_embedding = nn.functional.normalize(positive_embedding, dim=1)
            negative_embedding = nn.functional.normalize(negative_embedding, dim=1)

        positive_distance_target = torch.as_tensor(distance_array[0]).to(device)
        negative_distance_target = torch.as_tensor(distance_array[1]).to(device)
        cross_distance_target = torch.as_tensor(distance_array[2]).to(device)

        positive_learning_distance = torch.linalg.vector_norm(anchor_embedding - positive_embedding, ord=2, dim=1)
        negative_learning_distance = torch.linalg.vector_norm(anchor_embedding - negative_embedding, ord=2, dim=1)
        cross_learning_distance = torch.linalg.vector_norm(positive_embedding - negative_embedding, ord=2, dim=1)

        # forward (triplet loss)
        _, _, loss = criterion(
            epoch,
            positive_learning_distance,
            positive_distance_target,
            negative_learning_distance,
            negative_distance_target,
            cross_learning_distance,
            cross_distance_target,
        )

        # backward
        epoch_loss += loss.item()  # total loss of this epoch
        #################### Gradient descent and backpropagation  ####################
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=4.0)  # Prevent gradient explosion.
        optimizer.step()
    end_time = time.time()
    return epoch_loss / (idx + 1), end_time - start_time


def train_one_epoch_trajcl(model, train_dataloader, optimizer, criterion, device):
    dataloader = train_dataloader.get_dataloader()  # Get a torch.utils.data.dataloader.DataLoader instance

    if train_dataloader.train_target == "sim":
        target = train_dataloader.similarity.to(device)
    elif train_dataloader.train_target == "distance":
        target = train_dataloader.dis_matrix.to(device)

    start_time = time.time()
    model.train()
    epoch_loss = 0
    for idx, batch in enumerate(dataloader):

        batch_idx = batch[0].to(device)
        weights = batch[1][0].to(device)
        linear_idx = batch[1][1].long().to(device)
        padded_traj_grid_ids = (weights, linear_idx)
        padded_trajs_emb_p = batch[2].to(device)
        traj_lens = batch[3].to(device)
        src_padding_mask = batch[4].to(device)

        shuffled_batch_idx = torch.randperm(batch_idx.shape[0], device=device)
        shuffled_idx = batch_idx[shuffled_batch_idx]

        batch_target = target[batch_idx, shuffled_idx]

        # forward
        traj_vecs = model(padded_traj_grid_ids, padded_trajs_emb_p, traj_lens, src_padding_mask)
        if VEC_NORM:
            traj_vecs = nn.functional.normalize(traj_vecs, dim=1)
        # AI: MSE loss compares predicted and ground-truth relations between embedding pairs.
        loss = criterion(traj_vecs, traj_vecs[shuffled_batch_idx], batch_target)
        # backward
        epoch_loss += loss.item()  # total loss of this epoch

        #################### Gradient descent and backpropagation  ####################
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=4.0)  # Prevent gradient explosion.
        optimizer.step()
    end_time = time.time()
    return (epoch_loss / (idx + 1), end_time - start_time)  # Return mean loss per batch and training time for one epoch


def train_one_epoch_dualsim(model, train_dataloader, optimizer, criterion, device):
    dataloader = train_dataloader.get_dataloader()  # Get a torch.utils.data.dataloader.DataLoader instance
    if train_dataloader.train_target == "sim":
        target = train_dataloader.similarity.to(device)
    elif train_dataloader.train_target == "distance":
        target = train_dataloader.dis_matrix.to(device)
    start_time = time.time()
    model.train()
    epoch_loss = 0
    for idx, batch in enumerate(dataloader):

        batch_idx, trajs, weights, linear_idx, trajs_mask = (
            batch[0].to(device),
            batch[1].to(device),
            batch[2].to(device),
            batch[3].to(device),
            batch[4].to(device),
        )

        # Shuffle traj_ids within the batch
        shuffled_batch_idx = torch.randperm(batch_idx.shape[0])
        shuffled_idx = batch_idx[shuffled_batch_idx]

        # Get similarities
        # batch_sim = similarity[batch_idx, shuffled_idx]  # Similarity
        # distance
        batch_dist = target[batch_idx, shuffled_idx]

        # forward
        traj_vecs = model(trajs, weights, linear_idx, trajs_mask)
        if VEC_NORM:
            traj_vecs = nn.functional.normalize(traj_vecs, dim=1)
        # loss = criterion(traj_vecs, traj_vecs[shuffled_batch_idx], batch_sim) # Compute MSE loss between vector distances and ground-truth distances (after negative-log normalization)
        loss = criterion(traj_vecs, traj_vecs[shuffled_batch_idx], batch_dist)  # Compute MSE loss between vector distances and ground-truth distances (after negative-log normalization)

        # backward
        epoch_loss += loss.item()  # total loss of this epoch
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=4.0)  # Prevent gradient explosion.
        optimizer.step()
    end_time = time.time()
    return (epoch_loss / (idx + 1), end_time - start_time)  # Return mean loss per batch and training time for one epoch


def train_one_epoch_other(model, train_dataloader, optimizer, criterion, device):
    dataloader = train_dataloader.get_dataloader()
    if train_dataloader.train_target == "sim":
        target = train_dataloader.similarity.to(device)
    elif train_dataloader.train_target == "distance":
        target = train_dataloader.dis_matrix.to(device)
    else:
        raise ValueError(f"Unsupported train_target: {train_dataloader.train_target}")
    start_time = time.time()
    model.train()
    epoch_loss = 0
    for idx, batch in enumerate(dataloader):
        padded_trajs, trajs_mask, batch_idx = (batch[0].to(device), batch[1].to(device), batch[2].to(device))

        # target trajs idx (Shuffle padded_trajs)
        shuffled_batch_idx = torch.randperm(padded_trajs.shape[0])
        shuffled_idx = batch_idx[shuffled_batch_idx]

        batch_target = target[batch_idx, shuffled_idx]

        traj_vecs = model.forward(padded_trajs, trajs_mask)  # Encode trajectories as vectors
        if VEC_NORM:
            traj_vecs = nn.functional.normalize(traj_vecs, dim=1)
        loss = criterion(traj_vecs, traj_vecs[shuffled_batch_idx], batch_target)
        # backward
        epoch_loss += loss.item()  # total loss of this epoch

        #################### Gradient descent and backpropagation  ####################
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=4.0)  # Prevent gradient explosion.
        optimizer.step()
    end_time = time.time()
    return (epoch_loss / (idx + 1), end_time - start_time)  # Return mean loss per batch and training time for one epoch
