import torch
import numpy as np
from torch.utils.data import Dataset
from utils.tools import pad_traj_tensor_to_fix_length, get_normalized_padded_traj, get_padded_mask
from torch.nn.utils.rnn import pad_sequence


class ConvTrajDatset(Dataset):
    def __init__(self, traj_dataset, max_length, mean_and_std, range, grid, grid_mode):
        super(ConvTrajDatset, self).__init__()
        self.mean_lon, self.mean_lat, self.std_lon, self.std_lat = mean_and_std
        self.lon_range, self.lat_range = range
        self.grid = grid
        self.traj_coor = traj_dataset[0]
        self.x_grid_list = traj_dataset[3]
        self.y_grid_list = traj_dataset[4]
        self.traj_lens = traj_dataset[2]
        self.grid_mode = grid_mode
        self.dataset_num = len(self.traj_coor)
        self.traj_ids = torch.arange(0, self.dataset_num).int()

        # image origin
        # self.traj_images = self.image_encode(self.x_grid_list, self.y_grid_list, self.grid.grid_num_x, self.grid.grid_num_y)
        # self.traj_images = torch.tensor(self.traj_images)

        # padding and mask
        self.padded_tarjs_coor = pad_traj_tensor_to_fix_length(self.traj_coor, max_length, pad_value=0.0)  # shape: [self.dataset_num, max_length, 2]
        self.trajs_mask = get_padded_mask(self.padded_tarjs_coor)  # shape: [self.datset_num, max_length]
        # soft image
        if grid_mode == "soft":
            self.traj_images = image_encode_soft(self.padded_tarjs_coor, self.trajs_mask, self.grid)
        elif grid_mode == "hard":
            self.traj_images = image_encode(self.x_grid_list, self.y_grid_list, self.grid.grid_num_x, self.grid.grid_num_y)
            # Cache hard images on the coordinate device to avoid copying
            # synthetic images from CPU to GPU again for every training batch.
            self.traj_images = torch.tensor(self.traj_images, dtype=torch.float32, device=self.padded_tarjs_coor.device)

        self.padded_normalized_trajs_coor = get_normalized_padded_traj(
            self.padded_tarjs_coor, self.trajs_mask, self.mean_lon, self.mean_lat, self.std_lon, self.std_lat
        )  # shape: [self.dataset_num, max_length, 2]

    def __len__(self):
        return self.dataset_num

    def __getitem__(self, idx):  # shape: [], [max_length, 1], [max_length, 1], [x_grid_num, y_grid_num] # [max_length]
        return (self.traj_ids[idx], self.padded_normalized_trajs_coor[idx, :, 0:1], self.padded_normalized_trajs_coor[idx, :, 1:2], self.traj_images[idx])  # self.trajs_mask[idx]


class TrajCLDataset(Dataset):
    def __init__(self, traj_dataset, mean_lon, mean_lat, std_lon, std_lat):
        super(TrajCLDataset, self).__init__()
        self.mean_lon, self.mean_lat, self.std_lon, self.std_lat = (mean_lon, mean_lat, std_lon, std_lat)
        self.traj_coor = traj_dataset[0]
        self.traj_lens = traj_dataset[2]
        # self.traj_x_grid_ids = traj_dataset[3]
        # self.traj_y_grid_ids = traj_dataset[4]
        self.traj_grid_ids = traj_dataset[5]
        self.dataset_num = len(self.traj_coor)
        self.traj_ids = torch.arange(0, self.dataset_num).int()
        # self.traj_soft_grid_ids
        # self.traj_soft_grid_weights

    def __len__(self):
        return self.dataset_num

    def __getitem__(self, idx):
        coors = self.traj_coor[idx].float()
        grid_ids = torch.as_tensor(self.traj_grid_ids[idx], dtype=torch.float32, device=coors.device).unsqueeze(1)
        grid_xy = torch.cat([grid_ids, coors], dim=1)  # shape: [L, 3], each row is (grid_id, x, y)

        return self.traj_ids[idx], grid_xy, self.traj_lens[idx]


class TrajSimLeaDataset(Dataset):
    def __init__(self, traj_dataset, mean_lon, mean_lat, std_lon, std_lat):
        super(TrajSimLeaDataset, self).__init__()
        self.mean_lon, self.mean_lat, self.std_lon, self.std_lat = (mean_lon, mean_lat, std_lon, std_lat)
        self.traj_coor = traj_dataset[0]
        self.dataset_num = len(self.traj_coor)
        self.traj_ids = torch.arange(0, self.dataset_num).int()

    def __len__(self):
        return self.dataset_num

    def __getitem__(self, idx):
        return self.traj_coor[idx], self.traj_ids[idx]


class TrajDualSimformer(Dataset):
    def __init__(self, traj_dataset, grid, grid_mode="soft"):
        self.traj_coor = traj_dataset[0]
        self.dataset_num = len(self.traj_coor)
        self.traj_ids = torch.arange(0, self.dataset_num).int()
        self.traj_grid_ids = traj_dataset[5]

        self.grid_mode = grid_mode

        if grid_mode == "soft":
            padded_trajs = pad_sequence(self.traj_coor, batch_first=True, padding_value=0.0)
            trajs_mask = get_padded_mask(padded_trajs)
            self.soft_weights, self.soft_linear_idx = getWeights(padded_trajs, trajs_mask, grid)
        else:
            self.soft_weights = None
            self.soft_linear_idx = None

    def __len__(self):
        return self.dataset_num

    def __getitem__(self, idx):

        coors = self.traj_coor[idx].float()

        if self.grid_mode == "soft" and self.soft_weights is not None and self.soft_linear_idx is not None:
            return (self.traj_ids[idx], coors, self.soft_weights[idx], self.soft_linear_idx[idx])

        grid_ids = torch.as_tensor(self.traj_grid_ids[idx], dtype=torch.long).unsqueeze(-1)
        weights = torch.ones_like(grid_ids, dtype=coors.dtype)

        return self.traj_ids[idx], coors, weights, grid_ids


def image_encode(x_list, y_list, x_num_classes, y_num_classes):
    """
    Encode hard trajectory images and return nested lists
    """
    image_list = []
    for i in range(len(x_list)):
        image = np.zeros((x_num_classes, y_num_classes))
        for j in range(len(x_list[i])):
            image[x_list[i][j]][y_list[i][j]] = 1.0
        image_list.append(image.tolist())
    return image_list


def hard_grid_indices(points, grid):
    """Compute discrete grid coordinates on the input device (no coordinate gradient)."""
    origin = points.new_tensor([grid.lon_range[0], grid.lat_range[0]])
    # A tensor divisor avoids CUDA's scalar reciprocal multiplication, which
    # can move exact boundary points into the preceding cell versus legacy CPU division.
    delta = points.new_tensor(grid.delta)
    return torch.floor((points - origin) / delta).long()


def image_encode_hard(points, valid_mask, grid):
    """Binary [B, X, Y] occupancy, including the legacy negative-index behavior."""
    indices = hard_grid_indices(points, grid)
    batch_idx = torch.arange(points.shape[0], device=points.device)[:, None]
    batch_idx = batch_idx.expand_as(valid_mask)[valid_mask]
    indices = indices[valid_mask]
    images = points.new_zeros((points.shape[0], grid.grid_num_x, grid.grid_num_y))
    # Assigning 1 preserves occupancy when a trajectory visits a cell repeatedly.
    images[batch_idx, indices[:, 0], indices[:, 1]] = 1.0
    return images


def hard_grid_weights(points, valid_mask, grid):
    """Single grid ID and unit weight, matching DualSIMformer's soft interface."""
    indices = hard_grid_indices(points, grid)
    linear_idx = indices[..., 1] * grid.grid_num_x + indices[..., 0]
    linear_idx = linear_idx.masked_fill(~valid_mask, 0).unsqueeze(-1)
    return torch.ones_like(linear_idx, dtype=points.dtype), linear_idx


def image_encode_soft(points, valid_mask, grid):
    batch_size = points.shape[0]
    device = points.device
    dtype = points.dtype

    lon_range = grid.lon_range
    lat_range = grid.lat_range
    temperature = grid.temperature
    grid_size = grid.delta
    x_num, y_num = grid.grid_num_x, grid.grid_num_y

    x = (points[..., 0] - lon_range[0]) / grid_size
    y = (points[..., 1] - lat_range[0]) / grid_size
    center_x = torch.floor(x).to(torch.long)
    center_y = torch.floor(y).to(torch.long)
    valid_bool = valid_mask > 0
    temp = max(float(temperature), 1e-12)

    neighbor_offsets = torch.tensor(grid.get_neighbor_offsets(), device=device, dtype=torch.long)
    offset_x = neighbor_offsets[:, 0].view(1, 1, -1)
    offset_y = neighbor_offsets[:, 1].view(1, 1, -1)

    ngx = center_x.unsqueeze(-1) + offset_x
    ngy = center_y.unsqueeze(-1) + offset_y
    inside = valid_bool.unsqueeze(-1) & (ngx >= 0) & (ngx < x_num) & (ngy >= 0) & (ngy < y_num)

    ndist2 = (x.unsqueeze(-1) - (ngx.to(dtype) + 0.5)) ** 2 + (y.unsqueeze(-1) - (ngy.to(dtype) + 0.5)) ** 2
    # logits = -ndist2 / temp
    # logits = torch.where(inside, logits, torch.full_like(logits, -1e9))
    # weights = torch.softmax(logits, dim=-1)
    weights = 1 / (1 + (ndist2 / temp) ** 2)
    weights = torch.where(inside, weights, torch.zeros_like(weights))
    # weights normalize
    # weight_sum = weights.sum(dim=-1, keepdim=True)
    # weights = weights / weight_sum.clamp_min(1e-12)

    linear_idx = ngx * y_num + ngy
    linear_idx = torch.where(inside, linear_idx, torch.zeros_like(linear_idx))

    image_flat = torch.zeros((batch_size, x_num * y_num), device=device, dtype=dtype)
    image_flat.scatter_add_(dim=1, index=linear_idx.reshape(batch_size, -1), src=weights.reshape(batch_size, -1))

    output = 1.0 - torch.exp(-image_flat.view(batch_size, x_num, y_num))
    return output


# DualSIMformer
def getWeights(trajs, valid_mask, grid):

    device = trajs.device
    dtype = trajs.dtype

    grid_size = grid.delta
    lon_min = grid.lon_range[0]
    lat_min = grid.lat_range[0]
    temperature = grid.temperature
    x_num = grid.grid_num_x
    y_num = grid.grid_num_y

    x = (trajs[..., 0] - lon_min) / grid_size
    y = (trajs[..., 1] - lat_min) / grid_size

    center_x = torch.floor(x).to(torch.long)
    center_y = torch.floor(y).to(torch.long)
    valid_bool = valid_mask > 0
    temp = max(float(temperature), 1e-12)

    neighbor_offsets = torch.tensor(grid.get_neighbor_offsets(), device=device, dtype=torch.long)
    offset_x = neighbor_offsets[:, 0].view(1, 1, -1)
    offset_y = neighbor_offsets[:, 1].view(1, 1, -1)

    ngx = center_x.unsqueeze(-1) + offset_x
    ngy = center_y.unsqueeze(-1) + offset_y
    inside = valid_bool.unsqueeze(-1) & (ngx >= 0) & (ngx < x_num) & (ngy >= 0) & (ngy < y_num)

    ndist2 = (x.unsqueeze(-1) - (ngx.to(dtype) + 0.5)) ** 2 + (y.unsqueeze(-1) - (ngy.to(dtype) + 0.5)) ** 2

    logits = -ndist2 / temp
    logits = torch.where(inside, logits, torch.full_like(logits, -1e9))
    weights = torch.softmax(logits, dim=-1)
    # weights=1/(1+ (ndist2 / temp)**2)
    # weights = torch.where(inside, weights, torch.zeros_like(weights))
    # #weights
    # weight_sum = weights.sum(dim=-1, keepdim=True)
    # weights = weights / weight_sum.clamp_min(1e-12)

    linear_idx = ngy * x_num + ngx
    linear_idx = torch.where(inside, linear_idx, torch.zeros_like(linear_idx))
    return weights, linear_idx
