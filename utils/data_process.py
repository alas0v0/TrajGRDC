import torch
import numpy as np
import pickle as pk
import hashlib
import json
import os
from .grid import Grid


class TrajData(object):
    def __init__(self, dataset, target_measure, dataset_config, grid_size):
        # Load the dataset in a 3:1:6 ratio.
        self.train_start, self.eval_start, self.test_start = 0, 3000, 4000

        # Load the data
        traj_data_path = dataset_config[dataset]["traj_data"]
        dis_matrix_path = dataset_config[dataset]["dis_matrix"][target_measure]

        # Cache all derived data because grid conversion and image encoding are
        # repeated for every training run.
        cache_metadata = {
            "version": 1,
            "dataset": dataset,
            "target_measure": target_measure,
            "grid_size": repr(grid_size),
            "dataset_config": repr(dataset_config[dataset]),
            "sources": [self._file_signature(traj_data_path), self._file_signature(dis_matrix_path)],
        }
        cache_key = hashlib.sha256(json.dumps(cache_metadata, sort_keys=True).encode("utf-8")).hexdigest()[:16]
        cache_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cache_soft", "traj_data")
        cache_path = os.path.join(cache_dir, f"{dataset}_{target_measure}_{cache_key}.pkl")

        if self._load_cache(cache_path, cache_metadata):
            print(f"Loaded TrajData cache: {cache_path}")
            return

        traj_data = pk.load(open(traj_data_path, "rb"))
        dis_matrix = pk.load(open(dis_matrix_path, "rb"))

        if target_measure == "dtw":
            dis_matrix = dis_matrix / np.max(dis_matrix[: self.eval_start, : self.eval_start])  # follow Neutraj, T3S and TMN, normalize the distance matrix by the maximum value of the training set.
        self.lon_range = dataset_config[dataset]["lon_range"]
        self.lat_range = dataset_config[dataset]["lat_range"]
        data_range = dataset_config[dataset]["data_range"]
        self.mean_lon = data_range["mean_lon"]
        self.mean_lat = data_range["mean_lat"]
        self.std_lon = data_range["std_lon"]
        self.std_lat = data_range["std_lat"]

        # Compute statistics and process the data
        self.grid = Grid(delta=grid_size, lon_range=self.lon_range, lat_range=self.lat_range)

        traj_lens, self.x_grid_idx_list, self.y_grid_idx_list, self.grid_idx_list, self.traj_data_tensor = TrajData.getTrajs(traj_data, self.grid)

        self.traj_lens = torch.tensor(traj_lens, dtype=torch.int32)  # Lengths of all trajectories as a tensor
        # np.repeat(self.traj_lens[None, :], repeats=len(self.traj_lens), axis=0)  # Revisit if needed
        self.max_traj_len = self.traj_lens.max()
        self.min_traj_len = self.traj_lens.min()
        # Get the corresponding matrices
        train_dis_matrix = torch.tensor(dis_matrix[self.train_start : self.eval_start, self.train_start : self.eval_start]).float()
        eval_dis_matrix = torch.tensor(dis_matrix[self.eval_start : self.test_start, self.eval_start : self.test_start]).float()
        test_dis_matrix = torch.tensor(dis_matrix[self.test_start :, self.test_start :]).float()

        # Data split: xxx_data = (trajectories, distance matrix, trajectory lengths, x-axis grid IDs, y-axis grid IDs, flattened grid IDs)
        self.train_data = (
            self.traj_data_tensor[self.train_start : self.eval_start],
            train_dis_matrix,
            self.traj_lens[self.train_start : self.eval_start],
            self.x_grid_idx_list[self.train_start : self.eval_start],
            self.y_grid_idx_list[self.train_start : self.eval_start],
            self.grid_idx_list[self.train_start : self.eval_start],
        )

        self.eval_data = (
            self.traj_data_tensor[self.eval_start : self.test_start],
            eval_dis_matrix,
            self.traj_lens[self.eval_start : self.test_start],
            self.x_grid_idx_list[self.eval_start : self.test_start],
            self.y_grid_idx_list[self.eval_start : self.test_start],
            self.grid_idx_list[self.eval_start : self.test_start],
        )

        self.test_data = (
            self.traj_data_tensor[self.test_start :],
            test_dis_matrix,
            self.traj_lens[self.test_start :],
            self.x_grid_idx_list[self.test_start :],
            self.y_grid_idx_list[self.test_start :],
            self.grid_idx_list[self.test_start :],
        )

        # TODO. Brand New Topic for next paper: Looking for an automated method to determine the value of alpha.
        if target_measure == "fret":
            self.alpha = 8
        if target_measure == "haus":
            self.alpha = 8
        if target_measure == "dtw":
            self.alpha = 16

        os.makedirs(cache_dir, exist_ok=True)
        with open(cache_path, "wb") as cache_file:
            pk.dump({"metadata": cache_metadata, "data": self.__dict__}, cache_file, protocol=pk.HIGHEST_PROTOCOL)
        print(f"Saved TrajData cache: {cache_path}")

    @staticmethod
    def getTrajs(traj_data, grid: Grid):
        traj_lens = []
        x_grid_idx_list, y_grid_idx_list, grid_idx_list = [], [], []
        traj_data_tensor = []

        for i in range(len(traj_data)):
            temp_traj = torch.tensor(traj_data[i], dtype=torch.float, device="cpu")
            x_grid_idxes, y_grid_idxes, grid_idxes = grid.traj2grid_seq(traj=temp_traj, list_type="sepa")
            traj_data_tensor.append(temp_traj)
            traj_lens.append(len(temp_traj))
            x_grid_idx_list.append(x_grid_idxes)
            y_grid_idx_list.append(y_grid_idxes)
            grid_idx_list.append(grid_idxes)
        return (traj_lens, x_grid_idx_list, y_grid_idx_list, grid_idx_list, traj_data_tensor)

    @staticmethod
    def _file_signature(path):
        path = os.path.abspath(path)
        stat = os.stat(path)
        return {"path": path, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}

    def _load_cache(self, cache_path, cache_metadata):
        if not os.path.exists(cache_path):
            return False

        try:
            with open(cache_path, "rb") as cache_file:
                cached = pk.load(cache_file)
            if cached.get("metadata") != cache_metadata:
                return False
            self.__dict__.update(cached["data"])
            return True
        except (OSError, EOFError, KeyError, TypeError, pk.UnpicklingError):
            return False
