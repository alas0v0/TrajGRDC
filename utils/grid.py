import math
import numpy as np


class Grid(object):
    def __init__(self, delta=0.001, lon_range=[1, 2], lat_range=[1, 2]):

        self.delta = delta
        self.lon_range = lon_range
        self.lat_range = lat_range
        self.neigh_num = 1
        self._init_grid_index()

    def _init_grid_index(self):
        x_axis = np.arange(self.lon_range[0], self.lon_range[1], self.delta)
        y_axis = np.arange(self.lat_range[0], self.lat_range[1], self.delta)
        self.grid_num_x = len(x_axis)
        self.grid_num_y = len(y_axis)

    def traj_point2grid_idx(self, p):
        """
        Map trajectory points to grid IDs; boundary points belong to the next cell, using left-closed, right-open intervals [left, right)
        Returns: x-axis ID, y-axis ID, flattened index ID
        """
        p_lon, p_lat = p
        x_grid_idx = math.floor((p_lon - self.lon_range[0]) / self.delta)
        y_grid_idx = math.floor((p_lat - self.lat_range[0]) / self.delta)
        grid_idx = y_grid_idx * self.grid_num_x + x_grid_idx
        return x_grid_idx, y_grid_idx, grid_idx

    def traj2grid_seq(self, traj=[], list_type="sepa"):
        """
        Convert trajectories to grid ID sequences
        list_type=zip: return one list per trajectory, with (x_grid_idx, y_grid_idx, grid_idx) tuples;
        list_type=sepa: return three lists per trajectory, containing x_grid_idx, y_grid_idx, and grid_idx respectively;
        """
        if list_type == "zip":
            grid_traj = []
            for p in traj:
                x_grid_idx, y_grid_idx, grid_idx = self.traj_point2grid_idx(p)
                grid_traj.append((x_grid_idx, y_grid_idx, grid_idx))
            return grid_traj
        elif list_type == "sepa":
            x_grid_idx_list, y_grid_idx_list, grid_idx_list = [], [], []
            for p in traj:
                x_grid_idx, y_grid_idx, grid_idx = self.traj_point2grid_idx(p)
                x_grid_idx_list.append(x_grid_idx)
                y_grid_idx_list.append(y_grid_idx)
                grid_idx_list.append(grid_idx)
            return x_grid_idx_list, y_grid_idx_list, grid_idx_list
        else:
            raise ValueError(f"list_type only supports sepa and zip")

    def get_neighbor_offsets(self):
        radius = self.neigh_num // 2
        return [(dx, dy) for dx in range(-radius, radius + 1) for dy in range(-radius, radius + 1)]
