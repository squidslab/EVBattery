import os
import torch
from glob import glob
from pathlib import Path
import numpy as np
from tqdm import tqdm

# Consolidated datasets created by scripts/my_code/consolidate_datasets.py
PROCESSED_DIR = Path(__file__).resolve().parents[4] / "processed"


def load_processed(name):
    """
    Open a consolidated dataset ("dataset1", "dataset2" or "dataset3").
    X stays on disk (memmap), the small per-snippet arrays are read into RAM.
    """
    data_dir = PROCESSED_DIR / name / "data"
    if not (data_dir / "X.dat").exists():
        raise FileNotFoundError(
            f"{data_dir / 'X.dat'} not found: run scripts/my_code/consolidate_datasets.py first"
        )

    capacity = np.fromfile(str(data_dir / "capacity.dat"), dtype=np.float64)
    return {
        "X": np.memmap(str(data_dir / "X.dat"), dtype=np.float32, mode="r",
                       shape=(len(capacity), 128, 8)),
        "vehicle": np.fromfile(str(data_dir / "vehicle.dat"), dtype=np.int16),
        "mileage": np.fromfile(str(data_dir / "mileage.dat"), dtype=np.float64),
        "charge_segment": np.fromfile(str(data_dir / "charge_segment.dat"), dtype=np.int16),
        "health_label": np.fromfile(str(data_dir / "health_label.dat"), dtype=np.int8),
        "capacity": capacity,
    }


# This version of the CapacityDataset class reads the consolidated datasets in
# processed/ instead of the original PKL files. The snippets are not loaded into
# memory: each one is read from the memmap only when it is requested.
class CapacityDataset:
    '''
    If you want to use another vendor, just switch paths

    ind_ood_car_dict_path='../five_fold_utils/ind_odd_dict.npz.npy'
    ind_ood_car_dict_path='../five_fold_utils/ind_odd_dict1.npz.npy'
    ind_ood_car_dict_path='../five_fold_utils/ind_odd_dict2.npz.npy'
    ind_ood_car_dict_path='../five_fold_utils/ind_odd_dict3.npz.npy'
    '''
    def __init__(self, all_car_dict_path='../five_fold_utils/all_car_dict.npz.npy',
                 ind_ood_car_dict_path='../five_fold_utils/ind_odd_dict1.npz.npy',
                 train=True, fold_num=0, sampling=100, seed=26):
        self.all_car_dict = np.load(
            all_car_dict_path,
            allow_pickle=True
        ).item()

        ind_ood_car_dict = np.load(
            ind_ood_car_dict_path,
            allow_pickle=True
        ).item()

        self.ind_car_num_list = ind_ood_car_dict['ind_sorted']
        self.ood_car_num_list = ind_ood_car_dict['ood_sorted']

        self.sampling = sampling
        self.seed = seed

        print(len(self.ind_car_num_list))
        print(len(self.ood_car_num_list))

        if train:
            car_number = (
                self.ind_car_num_list[:int(fold_num * len(self.ind_car_num_list) / 5)]
                + self.ind_car_num_list[int((fold_num + 1) * len(self.ind_car_num_list) / 5):]
                + self.ood_car_num_list[:int(fold_num * len(self.ood_car_num_list) / 5)]
                + self.ood_car_num_list[int((fold_num + 1) * len(self.ood_car_num_list) / 5):]
            )
        else:  # test
            car_number = (
                self.ind_car_num_list[int(fold_num * len(self.ind_car_num_list) / 5):
                                      int((fold_num + 1) * len(self.ind_car_num_list) / 5)]
                + self.ood_car_num_list[int(fold_num * len(self.ood_car_num_list) / 5):
                                         int((fold_num + 1) * len(self.ood_car_num_list) / 5)]
            )

        print('car_number is ', car_number)
        print("Loading data...")

        # Each snippet is identified by (dataset name, row). The original file
        # .../battery_dataset1/data/123.pkl is row 123 of processed/dataset1,
        # so the order of the snippets is the same as with the PKL files.
        self.processed = {}
        self.battery_dataset = []
        self.capacities = []

        for each_num in tqdm(car_number):
            for each_pkl in self.all_car_dict[each_num]:
                parts = each_pkl.split('/')
                dataset_name = parts[-3].replace('battery_', '')
                row = int(parts[-1][:-len('.pkl')])

                if dataset_name not in self.processed:
                    self.processed[dataset_name] = load_processed(dataset_name)

                capacity = float(self.processed[dataset_name]["capacity"][row])
                if capacity != 0:
                    self.battery_dataset.append((dataset_name, row))
                    self.capacities.append(capacity)

    def __len__(self):
        return len(self.battery_dataset)

    def __getitem__(self, idx):
        name, row = self.battery_dataset[idx]
        source = self.processed[name]

        # Copy only this snippet into RAM
        data = np.array(source["X"][row])
        metadata = {
            "car": source["vehicle"][row],
            "mileage": source["mileage"][row],
            "charge_segment": str(source["charge_segment"][row]),
            "label": "10" if source["health_label"][row] == 1 else "00",
            "capacity": self.capacities[idx],
        }

        # ===========================================================================
        # RECORD SAMPLING 
        if self.sampling < 100:
            n_records = max(1, int(data.shape[0] * self.sampling / 100))
            rng = np.random.RandomState(self.seed + idx)
            selected_indices = rng.choice(data.shape[0], size=n_records, replace=False)
            selected_indices = np.sort(selected_indices)
            data = data[selected_indices]
        # ===========================================================================
        return data, metadata

class SlidingWindowDataset_forecast(torch.utils.data.Dataset):
    def __init__(self, data, window, target_dim=None, horizon=1):
        self.data = data
        self.window = window
        self.target_dim = target_dim
        self.horizon = horizon

    def __getitem__(self, index):
        x = self.data[index : index + self.window]
        y = self.data[index + self.window : index + self.window + self.horizon]
        return x, y

    def __len__(self):
        return len(self.data) - self.window

class SlidingWindowDataset_reconstruct(torch.utils.data.Dataset):
    def __init__(self, data, window, target_dim=None, horizon=1):
        self.data = data
        self.window = window
        self.target_dim = target_dim
        self.horizon = horizon

    def __getitem__(self, index):
        x = self.data[index : index + self.window]
        y = self.data[index + self.window : index + self.window + self.horizon]
        return x, y

    def __len__(self):
        return len(self.data) - self.window

