# EVBattery – Battery Capacity Estimation

Repository for the analysis and preprocessing of datasets on the health status of electric vehicle batteries, specifically for **battery capacity estimation**.

This project is based on and builds upon the work presented by He et al. in their paper; more information in [*References*](#references-and-license). 

For the sake of readers, a brief summary of the paper is also provided in this README when needed.


---

## Table of contents

- [Project goal](#project-goal)
- [Dataset](#dataset)
- [Repository structure](#repository-structure)
- [Environments](#environments)
- [Installation from scratch](#installation-from-scratch)
  - [1. Install Miniconda](#1-install-miniconda)
  - [2. Create the Python 3.6 environment](#2-create-the-python-36-environment)
  - [3. Install the dependencies](#3-install-the-dependencies)
- [Consolidating the datasets](#consolidating-the-datasets)
- [Generating the five-fold files](#generating-the-five-fold-files)
- [Understanding `five_fold_utils`](#understanding-five_fold_utils) 
- [How the code loads and splits the data](#how-the-code-loads-and-splits-the-data)
- [Running the capacity-estimation code](#running-the-capacity-estimation-code)
  - [Selecting the dataset](#selecting-the-dataset)
  - [Command-line arguments](#command-line-arguments)
  - [Saving and aggregating the results](#saving-and-aggregating-the-results)
- [Main models](#main-models)
- [Expected computational cost](#expected-computational-cost)
- [Reducing computational cost](#reducing-computational-cost)
  - [1. Record-level sampling](#1-record-level-sampling)
  - [2. Feature selection](#2-feature-selection)
  - [3. Principal Component Analysis (PCA)](#3-principal-component-analysis-pca)
  - [4. Combining sampling and feature selection](#4-combining-sampling-and-feature-selection)
  - [5. Embeddings](#5-embeddings)
- [Results](#results)
- [References and license](#references-and-license)

---

# Project goal

The main objective of this project is to study the EVBattery dataset and evaluate different approaches to **battery capacity estimation**, with a particular focus on reducing computational requirements while preserving predictive performance, using strategies such as **record-level sampling**, **feature selection**, **PCA** and **embeddings**, discussed in [Reducing computational cost](#reducing-computational-cost).

The authors formulate capacity estimation as a regression problem. Only charging snippets for which a capacity value is available are used in the capacity-estimation experiments.

The authors benchmark:
- Random Forest
- XGBoost
- MLP
- Gated CNN
- LSTM

The current implementation contains all of these branches in `capacity_estimation/main.py`. We will focus on Random Forest, XGBoost and LSTM later in this README.

For the thesis work, the authors' implementation is treated as a **black box**: the first objective is to reproduce the original pipeline against which these modifications are evaluated. After that, the aim is to distinguish the effects of each modification and assess the trade-off between predictive performance and computational cost.



# Dataset

## EVBattery dataset

The EVBattery dataset was collected from real-world electric vehicles from three manufacturers. The public release contains:

| Dataset | Vehicles | Anomaly vehicles | Charging snippets | Capacity labels |
|---|---:|---:|---:|---:|
| `battery_dataset1` | 217 | 31 | 629,121 | 349,741 |
| `battery_dataset2` | 198 | 1 | 472,829 | 203,207 |
| `battery_dataset3` | 49 | 16 | 176,327 | 32,974 |
| **Total** | **464** | **48** | **1,278,277** | **585,922** |

The paper states that the capacity labels are real values in approximately the range **28.28–46.23 Ah**.

The complete dataset contains more than 1.2 million charging snippets and working with all these data isn't trivial, as we will see later.

The experiments in this repository are run on `battery_dataset1`, on `battery_dataset2` and on the three datasets combined. `battery_dataset3` is not evaluated on its own because too few of its vehicles have capacity labels (see [Selecting the dataset](#selecting-the-dataset)), but it is part of the combined configuration.

### Features

Each charging snippet contains 128 observations for eight time-series features:

1. average cell voltage
2. charging current
3. SOC
4. maximum cell voltage
5. minimum cell voltage
6. maximum cell temperature
7. minimum cell temperature
8. timestamp

The metadata associated with a snippet includes information such as vehicle number, mileage, charge-segment index, health label and capacity.

The raw public data is stored as pickle (`.pkl`) files, one for each snippet. The capacity-estimation code does not read them directly, but uses a consolidated version of the datasets (see [Consolidating the datasets](#consolidating-the-datasets)).

---
To download the .zip with these datasets, see [References](#references-and-license).


# Repository structure

The expected project layout is:

```text
EVBattery/
│
├── original/
│   ├── battery_dataset1/
│   │   ├── data/
│   │   │   ├── *.pkl
│   │   │   └── ...
│   │   └── label/
│   │       └── label.csv
│   │
│   ├── battery_dataset2/
│   │   └── ...
│   │
│   └── battery_dataset3/
│       └── ...
│
├── processed/
│   ├── dataset1/
│   │   ├── data/
│   │   │   ├── *.dat
│   │   │   └── ...
│   │   └── metadata.pkl
│   │
│   ├── dataset2/
│   │   └── ...
│   │
│   └── dataset3/
│       └── ...
│
├── granite-tsfm/                  # only needed for the TSPulse embeddings
├── requirements.txt
│
└── scripts/
    ├── authors_code/
    │   └── battery_dataset_neurips23dataset_code/
    │       │
    │       ├── capacity_estimation/
    │       │   ├── main.py
    │       │   ├── capacity_dataset.py
    │       │   ├── model.py
    │       │   ├── utils.py
    │       │   ├── analizing_feature_selection.py
    │       │   ├── correlation_feature_selection.py
    │       │   ├── extract_embeddings_TSPulse.py
    │       │   ├── capacity_embedding_model.py
    │       │   ├── train_capacity_embedding.py
    │       │   ├── saved_embeddings/
    │       │   └── results/
    │       │       ├── results.csv
    │       │       ├── LSTMNet/
    │       │       ├── XGBoost/
    │       │       ├── RandomForest/
    │       │       ├── feature_selection_xgboost/
    │       │       └── feature_selection_filter/
    │       │
    │       ├── data/
    │       │   └── five_fold_train_test_split.ipynb
    │       │
    │       ├── five_fold_utils/
    │       │   ├── all_car_dict.npz.npy
    │       │   ├── ind_odd_dict.npz.npy
    │       │   ├── ind_odd_dict1.npz.npy
    │       │   ├── ind_odd_dict2.npz.npy
    │       │   └── ind_odd_dict3.npz.npy
    │       │
    │       └── ...
    │
    └── my_code/
        ├── aggregate_results.py
        ├── analyze_datasets.py
        ├── consolidate_datasets.py
        ├── inspect_pkl.py
        └── ...

```

The datasets, the generated embeddings, the model checkpoints and `granite-tsfm/` are not tracked by Git, because of their size or because they can be regenerated.

The scripts added to `capacity_estimation/` for this thesis are:

| Script | Purpose |
|---|---|
| `analizing_feature_selection.py` | Ranks the features with XGBoost and permutation feature importance |
| `correlation_feature_selection.py` | Ranks the features with Pearson correlation and mutual information |
| `extract_embeddings_TSPulse.py` | Extracts embeddings with the pre-trained TSPulse model |
| `capacity_embedding_model.py` | Defines the custom convolutional encoder |
| `train_capacity_embedding.py` | Trains the custom encoder and exports its embeddings |

> **Important:** the relative paths are significant for both authors' code and my code.

The `processed/` dir is created by **`consolidate_datasets.py`** and is required by the capacity-estimation code (see [Consolidating the datasets](#consolidating-the-datasets)). You can check what each script in `my_code/` does by opening the corresponding file: the first few lines provide an overview of its main purpose.


# Environments

This project uses two separate Python environments:

| Environment | Used for | Main versions |
|---|---|---|
| Conda environment `evbattery` | `main.py`, the feature-selection scripts and the custom embedding | Python 3.6, PyTorch 1.5.1, XGBoost 1.5.2 |
| Virtual environment | The scripts in `my_code/` and `extract_embeddings_TSPulse.py` | Python 3.11, NumPy 2.4.6, PyTorch 2.11.0 |

The original code provided by the authors, located in `authors_code/`, requires Python 3.6. Its dependencies are listed in the next section. TSPulse requires Python 3.11 or later, so its embeddings cannot be extracted from the `evbattery` environment.

> **Important:** The two environments should be kept separate because they require different Python and package versions.



# Installation from scratch

The following procedure recreates the environment used for the capacity-estimation experiments.

## 1. Install Miniconda

Download and install Miniconda for Linux:

```bash
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
```

Run the installer:

```bash
bash Miniconda3-latest-Linux-x86_64.sh
```

Follow the installer instructions and restart the shell, or load Conda manually if requested by the installer.

Verify:

```bash
conda --version
```

---

## 2. Create the Python 3.6 environment

The authors' code is old and was released for Python 3.6.

Create the environment:

```bash
conda create -n evbattery python=3.6
```

Activate it:

```bash
conda activate evbattery
```

Verify:

```bash
python --version
```

Expected:

```text
Python 3.6.xx
```

Also verify which Python executable is being used:

```bash
which python
```

Expected path is similar to:

```text
/home/<user>/miniconda3/envs/evbattery/bin/python
```

---

## 3. Install the dependencies

### Core dependencies used by `my_code`

You can install the required dependencies with your virtual environment activated:

```bash
pip install numpy pandas matplotlib
```

To extract the TSPulse embeddings, also install the IBM `granite-tsfm` library in the same environment, from the root of the repository:

```bash
git clone https://github.com/ibm-granite/granite-tsfm.git
pip install -e granite-tsfm
```

---
### Core dependencies used by `capacity_estimation`

You can install the exact versions used by original authors with:

```bash
pip install -r requirements.txt
```
> **Important**: Make sure that the evbattery conda environment is activated before installing the requirements. Otherwise, the packages may be installed into your system Python environment or another active environment.

I do not recommend doing the same with the requirements of the original authors' code, as they include also dependencies that are only needed for the battery health anomaly detection task, which is not covered in this repository.

---

Check CUDA availability:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```
If it prints *False*, you have to use the CPU-only setup of this project. Otherwise, you can uncomment the `.cuda()` calls in the **`main.py`**, in order to improve the performance.


# Consolidating the datasets

The original datasets contain one small `.pkl` file for each of the 1,278,277 charging snippets. Before running any script in `capacity_estimation/`, they must be converted into a few binary files, using the virtual environment of `my_code`:

```bash
python scripts/my_code/consolidate_datasets.py
```

For each dataset, the script creates the following files in `processed/dataset<N>/`:

| File | Content | Type | Shape |
|---|---|---|---|
| `data/X.dat` | Time series | `float32` | `(n, 128, 8)` |
| `data/vehicle.dat` | Vehicle number | `int16` | `(n,)` |
| `data/mileage.dat` | Mileage | `float64` | `(n,)` |
| `data/charge_segment.dat` | Charge-segment index | `int16` | `(n,)` |
| `data/health_label.dat` | Health label: 0 for `"00"`, 1 for `"10"` | `int8` | `(n,)` |
| `data/capacity.dat` | Capacity label (0 if missing) | `float64` | `(n,)` |
| `metadata.pkl` | Number of snippets, feature names, file names and data types | – | – |

Here `n` is the number of snippets in the dataset. The snippets are sorted by file name, so the content of `<i>.pkl` is stored in row `i` of every file.

Compared with the original files, the consolidated version:

- takes about 5 GB instead of 13 GB, mainly because the time series are stored as `float32` instead of `float64`;
- allows a single snippet to be read without loading the rest of the dataset, through NumPy memory-mapped arrays (`np.memmap`);
- allows the snippets to be filtered by capacity without opening them one by one.

The conversion can be checked with `verify_consolidation_partial.py` (quick check) or `verify_consolidation_full.py` (all snippets), which compare the consolidated data with the original files.


# Generating the five-fold files

Before running `capacity_estimation/main.py`, the authors' preprocessing code must generate the files used to organize the vehicles and perform the five-fold cross-validation split.

The important files are:

```text
five_fold_utils/
├── all_car_dict.npz.npy
├── ind_odd_dict.npz.npy
├── ind_odd_dict1.npz.npy
├── ind_odd_dict2.npz.npy
└── ind_odd_dict3.npz.npy
```

They are created by running all the cells of `data/five_fold_train_test_split.ipynb`. Before running it, set `data_dir` to the absolute path of your `original/` directory.

These files do not contain the actual charging-snippet arrays.

Instead, they contain indexing and split information used later by `CapacityDataset`.

The actual charging snippets are read from the [consolidated datasets](#consolidating-the-datasets). The `.pkl` paths stored in `all_car_dict.npz.npy` are only used to identify them.

If these files do not exist, `main.py` will fail when it tries to load any of them.


# Understanding `five_fold_utils`

## `all_car_dict.npz.npy`

This dictionary maps each vehicle number to the list of pickle files belonging to that vehicle.

During preprocessing, the code reads every `.pkl` file and extracts the vehicle number from its metadata.

The dictionary is then built appending each path to the vehicle number.

Conceptually, the resulting structure is:

```text
dict
 ├── [vehicle number X]
 │     ├── PKL path
 │     ├── PKL path
 │     └── ...
 ├── [vehicle number Y]
 │     ├── PKL path
 │     └── ...
 └── ...
```

For example:

```python
all_car_dict[512]
```

returns the list of `.pkl` files belonging to vehicle `512`.

The global `all_car_dict` contains 464 vehicle IDs, corresponding to the three EVBattery datasets combined.

Therefore, `all_car_dict` is an index from:

```text
vehicle ID → PKL file paths
```

It does not contain the actual `128 × 8` charging-snippet arrays.

## `ind_odd_dict*.npz.npy`

These dictionaries contain the vehicle-number lists used for the cross-validation split.

The terminology comes from the authors' code:

```text
ind → in-distribution
ood → out-of-distribution
```

The preprocessing code first separates vehicles according to the label stored in the PKL metadata (corresponding to the anomaly label):

```python
if this_pkl_file[1]['label'] == '00':
    ind_car_num_list1.add(this_car_number)
else:
    ood_car_num_list1.add(this_car_number)
```

The resulting sets contain unique vehicle numbers rather than individual PKL files.

The vehicle IDs are then converted to lists, sorted, and shuffled:

```python
random.seed(0)

ind_sorted = sorted(ind_car_num_list1)
random.shuffle(ind_sorted)

ood_sorted = sorted(ood_car_num_list1)
random.shuffle(ood_sorted)
```

`random.seed(0)` initializes Python's pseudo-random number generator with a fixed seed. This makes the shuffle reproducible: running the same preprocessing code again produces the same vehicle ordering.

`sorted()` provides a deterministic starting order before the random shuffle.

The resulting lists are stored as:

```python
ind_odd_dict = {}

ind_odd_dict["ind_sorted"] = ind_sorted
ind_odd_dict["ood_sorted"] = ood_sorted
```

and saved with:

```python
np.save('../five_fold_utils/ind_odd_dict1.npz', ind_odd_dict)
```

The files are therefore **vehicle-level split information**, not the actual battery snippets.

The files have the following roles:

```text
ind_odd_dict1.npz.npy
    → vehicles from dataset 1

ind_odd_dict2.npz.npy
    → vehicles from dataset 2

ind_odd_dict3.npz.npy
    → vehicles from dataset 3

ind_odd_dict.npz.npy
    → vehicles from all three datasets combined
```

The global lists are created by combining the three dataset-specific lists, which are then sorted and shuffled again with the same seed.


# How the code loads and splits the data

The capacity pipeline performs the cross-validation split at the **vehicle level**, not at the individual charging-snippet level.

`CapacityDataset` loads:

```text
all_car_dict.npz.npy
ind_odd_dict*.npz.npy
```

and obtains:

```python
self.ind_car_num_list = ind_ood_car_dict['ind_sorted']
self.ood_car_num_list = ind_ood_car_dict['ood_sorted']
```

For a given fold, one fifth of the IND vehicles and one fifth of the OOD vehicles are assigned to the test set. Conceptually:

```text
IND vehicles
    │
    ├── 4/5 → training
    └── 1/5 → testing

OOD vehicles
    │
    ├── 4/5 → training
    └── 1/5 → testing
```

The two resulting groups are then combined to create the training or test vehicle list.

For the training dataset, the selected fold is excluded:

```python
car_number = (
    self.ind_car_num_list[:int(fold_num * len(self.ind_car_num_list) / 5)]
    + self.ind_car_num_list[int((fold_num + 1) * len(self.ind_car_num_list) / 5):]
    + self.ood_car_num_list[:int(fold_num * len(self.ood_car_num_list) / 5)]
    + self.ood_car_num_list[int((fold_num + 1) * len(self.ood_car_num_list) / 5):]
)
```

For the test dataset, only the selected fold is used:

```python
car_number = (
    self.ind_car_num_list[
        int(fold_num * len(self.ind_car_num_list) / 5):
        int((fold_num + 1) * len(self.ind_car_num_list) / 5)
    ]
    +
    self.ood_car_num_list[
        int(fold_num * len(self.ood_car_num_list) / 5):
        int((fold_num + 1) * len(self.ood_car_num_list) / 5)
    ]
)
```

Once the vehicle numbers have been selected, `CapacityDataset` uses `all_car_dict` to find the corresponding snippets. The original PKL files are not opened: their paths only identify the dataset and the row of each snippet in `processed/`. For example, `battery_dataset1/data/123.pkl` is row 123 of `processed/dataset1`:

```python
for each_num in tqdm(car_number):
    for each_pkl in self.all_car_dict[each_num]:
        parts = each_pkl.split('/')
        name = parts[-3].replace('battery_', '')
        row = int(parts[-1][:-len('.pkl')])
```

Only snippets whose capacity is different from zero are then added to the dataset used for the estimation problem. Unlike the original code, this implementation stores the position of the snippet instead of its content (see [Loading strategy](#loading-strategy)):

```python
capacity = float(self.processed[name]["capacity"][row])
if capacity != 0:
    self.battery_dataset.append((name, row))
```

Therefore, the overall process is:

```text
vehicle IDs
    │
    ▼
fold selection
    │
    ▼
all_car_dict
    │
    ▼
(dataset, row) of each snippet
    │
    ▼
capacity != 0
    │
    ▼
battery_dataset.append((dataset, row))
    │
    ▼
__getitem__()  →  read one row of X.dat  →  optional record-level sampling
    │
    ▼
charging snippet
    │
    ├── data: 128 × 8
    └── metadata: vehicle, label, capacity, etc.
```

Finally, each feature is normalized using statistics computed on the first 200 snippets of the training set. The same statistics are applied to the test set.


# Running the capacity-estimation code

Move into the capacity-estimation directory:

```bash
cd scripts/authors_code/battery_dataset_neurips23dataset_code/capacity_estimation
```

The path is relative to the root of the repository.

Make sure the Conda environment is active:

```bash
conda activate evbattery
```

Then run the default LSTM experiment:

```bash
python main.py
```

## Selecting the dataset

The dataset is not a command-line argument. It depends on the default value of `ind_ood_car_dict_path` in the constructor of `CapacityDataset` (`capacity_dataset.py`), which must be changed manually:

| Dataset | File |
|---|---|
| Dataset 1 (current default) | `../five_fold_utils/ind_odd_dict1.npz.npy` |
| Dataset 2 | `../five_fold_utils/ind_odd_dict2.npz.npy` |
| Dataset 3 | `../five_fold_utils/ind_odd_dict3.npz.npy` |
| All datasets | `../five_fold_utils/ind_odd_dict.npz.npy` |

This choice also applies to the feature-selection and embedding scripts, which use the same class.

> **Note:** Dataset 3 was not evaluated on its own, because it has too few vehicles to build valid folds. Only 8 of its 49 vehicles have capacity labels: 5 normal and 3 anomalous. With the five-fold split, the test sets of folds 1 and 2 would be empty, and the one of fold 4 would contain no anomalous vehicles. Dataset 3 is therefore used only as part of the "All datasets" configuration.

## Command-line arguments

The default arguments in the current `main.py` are:

```text
fold_num           = 0
batch_size         = 64
model              = LSTMNet
num_epochs         = 10
sampling           = 100
feature_selection  = disabled
pca                = disabled
pca_components     = 3
pca_batch_snippets = 256
use_embeddings     = disabled
load_saved_dataset = disabled
```

Therefore:

```bash
python main.py
```

is equivalent to:

```bash
python main.py \
    --fold_num 0 \
    --batch_size 64 \
    --model LSTMNet \
    --num_epochs 10 \
    --sampling 100
```

### `--fold_num`

Selects the cross-validation fold. \
Valid values for five-fold cross-validation are: 0, 1, 2, 3 or 4.

```bash
python main.py --fold_num 4
```

### `--batch_size`

Determines how many samples are processed at once during training. After processing one batch, the model uses the computed error to update its parameters.

```bash
python main.py --batch_size 32
```

### `--model`

Selects the model between:

- LSTMNet
- MLP
- GatedCNN
- XGBoost
- RandomForest
- MEAN (it always predicts the mean capacity of the training set)

```bash
python main.py --model XGBoost
```

### `--num_epochs`

For the LSTM/MLP/GatedCNN implementations, this is the number of training epochs. \
For XGBoost, it is equivalent to the number of boosting rounds. Since the default value is 10, the 50 rounds used in the experiments must be set explicitly:

```bash
python main.py --model XGBoost --num_epochs 50
```

### `--sampling`

Percentage of temporal observations to keep in each snippet, from 1 to 100. See [Record-level sampling](#1-record-level-sampling).

```bash
python main.py --sampling 50
```

### `--feature_selection`

If present, only the features listed in `selected_features` (`main.py`) are used. See [Feature selection](#2-feature-selection).

```bash
python main.py --feature_selection
```

### `--pca`, `--pca_components`, `--pca_batch_snippets`

`--pca` enables PCA, `--pca_components` sets the number of components and `--pca_batch_snippets` sets how many snippets are loaded at once while fitting it. See [PCA](#3-principal-component-analysis-pca).

```bash
python main.py --pca --pca_components 3
```

### `--use_embeddings`

If present, XGBoost and Random Forest use previously generated embeddings instead of the charging snippets. The other models do not support this option. See [Embeddings](#5-embeddings).

```bash
python main.py --model RandomForest --use_embeddings
```

### `--load_saved_dataset`

If present, the script loads previously serialized datasets from `saved_dataset/` instead of rebuilding them. The current version of `main.py` does not create these files.

```bash
python main.py --load_saved_dataset
```

## Saving and aggregating the results

For LSTM, XGBoost and Random Forest, `main.py` writes one text file per fold:

```text
results/<model>/<technique>/results_fold_<fold>_<model>.txt
```

The `<technique>` part is set in the `save_results()` function and must be updated manually before running a different experiment, otherwise the new files end up in the wrong directory.

Once the five folds are complete, `scripts/my_code/aggregate_results.py` computes the mean and standard deviation of the test RMSE and moves the files into a subdirectory named after the dataset:

```bash
cd scripts/my_code
python aggregate_results.py \
    --model XGBoost \
    --results-dir feature_sel_5 \
    --dataset "BATTERY DATASET 1"
```

For the LSTM, the fold files contain the MSE (`Final Test Loss`). The script converts it to RMSE.


# Main models

Some of the available models are the following:

### 1. LSTM

The paper describes the LSTM architecture as an LSTM layer followed by two fully connected layers with ReLU activation, hidden dimension 32, Adam with learning rate `0.001`, and 10 training epochs.

The implementation uses:

```text
input_dim = 8
hidden_dim = 32
output_dim = 1
learning_rate = 0.001
loss = MSELoss
```
---

### 2. XGBoost

The current implementation uses:

```text
objective   = reg:squarederror
eta         = 0.1
max_depth   = 4
eval_metric = rmse
tree_method = hist
max_bin     = 64
nthread     = 2
```

The number of boosting rounds is taken from `--num_epochs` and should be 50. The last three parameters were added to reduce memory usage.

---

### 3. Random Forest

The current implementation uses:

```text
n_estimators = 10
random_state = 0
n_jobs       = 10
max_depth    = 4
```


# Expected computational cost

The two main costs are preparing the snippets, which are read and normalized one at a time, and training the models.

With the consolidated datasets, selecting the snippets of a fold takes a few seconds on the CPU-only AMD Ryzen 5 3500U machine used during this project, because the capacity labels are read from a single file.

Neural-network training is also significantly slower on a CPU than on the NVIDIA GPUs used in the authors' experiments.

## Memory requirements: analytical estimate

Each charging snippet mainly consists of two components:

1. a numerical array with shape `(128, 8)`, containing 1,024 float values;
2. a metadata section containing five values: a string, an integer, another string, a float, and a `numpy.float64`.

The following estimate considers all 585,922 snippets with valid capacity labels across the three datasets, as reported in the dataset summary.

### Numerical arrays

The memory required by the numerical arrays depends on the data type used to represent each value:

- `float64`: 8 bytes per value ⟶ 8,192 bytes (8 KiB) per snippet;
- `float32`: 4 bytes per value ⟶ 4,096 bytes (4 KiB) per snippet;
- `float16`: 2 bytes per value ⟶ 2,048 bytes (2 KiB) per snippet.

Considering only the vehicle with the largest number of capacity-labeled snippets from each dataset, and assuming that all these snippets are stored simultaneously, the total size is:

| Vehicle | Capacity-labeled snippets | `float64` | `float32` | `float16` |
|---|---:|---:|---:|---:|
| `51` | 9,101 | 71.101 MiB | 35.550 MiB | 17.775 MiB |
| `431` | 5,337 | 41.695 MiB | 20.847 MiB | 10.423 MiB |
| `521` | 9,060 | 70.781 MiB | 35.390 MiB | 17.695 MiB |

Applying the same calculation to all capacity-labeled snippets in each dataset gives the following estimates:

| Dataset | Capacity-labeled snippets | `float64` | `float32` | `float16` |
|---|---:|---:|---:|---:|
| `battery_dataset1` | 349,741 | 2.668 GiB | 1.334 GiB | 0.667 GiB |
| `battery_dataset2` | 203,207 | 1.550 GiB | 0.775 GiB | 0.388 GiB |
| `battery_dataset3` | 32,974 | 0.252 GiB | 0.126 GiB | 0.063 GiB |
| **Total** | **585,922** | **4.470 GiB** | **2.235 GiB** | **1.118 GiB** |

> **Important**: These values represent the **numerical arrays only**. 

They are theoretical estimates obtained by multiplying the number of snippets by the number of values per snippet and the size of each value. 

For example, using `float64`:

```text
585,922 × 128 × 8 × 8 bytes
= 4,799,873,024 bytes
≈ 4.470 GiB
```

Using `float32` would halve the memory requirements, while `float16` would reduce it to one quarter of the `float64` estimate. However, XGBoost and scikit-learn convert `float16` inputs to `float32` internally, so using `float16` would not reduce the peak memory of these models.

### Additional memory required

The numerical arrays are not the only data kept in memory. The estimates do not account for the metadata of the snippets, any other Python objects, indices, allocation overhead, or other data used by the program.

In other words, the actual memory requirement is higher than the values reported in the previous table. Keep these factors in mind when running the code on your hardware, otherwise you could run into an "Out of Memory" error.

### Loading strategy

The original implementation of `CapacityDataset` stores the loaded snippets in an in-memory list:

```python
self.battery_dataset = []
```

This approach can require substantial RAM because the loaded objects are retained in memory. For this reason, the implementation used in this project stores only the position of each snippet in the [consolidated datasets](#consolidating-the-datasets). `X.dat` is opened with `np.memmap`, so it stays on disk, and a snippet is copied into RAM only when `__getitem__` is called:

```python
data = np.array(source["X"][row])
```

Only the capacity labels and the other metadata, which take a few bytes per snippet, are fully loaded into memory.

This removes the need to keep all snippets in memory simultaneously and avoids opening and deserializing a pickle file at every access. In addition, the operating system can keep the most recently used parts of `X.dat` in its cache when there is free RAM, which speeds up the epochs after the first one.

Even with this change in the authors' code, some algorithms implemented in `main.py`, such as **XGBoost**, still require all training and test snippets to be loaded into memory simultaneously.

Consequently, the memory estimates above should not be interpreted solely as the theoretical size of all numerical arrays if they were held in memory simultaneously, since this scenario actually occurs in some implementations!


# Reducing computational cost

In addition to the strategies discussed in the previous section, which focus on data types and loading methods, four techniques have been adopted to reduce the size of the model input:

| Technique | Configuration | Values per snippet | Input reduction |
|---|---|---:|---:|
| Original input | 128 observations × 8 features | 1,024 | – |
| Record-level sampling | 50% of the observations | 512 | 50% |
| Record-level sampling | 25% of the observations | 256 | 75% |
| Feature selection | 5 features | 640 | 37.5% |
| Feature selection | 3 features | 384 | 62.5% |
| Feature selection | 2 features | 256 | 75% |
| PCA | 3 components | 384 | 62.5% |
| Record-level sampling + feature selection | 25% of the observations, 5 features | 160 | 84.4% |
| TSPulse embedding | 48 values × 8 features | 384 | 62.5% |
| Custom embedding | 128 values | 128 | 87.5% |

In all cases, the vehicle-level five-fold split is not modified.

> **Important:** Computational cost is evaluated through the input size and the corresponding theoretical memory usage. Execution times were not measured.

## 1. Record-level sampling

Record-level sampling reduces the number of temporal observations within each charging snippet, while retaining all eight original features. The number of snippets does not change.

For example, a sampling ratio of 50% reduces each snippet from:

```text
Original shape: (128, 8)
Reduced shape:  (64, 8)
```

The observations are selected at random, without replacement, and kept in chronological order. The selection differs from one snippet to another, but it is reproducible because it depends on a fixed seed and on the index of the snippet.

```bash
python main.py --model RandomForest --sampling 50
```

The same ratio is automatically applied to both the training and the test set, since models such as XGBoost require inputs of the same size.

## 2. Feature selection

The original pipeline uses all eight time-series features for capacity estimation.

To investigate whether all input variables are necessary, the implementation has been extended to support **feature selection** for the relevant models.

The selected features determine which time-series variables are retained from each charging snippet before the model receives the input data.

Reducing the number of selected features also reduces the input dimensionality. For example:

| Input configuration | Features | Values per snippet |
|---|---:|---:|
| Original input | 8 | 1,024 |
| 5 features | 5 | 640 |
| 3 features | 3 | 384 |
| 2 features | 2 | 256 |

The selected feature indices must be applied consistently to both training and test data. All other experimental conditions, including the original vehicle-level cross-validation split, should remain unchanged when comparing feature configurations.

The objective is to identify a smaller set of input variables that preserves, or potentially improves, predictive performance while reducing the dimensionality of the estimation problem.

Two approaches were used to rank the features, always on the training folds only:

- **Permutation feature importance** (`analizing_feature_selection.py`) trains XGBoost and measures how much the RMSE increases when the values of one feature are shuffled among the snippets. It uses an internal validation set, separated by vehicle.
- **Filter methods** (`correlation_feature_selection.py`) measure the relationship between each feature and the capacity, using Pearson correlation and mutual information, without training a model.

The configurations are:

| Configuration | Features | Indices | Based on |
|---|---|---|---|
| 5 features | average cell voltage, charging current, SOC, minimum cell voltage, minimum cell temperature | `[0, 1, 2, 4, 6]` | Permutation feature importance |
| 3 features | charging current, SOC, minimum cell temperature | `[1, 2, 6]` | The 5-feature configuration, without redundant features |
| 2 features | maximum cell temperature, minimum cell temperature | `[5, 6]` | Pearson correlation and mutual information |

The 3-feature configuration removes the two voltages from the 5-feature one, because they are strongly correlated with each other and with the SOC. It keeps one feature for each group of similar variables, to check whether the redundant ones can be discarded without losing accuracy.

To switch configuration, change the `selected_features` list in `main.py`. Indices start from 0 and follow the order of the `FEATURES` list. The timestamp is never useful for the estimation, because its values are the same in every snippet.

## 3. Principal Component Analysis (PCA)

The original pipeline uses eight time-series features for each charging snippet. Although these features provide relevant information for battery capacity estimation, some of them may contain correlated or redundant information.

To investigate whether the input dimensionality can be further reduced while preserving most of the information, the implementation has been extended to support **Principal Component Analysis (PCA)**.

PCA is a dimensionality reduction technique that transforms the original features into a new set of uncorrelated variables, called principal components, ordered according to the amount of variance they explain.

In this project, PCA is applied independently to the feature dimension of each temporal observation. Therefore, each observation originally represented by eight features is transformed into a smaller representation containing a configurable number of principal components.

The implementation uses **IncrementalPCA**, which allows the transformation to be fitted incrementally on batches of data, reducing memory requirements compared to standard PCA.

The number of principal components can be configured through the `--pca_components` argument.
For example:

```bash
python main.py --model XGBoost --pca --pca_components 3
```

With three principal components, each charging snippet is transformed from:

| Input configuration | Features | Values per snippet |
|---|---:|---:|
| Original input | 8 | 1,024 |
| Reduced input | 3 | 384 |

The choice of three components is supported by the explained variance analysis. Across all cross-validation folds, the three components retain more than **96% of the cumulative explained variance** of the original features. For example, in fold 0, the individual explained variance ratios are approximately:

| Principal component | Explained variance |
|---|---:|
| PC1 | 44.40% |
| PC2 | 41.92% |
| PC3 | 10.50% |
| **Cumulative** | **96.81%** |

Consequently, PCA allows the input dimensionality to be substantially reduced while preserving most of the information contained in the original eight features.

> **Important:** PCA and feature selection are mutually exclusive in the current implementation. PCA generates new features by combining the original variables, whereas feature selection retains a subset of the original features. Therefore, the two approaches are evaluated separately.

The objective is to evaluate whether a lower-dimensional representation can reduce computational requirements while preserving battery capacity-estimation accuracy.

## 4. Combining sampling and feature selection

Record-level sampling and feature selection can be applied together. With 25% of the observations and the 5 features described above, each snippet is reduced from `(128, 8)` to `(32, 5)`, that is from 1,024 to 160 values (84.4% less):

```bash
python main.py --model XGBoost --num_epochs 50 --sampling 25 --feature_selection
```

Before running it, set a dedicated output directory in `save_results()` (for example `combined/sampling-25_feature_sel_5`), otherwise the results are saved in the same directory as feature selection alone.

## 5. Embeddings

An embedding is a compact vector that summarizes a whole charging snippet. Here it replaces the original `128 × 8` values as the input of XGBoost and Random Forest.

Two types of embeddings are compared:

| | TSPulse | Custom |
|---|---|---|
| Model | Pre-trained by IBM on generic time series | Convolutional encoder trained on EVBattery |
| Training on this dataset | None | Supervised, with capacity as the target |
| Values per snippet | 384 | 128 |

### 5.1. TSPulse

`extract_embeddings_TSPulse.py` uses the [`granite-timeseries-tspulse-r1`](https://huggingface.co/ibm-granite/granite-timeseries-tspulse-r1) model without any fine-tuning.

Each of the eight features is processed separately. Its 128 observations are interpolated to 512, the input length required by the model, and summarized by 48 values. The eight vectors are then concatenated, for a total of 384 values.

This script must be run from the Python 3.11 environment.

```bash
python extract_embeddings_TSPulse.py \
    --fold_num 0 \
    --out_root saved_embeddings/TSPULSEembeddings \
    --dataset_name dataset1
```

`--dataset_name` only sets the name of the output directory: the data still depend on [the dataset selected](#selecting-the-dataset) in `capacity_dataset.py`.

### 5.2. Custom embedding

`train_capacity_embedding.py` trains a small one-dimensional convolutional network with residual blocks, followed by a regression head that predicts the capacity. After training, the head is discarded and the 128 values produced by the encoder are exported.

A separate encoder is trained for each fold, using only its training vehicles. The test fold is evaluated once, after the last epoch. Two versions have been tested, trained for 1 and 10 epochs.

```bash
python train_capacity_embedding.py \
    --fold_num -1 \
    --num_epochs 10 \
    --output_dir saved_embeddings/myEmbeddings/10_epochs/dataset1 \
    --export_embeddings
```

`--fold_num -1` runs all five folds. As with TSPulse, `--output_dir` does not select the dataset.

> **Important:** The encoder must be trained on the complete `128 × 8` snippets. The input reduction therefore concerns the final regression model only, and does not include the cost of training the encoder and extracting the embeddings.

### 5.3. Using the embeddings

```bash
python main.py --model XGBoost --num_epochs 50 --use_embeddings
```

The embeddings to load are selected by the `embedding_dir` variable in the XGBoost and Random Forest branches of `main.py`, which currently points to the custom embeddings trained for 1 epoch on dataset 1.


# Results

The table shows the mean test RMSE over the five folds, in Ah (lower is better). D1 and D2 are `battery_dataset1` and `battery_dataset2`, while "All" refers to the three datasets combined.

| Technique | LSTM D1 | LSTM D2 | LSTM All | XGB D1 | XGB D2 | XGB All | RF D1 | RF D2 | RF All |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 1.69 | 1.40 | 1.72 | 1.72 | 1.39 | 1.77 | 1.78 | 1.43 | 1.89 |
| Record-level sampling, 50% | 1.69 | 1.40 | 1.71 | 1.72 | 1.38 | 1.78 | 1.78 | 1.43 | 1.89 |
| Record-level sampling, 25% | 1.69 | 1.43 | 1.72 | 1.73 | 1.38 | 1.78 | 1.78 | 1.43 | 1.89 |
| Feature selection, 5 features | 1.70 | 1.41 | 1.74 | 1.73 | 1.39 | 1.78 | 1.78 | 1.43 | 1.88 |
| Feature selection, 3 features | 1.78 | 1.38 | 1.89 | 1.77 | 1.40 | 1.83 | 1.78 | 1.43 | 1.88 |
| Feature selection, 2 features | 1.78 | 1.46 | 1.89 | 1.79 | 1.48 | 1.91 | 1.77 | 1.47 | 1.92 |
| PCA, 3 components | 1.79 | 1.47 | 1.86 | 1.77 | 1.40 | 1.86 | 1.78 | 1.43 | 1.90 |
| Record-level sampling 25% + 5 features | 1.70 | 1.43 | 1.73 | 1.73 | 1.38 | 1.78 | 1.78 | 1.43 | 1.88 |
| TSPulse embedding | – | – | – | 1.84 | 1.46 | 1.75 | 1.85 | 1.49 | 1.79 |
| Custom embedding, 1 epoch | – | – | – | 1.71 | 1.41 | 1.72 | 1.70 | 1.40 | 1.73 |
| Custom embedding, 10 epochs | – | – | – | 1.59 | 1.50 | 1.65 | 1.61 | 1.48 | 1.70 |

Embeddings were not tested with the LSTM, since they no longer have a temporal dimension.

The complete results are stored in `capacity_estimation/results/results.csv`, with one row for each combination of model, technique and dataset. Its main columns are:

| Column | Meaning |
|---|---|
| `rmse_mean`, `rmse_std` | Mean and standard deviation of the test RMSE over the five folds (Ah) |
| `deterioration_pct` | RMSE change with respect to the baseline of the same model and dataset. Negative values are improvements |
| `input_size_reduction_pct` | Reduction in the number of values per snippet |
| `ram_saved_mib` | Theoretical memory saved on the numerical arrays, assuming `float32` (4 bytes per value) for all models and techniques |

The directories inside `results/` contain the values of the individual folds.


# References and license

The project is based on the following paper:

> Haowei He et al., *EVBattery: A Large-Scale Electric Vehicle Dataset for Battery Health and Capacity Estimation*, arXiv:2201.12358v3, 2023.

You can read the [paper](https://arxiv.org/abs/2201.12358) on arXiv and download the [EVBattery Dataset](https://doi.org/10.6084/m9.figshare.23301881)  on Figshare