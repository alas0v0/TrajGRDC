# TrajGRDC

## Get Start

### Code Description

The main files and folders are:

- `main_train_model.py`: Train the trajectory encoder on the full training dataset and save the teacher model.
- `main_DM_teacher_net.py`: Perform trajectory dataset condensation with soft grids, embedding labels, and relational matching, followed by training and evaluation on the condensed dataset.
- `dataset.py` and `dataloader.py`: Prepare trajectory datasets and construct data loaders.
- `train.py` and `evaluate.py`: Train trajectory encoders and evaluate trajectory similarity retrieval.
- `models/`: The trajectory encoder implementations.
- `utils/`: Utility functions for data processing, grid encoding, loss computation, and relational matching.
- `parameter_setting.py` and `config.yaml`: Command-line arguments, dataset paths, and model configurations.

Training checkpoints are generated in `train_files/`. Condensation results and logs are generated in the directory specified by `--distill_output_path`.

### Prerequisites

Please install:

- Python 3.11
- PyTorch with CUDA support
- NumPy, PyYAML, POT, torchmetrics, tslearn, and SciPy

```bash
conda create -n trajgrdc python=3.11
conda activate trajgrdc
```

Install PyTorch following the instructions at https://pytorch.org/get-started/locally/, then install the remaining dependencies:

```bash
pip install numpy PyYAML POT torchmetrics tslearn scipy
```

### Datasets

Dataset files are not included in this repository. For the Porto DTW experiment, prepare:

- `porto_coord_10000.pkl`: 10,000 trajectories, each with longitude and latitude coordinates of shape `[length, 2]`.
- `dis_matrix_dtw_10k.pkl`: The corresponding DTW distance matrix of shape `[10000, 10000]`.

Set the file paths in `config.yaml` under `datasets.porto.traj_data` and `datasets.porto.dis_matrix.dtw`. The code uses 3,000 trajectories for training, 1,000 for validation, and 6,000 for testing.

## Run

Run the following commands from the directory containing `main_train_model.py` and `config.yaml` (`core_code/` in the original project).

The example uses **Porto / DTW / ConvTraj** on GPU 1. Change `--gpu_id` according to your machine.

1. Train the teacher model on the full training dataset.

```bash
python main_train_model.py --dataset porto --target_measure dtw --model ConvTraj --gpu_id 1 --seed 0 --batch_size 32 --train_epochs 100 --opt_method adam --loss_type triplet --train_target distance --emb_sim_metric euc --grid_mode hard
```

2. Run condensation with soft grids, embedding labels, and relational matching. Replace `/path/to/best_model.pt` with the teacher checkpoint generated under `train_files/` in Step 1.

```bash
python main_DM_teacher_net.py --dataset porto --target_measure dtw --model ConvTraj --gpu_id 1 --seed 0 --batch_size 32 --train_epochs 100 --opt_method adam --loss_type triplet --train_target distance --emb_sim_metric euc --syn_method DM --syn_num 300 --syn_ini randomly_select --lr_traj 0.1 --Iteration 500 --eval_it 50 --epoch_eval_train 100 --num_eval 1 --grid_mode soft --temperature 0.7 --neighbor_num 3 --use_label embedding --relational_condensation --teacher_checkpoint /path/to/best_model.pt --distill_output_path ./results/trajgrdc
```

Evaluation runs automatically during condensation. The selected synthetic trajectories (`syn_trajs_best.pt`), labels (`syn_ys_best.pt`), run configuration, and logs are saved under `results/trajgrdc/`.
