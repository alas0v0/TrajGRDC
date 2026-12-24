import argparse


def int_or_none(value: str):
    """Parse a command-line string as an integer or None; accept None, null, or integer text"""
    if value.lower() in {"none", "null"}:
        return None

    try:
        return int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{value!r} must be an integer, None, or null") from exc


def build_parser():
    parser = argparse.ArgumentParser()

    # experiment related
    parser.add_argument('--dataset', type=str, default='geolife', choices=['porto', 'geolife', 'ais', 'tdrive'], help='Dataset.')
    parser.add_argument('--model', type=str, default='ConvTraj', choices=['ConvTraj', 'TrajCL', 'DualSIMformer', 'SIMformer', 'GRU', 'LSTM', 'Linear'], help='model')
    parser.add_argument('--config_path', type=str, default='./config.yaml', help='config file path')
    parser.add_argument("--gpu_id", type=int, default=3, help="gpu id used")
    parser.add_argument("--seed", type=int, default=0, help="seed")

    # grid index related
    parser.add_argument('--grid_size', type=float, default=0.01, help='L2 regularization for synthetic-set evaluation, MTT training tracks, and DC inner-loop training')
    parser.add_argument('--grid_emb_size', type=int, default=32, help='Grid embedding dimension')
    parser.add_argument('--temperature', type=float, default=0.7, help='Hyperparameter for generating continuous images')
    parser.add_argument('--neighbor_num', type=int, default=3, help='Grid neighborhood size used to compute weights for each trajectory point')
    parser.add_argument('--grid_mode', type=str, default='hard', help='Original hard grid or soft grid')

    parser.add_argument('--use_label', type=str, default='origin', choices=['embedding', 'true', 'origin'], help='Label type to use')
    parser.add_argument('--teacher_checkpoint', type=str, default=None, help='Pretrained model path for generating embedding labels')
    parser.add_argument('--teacher_model', type=str, default=None, choices=['ConvTraj', 'TrajCL', 'DualSIMformer', 'SIMformer', 'GRU', 'LSTM', 'Linear'], help='Embedding teacher model type; defaults to --model')
    parser.add_argument('--teacher_emb_sim_metric', type=str, default=None, choices=['cos', 'euc', 'chebyshev'], help='Teacher embedding distance metric; defaults to --emb_sim_metric')
    parser.add_argument('--relational_condensation', action='store_true', help='Whether to use relational condensation')

    # model related
    parser.add_argument('--batch_size', type=int, default=32, help='batch size for training networks')
    parser.add_argument('--train_epochs', type=int, default=100, help='Number of model training epochs; the training track length is train_epochs+1')
    parser.add_argument('--hidden_dim', type=int, default=128, help='Trajectory embedding dimension')
    parser.add_argument('--opt_method', type=str, default='sgd', choices=['adam', 'sgd'], help='Optimization method type')
    parser.add_argument('--loss_type', type=str, default='triplet', choices=['triplet', 'mse'], help='Optimization method type')
    parser.add_argument('--mom', type=float, default=0.9, help='Momentum for synthetic-set evaluation, MTT training tracks, and DC inner-loop training')
    parser.add_argument('--l2', type=float, default=0, help='L2 regularization for synthetic-set evaluation, MTT training tracks, and DC inner-loop training')
    parser.add_argument('--gw_weights', type=float, default=0.05, help='Weight of gw_loss')

    # Trajectory similarity measures related
    parser.add_argument('--sampling_num', type=int, default=1, help='Modified for efficiency and effectively unused; how many target trajectories to select for each anchor when training the trajectory encoder')
    parser.add_argument('--target_measure', type=str, default='dtw', choices=['dtw', 'haus', 'fret'], help='distance measures for ground truth similarity')
    parser.add_argument('--emb_sim_metric', type=str, default='euc', choices=['cos', 'euc', 'chebyshev'], help='representation simialrity function')
    parser.add_argument('--train_target', type=str, default='distance', choices=['distance', 'sim'], help='representation simialrity function')

    # dataset condensation related
    parser.add_argument('--distill_output_path', type=str, default=None, help='distill output dir')
    parser.add_argument('--file_output_path', type=str, default='./train_files', help='distill output dir')

    parser.add_argument('--syn_num', type=int, default=300, help='Synthetic dataset size')
    parser.add_argument('--Iteration', type=int, default=500, help='Number of condensed dataset updates; how many distillation steps to perform')
    parser.add_argument('--lr_traj', type=float, default=0.1, help='learning rate for updating synthetic trajectories')
    parser.add_argument('--outer_loop', type=int, default=10, help='Number of synthetic trajectory updates per DC iteration')
    parser.add_argument('--inner_loop', type=int, default=50, help='Network training epochs between consecutive DC gradient matching steps')
    parser.add_argument('--use_syn_minibatch', type=int, default=25, help='b_{t+n}; number of sampled minibatches per condensed dataset update; None uses the full condensed dataset')
    parser.add_argument('--use_num_real_per_syn', type=int, default=10, help='Number of real trajectories per synthetic trajectory')
    parser.add_argument('--eval_it', type=int, default=50, help='Evaluate the condensed dataset every args.eval_it updates; evaluation interval')
    parser.add_argument('--num_eval', type=int, default=1, help='Evaluation repetitions per model on the condensed dataset; number of networks to evaluate')
    parser.add_argument('--epoch_eval_train', type=int, default=100, help='100 epochs when evaluating the condensed dataset; epochs to train a model with synthetic data')
    parser.add_argument('--skip_evaluation', action='store_true', help='skip all synthetic-set evaluation and run exactly Iteration updates')
    parser.add_argument('--syn_ini', type=str, default='randomly_select', choices=['randomly_generated', 'randomly_select', 'k-medoids'], help='Whether trajectory lengths can vary during synthetic dataset updates')
    parser.add_argument('--syn_method', type=str, default='DM', choices=['DM', 'DC', 'HDD', 'MTT'], help='Method used to generate the synthetic dataset')

    # HDD related
    parser.add_argument('--hyperbolic_k', type=float, default=1.0, help='Positive curvature scale parameter in the Lorentz model')
    parser.add_argument('--hyperbolic_loss_weight', type=float, default=20.0, help='Weight of the HDD hyperbolic centroid alignment loss')

    # MTT expert-buffer and trajectory-matching related
    parser.add_argument('--buffer_path', type=str, default='./buffers', help='MTT expert buffer root')
    parser.add_argument('--expert_dir', type=str, default=None, help='directory containing replay_buffer_*.pt files for MTT')
    parser.add_argument('--num_experts', type=int, default=1, help='number of expert training trajectories to generate')
    parser.add_argument('--save_interval', type=int, default=1, help='expert trajectories stored per replay-buffer file')
    parser.add_argument('--max_files', type=int_or_none, default=None, help='maximum replay-buffer files used by MTT')
    parser.add_argument('--max_experts', type=int_or_none, default=None, help='maximum experts used from each replay-buffer file')
    parser.add_argument('--lr_lr', type=float, default=1e-05, help='learning rate for the learnable MTT inner learning rate')
    parser.add_argument('--max_start_epoch', type=int, default=45, help='largest possible MTT expert start epoch (exclusive)')
    parser.add_argument('--expert_epochs', type=int, default=3, help='expert epochs between MTT start and target parameters')
    parser.add_argument('--syn_steps', type=int, default=10, help='differentiable synthetic-data steps per MTT update')
    # # parser.add_argument("--syn_sampling_num", type=int, default=5, help="Number of target trajectories randomly selected per anchor when training on the condensed dataset")

    # Variable-length settings. These parameters can also be used independently when contrastive learning is disabled.
    parser.add_argument('--syn_len', type=str, default='fixed', choices=['fixed', 'learnable'], help='Whether trajectory lengths are learnable during synthetic dataset updates')
    parser.add_argument('--ste', type=str, default='E_len_global', choices=['E_len_norm', 'E_len_loc_glo', 'cdf', 'E_len_local', 'E_len_global', 'E_len_loc_dis_sen', 'E_len_glo_dis_sen'], help='Straight-through backpropagation strategy for the learnable length mask')
    parser.add_argument('--syn_len_max', type=int, default=200, help='Maximum synthetic trajectory length')
    parser.add_argument('--lr_len', type=float, default=0.5, help='Learning rate for trajectory length parameters')
    parser.add_argument('--syn_len_para_ini', type=str, default='{"method": "dis_laplace", "scale": 1.0}', help='Dictionary string of initialization parameters for length logits')
    parser.add_argument('--len_norm_factor', type=float, default=10000, help='Length logits regularization coefficient; 0 disables regularization')
    return parser


def parse_args():
    """
    Parse arguments for a regular script
    """
    parser = build_parser()
    return parser.parse_args()
