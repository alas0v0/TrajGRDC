import os
import copy

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import yaml
import time
import torch
import datetime
import numpy as np
import torch.nn as nn

from utils.tools import log_ini, set_seed, log_and_print
from utils.data_process import TrajData

from parameter_setting import parse_args
from utils.syn_data_ini import k_medoids_sampling
from utils.loss import initialize_loss, dm_loss
from models import get_model
from dataloader import TrajSimLeaDataLoader
from evaluate import test, getEmbeddingsFromFull
from train import train_one_epoch_convtraj, train_one_epoch_trajcl, train_one_epoch_other, train_one_epoch_dualsim
from utils.similarity import emds2dist, compute_T, compute_true_distance


# During evaluation
# 1. Use the discrete dataloader for ConvTraj synthetic training, validation, and test sets; keep the model unchanged
# 2. DualSIMformer weights b,l,1 represent weights relative to a grid cell and are not 1; set them to 1 in collate
args = parse_args()
with open(args.config_path) as f:
    config = yaml.safe_load(f)
# Directory for saving experiment results
curr_time = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
if args.syn_method == "DM":
    lr_mom_str = ""
else:
    lr_mom_str = (
        "opt_method_"
        + args.opt_method
        + "_lr_teacher"
        + str(config["model"][args.model]["lr_teacher"][args.opt_method]).replace(".", "dot")
        + "_mom"
        + str(args.mom).replace(".", "dot")
        + "_l2"
        + str(args.l2).replace(".", "dot")
    )

if args.distill_output_path is not None:
    output_path = args.distill_output_path
elif args.use_label == "embedding":
    output_path = "./distill_files_emb"
elif args.grid_mode == "soft":
    output_path = "./soft_files_noemb"
else:
    output_path = "./distill_files"

if args.relational_condensation:
    syn_str = "gridMode_" + args.grid_mode + "_testLabel_" + args.use_label + "_useRelationalCondensation"
else:
    syn_str = "gridMode_" + args.grid_mode + "_testLabel_" + args.use_label

save_dir = os.path.join(output_path, args.dataset, args.target_measure, args.emb_sim_metric, args.syn_method, args.model, syn_str, lr_mom_str, curr_time)


if not os.path.exists(save_dir):
    os.makedirs(save_dir)
yaml.dump(dict(vars(args)), open(os.path.join(save_dir, "config.yaml"), "w"))  # Write experiment arguments to config.yaml in args.save_dir

log_ini(save_dir)
set_seed(args.seed)
args.device = torch.device("cuda:" + str(args.gpu_id) if torch.cuda.is_available() else "cpu")
if args.device.type == "cuda":
    # Optimizer CUDA-graph checks use the current CUDA device/stream. Keep it
    # aligned with the device where the model and batches are allocated.
    torch.cuda.set_device(args.device)

# The distilled model and the embedding-label teacher may be different models.
# Keep a separate args object because get_model selects its architecture from
# args.model, while getEmbeddings also needs the corresponding model name.
teacher_model_name = args.teacher_model or args.model
teacher_embedding_metric = args.teacher_emb_sim_metric or args.emb_sim_metric
teacher_args = copy.copy(args)
teacher_args.model = teacher_model_name
teacher_args.emb_sim_metric = teacher_embedding_metric
gw_weights = args.gw_weights
log_and_print(args.grid_mode)
log_and_print(save_dir)
log_and_print(gw_weights)

traj_data = TrajData(args.dataset, args.target_measure, config["datasets"], args.grid_size)
train_dataloader = TrajSimLeaDataLoader(traj_data=traj_data, args=args, mode="train", grid_mode=args.grid_mode)
eval_dataloader = TrajSimLeaDataLoader(traj_data=traj_data, args=args, mode="eval", grid_mode=args.grid_mode)
test_dataloader = TrajSimLeaDataLoader(traj_data=traj_data, args=args, mode="test", grid_mode=args.grid_mode)

# Store evaluation iteration numbers [0, 100, 200...]
eval_it_pool = np.arange(0, args.Iteration + 1, args.eval_it).tolist()
# model_eval_pool lists the model names to train when evaluating the synthetic dataset
model_eval_pool = [args.model]  # Train these models on the optimized condensed dataset and evaluate them
metric_num = 6  # Number of evaluation metrics
syn_num = args.syn_num  # Condensed dataset size

# mean_x = torch.tensor([data_range["mean_lon"], data_range["mean_lat"]], dtype=torch.float, device=args.device).view(1, 1, -1)
# std_x = torch.tensor([data_range["std_lon"], data_range["std_lat"]], dtype=torch.float, device=args.device).view(1, 1, -1)
mean_x = torch.tensor([traj_data.mean_lon, traj_data.mean_lat], dtype=torch.float32, device=args.device).view(1, 1, -1)
std_x = torch.tensor([traj_data.std_lon, traj_data.std_lat], dtype=torch.float32, device=args.device).view(1, 1, -1)

train_dataset = traj_data.train_data
# Initialize the condensed dataset
train_trajs, train_dist = traj_data.train_data[:2]

if args.syn_ini == "randomly_select":
    traj_idx = torch.randperm(len(train_trajs))[: args.syn_num]
    x_syn = [train_trajs[i].clone().detach().requires_grad_(True) for i in traj_idx]
    y_syn = train_dist[traj_idx, :][:, traj_idx].detach().clone().to(args.device)

elif args.syn_ini == "k-medoids":
    traj_idx = k_medoids_sampling(traj_data.train_data[1].numpy(), args.syn_num, max_iters=1000)
    traj_idx = torch.tensor(traj_idx)
    x_syn = [torch.tensor(train_trajs[i], dtype=torch.float, device=args.device) for i in traj_idx]
    y_syn = train_dist[traj_idx, :][:, traj_idx].detach().clone().to(args.device)

elif args.syn_ini == "randomly_generated":
    x_syn = [
        torch.normal(mean=mean_x.squeeze(), std=std_x.squeeze().expand(int(torch.randint(20, args.syn_len_max, ()).item()), -1)) for _ in range(args.syn_num)
    ]
    A = torch.rand(args.syn_num, args.syn_num, dtype=torch.float, device=args.device)
    A = A * (train_dist.max() - train_dist.min()) + train_dist.min()
    y_syn = (A + A.T) / 2
    y_syn[torch.arange(args.syn_num), torch.arange(args.syn_num)] = 0.0
else:
    raise ValueError(f"Unsupported synthetic initialization: {args.syn_ini}")

# Loading a teacher does not seem to change the computation of T
# Each distillation step: x_real_full, x_syn + net -> x_real_vec, x_syn_vec -> embedding distances. TODO: Is this fixed to euc, and should gradients flow through T to x_syn? C_real, C_syn -> compute T; x_real_vec, x_syn_vec + T -> dm_loss
# y is unchanged; use embeddings?

# #=================Randomly initialize a model, then compute embeddings==========
# gw_teacher = get_model(args, config, traj_data)
# #Load the same teacher used for embedding labels
# checkpoint = torch.load(args.teacher_checkpoint, map_location=args.device)
# gw_teacher.load_state_dict(checkpoint["model_state_dict"])
# gw_teacher.eval()

# for param in gw_teacher.parameters():
#     param.requires_grad_(False)

# x_real = train_trajs
# x_real_full_vec = getEmbeddingsFromFull(gw_teacher, args.model, x_real, args, traj_data, required_grad=False)
# # C_real_full = torch.cdist(x_real_full_vec, x_real_full_vec, p=2) #Real distance matrix
# C_real_full = emds2dist(x_real_full_vec, args.emb_sim_metric)  # [N, N]

# x_syn_full_vec = getEmbeddingsFromFull(gw_teacher, args.model, x_syn, args, traj_data)
# # C_syn_full = torch.cdist(x_syn_full_vec, x_syn_full_vec, p=2)# Synthetic distance matrix
# C_syn_full = emds2dist(x_syn_full_vec, args.emb_sim_metric)  # [M, M]

# Compute the initial T
# T = compute_T(C_real_full, C_syn_full)


criterion = initialize_loss(args).to(args.device)

# Keep optimized coordinates on the model device for both grid modes.
x_syn = nn.ParameterList([x.detach().to(args.device) for x in x_syn])
optimizer_data = torch.optim.SGD(x_syn, lr=args.lr_traj, momentum=0.5)  # Optimizer for updating the data, corresponding to the original optimizer_img


all_acc = []  # All measured accuracies and training times; can be removed later

best_acc: dict[str, torch.Tensor] = {}
best_acc_training_time: dict[str, float] = {}
T = None
C_real_full = None


L = 1
use_norm = True
epsilon = 0.15
log_and_print(f"Combined matching loss type: L={L}")
if use_norm:
    log_and_print(f"Compute T with regularization, epsilon={epsilon}")
else:
    log_and_print(f"Compute T without regularization")

log_and_print(f"Update T and syn_x alternately")
log_and_print(f"Full-set loss: real={len(train_trajs)}, synthetic={len(x_syn)}; minibatch arguments are unused")
# log_and_print(f"Scale the loss by 128*100")
iteration_range = range(args.Iteration) if args.skip_evaluation else range(args.Iteration + 1)
it = -1
for it in iteration_range:  # Synthetic dataset update at iteration it
    log_and_print(f"Synthetic dataset update at iteration {it}")
    save_this_it = False
    if not args.skip_evaluation and (it in eval_it_pool or it == args.Iteration):
        # Get the data
        if args.use_label == "embedding" and args.teacher_checkpoint is not None:
            log_and_print(f"use emb label, {args.teacher_checkpoint}")

            # origin_model = args.model
            # args.model = "ConvTraj"

            teacher = get_model(teacher_args, config, traj_data)
            checkpoint = torch.load(args.teacher_checkpoint, map_location=args.device)
            teacher.load_state_dict(checkpoint["model_state_dict"])
            teacher.eval()
            for param in teacher.parameters():
                param.requires_grad_(False)
            teacher_embeddings = getEmbeddingsFromFull(teacher, teacher_model_name, x_syn, teacher_args, traj_data)
            teacher_dist = emds2dist(teacher_embeddings, teacher_embedding_metric)

            y_syn = teacher_dist.detach().clone().to(args.device)

            # args.model = origin_model

        elif args.use_label == "true":
            log_and_print(f"use true label, computing true label:{args.target_measure}")
            y_syn = compute_true_distance(x_syn, args.target_measure)
        else:
            log_and_print("use origin label")

        eval_x_syn = [x.detach() for x in x_syn]
        eval_y_syn = y_syn.detach()

        cur_best_acc: dict[str, torch.Tensor] = {}
        cur_best_acc_training_time: dict[str, float] = {}

        # Evaluate best_topk_acc and training time for models in model_eval_pool trained on the condensed dataset
        for model_eval in model_eval_pool:
            log_and_print("-------------------------\nEvaluation\nmodel_train = %s, model_eval = %s, iteration = %d" % (args.model, model_eval, it))
            best_topk_acc_list = []
            training_time_list = []

            # get data
            train_dataloader_eval = TrajSimLeaDataLoader(
                traj_data=traj_data, args=args, mode="syn", syn_data=(eval_x_syn, eval_y_syn), grid_mode=args.grid_mode
            )
            # Evaluate each model args.num_eval times and record best_topk_acc and training time for each run
            for it_eval in range(args.num_eval):
                # Randomly initialize a model
                net_eval = get_model(args, config, traj_data)
                # Get the learning rate
                lr_net = config["model"][args.model]["lr_teacher"][args.opt_method]  # Same as for real data

                # Get the optimizer
                if args.opt_method == "sgd":
                    eval_optim = torch.optim.SGD(net_eval.parameters(), lr=lr_net, momentum=args.mom, weight_decay=args.l2)
                elif args.opt_method == "adam":
                    eval_optim = torch.optim.Adam(net_eval.parameters(), lr=lr_net, weight_decay=args.l2)
                else:
                    raise ValueError(f"Unsupported optimizer: {args.opt_method}")
                print(lr_net, args.opt_method)
                best_eval_topk_acc_per_eval = -torch.ones(metric_num)  # Store the best validation metrics: top1, top5, top10, top20, top50, R10@50
                test_topk_acc = None
                training_time_per_eval_start = time.time()  # Training time
                # Train the model on the condensed dataset and record the best topk_acc
                for ep in range(args.epoch_eval_train):
                    # Train for one epoch
                    if args.model == "ConvTraj":
                        avg_batch_loss, epoch_training_time = train_one_epoch_convtraj(net_eval, train_dataloader_eval, eval_optim, criterion, args.device, ep)
                    elif args.model == "TrajCL":
                        avg_batch_loss, epoch_training_time = train_one_epoch_trajcl(net_eval, train_dataloader_eval, eval_optim, criterion, args.device)
                    elif args.model == "DualSIMformer":
                        avg_batch_loss, epoch_training_time = train_one_epoch_dualsim(net_eval, train_dataloader_eval, eval_optim, criterion, args.device)
                    elif args.model in ["SIMformer", "GRU", "LSTM", "Linear"]:
                        avg_batch_loss, epoch_training_time = train_one_epoch_other(net_eval, train_dataloader_eval, eval_optim, criterion, args.device)
                    else:
                        raise ValueError(f"Unsupported model: {args.model}")
                    log_and_print(
                        "Eval_Syn (Train): It_eval: {}\tEpoch: {}\tTrain average batch loss: {:.6f}\tEpoch time: {}".format(
                            it_eval, ep, avg_batch_loss, epoch_training_time
                        )
                    )
                    # training_time_per_eval += epoch_training_time  # Add the training time for the current epoch

                    # Evaluate on the validation set
                    eval_topk_acc, epoch_eval_time = test(net_eval, eval_dataloader, args)
                    log_and_print(
                        "Eval_Syn (Eval): It_eval: {}\tEpoch: {}\t{}@Top-k Acc:{}\tEval time:{}".format(
                            it_eval, ep, args.target_measure.upper(), eval_topk_acc, epoch_eval_time
                        )
                    )

                    # If more than half of the metrics improve, update the validation metrics and evaluate on the test set
                    cur_eval_topk_acc = torch.tensor(list(eval_topk_acc.values()))
                    if (cur_eval_topk_acc > best_eval_topk_acc_per_eval).sum() > (metric_num / 2):  # More than half of the metrics improve
                        log_and_print(f"[Epoch {ep}] Best Eval Score Updated, Test Model on Test Dataset...")
                        # Update the validation metrics
                        best_eval_topk_acc_per_eval = cur_eval_topk_acc

                        # Evaluate the model on the test set
                        test_topk_acc, test_time = test(net_eval, test_dataloader, args)
                        log_and_print(
                            "Eval_Syn (Test): It_eval: {}\tEpoch: {}\t{}@Top-k Acc:{}\tTest time:{}\n".format(
                                it_eval, ep, args.target_measure.upper(), test_topk_acc, test_time
                            )
                        )

                if test_topk_acc is None:
                    raise RuntimeError("No test result was recorded; check epoch_eval_train and validation metrics.")
                training_time_list.append(time.time() - training_time_per_eval_start)  # End-to-end training time for this model in this run
                best_topk_acc_list.append(torch.tensor(list(test_topk_acc.values())))  # Best test results for this model in this run

            cur_best_acc[model_eval] = torch.stack(best_topk_acc_list).mean(0)  # Mean best performance across args.num_eval models
            cur_best_acc_training_time[model_eval] = sum(training_time_list) / len(training_time_list)  # Mean training time across args.num_eval models
            all_acc.append((cur_best_acc[model_eval], cur_best_acc_training_time[model_eval]))

        # The condensed dataset improves if more than half of the mean model metrics in model_eval_pool improve
        if not best_acc:
            save_this_it = True
        else:
            save_this_it = (np.stack(list(cur_best_acc.values())).mean(0) > np.stack(list(best_acc.values())).mean(0)).sum() > (metric_num / 2)

        if save_this_it:  # If the synthetic dataset improves, save it and update best_topk_acc
            best_acc.update(cur_best_acc)
            best_acc_training_time.update(cur_best_acc_training_time)
            with torch.no_grad():
                x_syn_save = [x_syn[i].detach().cpu() for i in range(syn_num)]
                y_syn_save = y_syn.detach().cpu()
                torch.save(x_syn_save, os.path.join(save_dir, "syn_trajs_best.pt"))
                torch.save(y_syn_save, os.path.join(save_dir, "syn_ys_best.pt"))
        log_and_print(f"Condensed dataset performance at iteration {it}\ncur_best_acc:{cur_best_acc}\ntraining_time:{cur_best_acc_training_time}")
        log_and_print(f"best_acc:{best_acc}\ntraining_time:{best_acc_training_time}")

    start_time = time.time()
    # Optimize the condensed dataset
    net = get_model(args, config, traj_data)
    net.eval()
    for param in list(net.parameters()):  # Set requires_grad to False for all net parameters
        param.requires_grad = False

    # Both methods match the full source and synthetic sets. Forward passes
    # are chunked by getEmbeddingsFromFull; the loss still uses every trajectory.
    x_real_full_vec_net = getEmbeddingsFromFull(net, args.model, train_trajs, args, traj_data, required_grad=False)
    x_syn_full_vec_net = getEmbeddingsFromFull(net, args.model, x_syn, args, traj_data, required_grad=True)

    if args.relational_condensation:  #
        if it == 0:
            # Relational condensation uses the distilled model's own
            # embedding space. ConvTraj is only used above for embedding labels.
            x_real_full_vec_relation = getEmbeddingsFromFull(net, args.model, train_trajs, args, traj_data, required_grad=False)
            C_real_full = emds2dist(x_real_full_vec_relation, args.emb_sim_metric)  # [N, N]

        if it % 50 == 0:
            x_syn_full_vec = getEmbeddingsFromFull(net, args.model, x_syn, args, traj_data, required_grad=False)  # [M, d]
            # C_syn_full = torch.cdist(x_syn_full_vec, x_syn_full_vec, p=2)
            C_syn_full = emds2dist(x_syn_full_vec, args.emb_sim_metric)  # [M, M]

            if C_real_full is None:
                raise RuntimeError("Real relation matrix has not been computed.")
            T = compute_T(C_real_full, C_syn_full, epsilon=epsilon, tol=1e-4, max_iter=200, use_norm=use_norm)  # shape: [N, M]

            if torch.allclose(T, torch.zeros_like(T)):
                log_and_print(f"Recomputation at iteration {it}: T is an all-zero matrix")
            else:
                log_and_print(f"Recomputation at iteration {it}: T is not an all-zero matrix")

            # log_and_print(
            #     f"T_mass={T.sum().item():.6e}, "
            #     f"T_max={T.max().item():.6e}"
            # )
            log_and_print(f"T min: {T.min().item()}")
            log_and_print(f"T max: {T.max().item()}")
            log_and_print(f"T mean: {T.mean().item()}")
            log_and_print(f"T std: {T.std().item()}")

        loss_avg = 0
        """ update synthetic data """
        loss = torch.tensor(0.0).to(args.device)

        if T is None:
            raise RuntimeError("Transport matrix T has not been computed.")
        pi = T.T
        loss_dm = dm_loss(x_syn_full_vec_net, x_real_full_vec_net, pi, L)
        loss = loss_dm
        log_and_print(f"loss_dm={loss_dm}")

        # loss = loss_dm + gw_weights * loss_gw
        # loss = loss_gw
        # log_and_print(f"loss_dm={loss_dm}, loss_gw={loss_gw}")

        optimizer_data.zero_grad()
        loss.backward()
        log_and_print(
            f"The max l2-norm of x_syn.grad is: {max((torch.linalg.vector_norm(grad, ord=2, dim=-1).max() for x in x_syn for grad in [x.grad] if grad is not None), default=0)}"
        )
        optimizer_data.step()  # Update the data
        loss_avg += loss.item()

        if it % 10 == 0:
            log_and_print("%s iter = %04d, loss = %.4f" % (str(time.strftime("[%Y-%m-%d %H:%M:%S]", time.localtime())), it, loss_avg))
        end_time = time.time()
        log_and_print(f"time cost: {end_time - start_time}")
    else:
        loss_avg = 0
        """ update synthetic data """
        loss = torch.sum((x_real_full_vec_net.mean(dim=0) - x_syn_full_vec_net.mean(dim=0)) ** 2)

        optimizer_data.zero_grad()
        loss.backward()
        log_and_print(f"loss: {loss}")
        log_and_print(
            f"The max l2-norm of x_syn.grad is: {max((torch.linalg.vector_norm(grad, ord=2, dim=-1).max() for x in x_syn for grad in [x.grad] if grad is not None), default=0)}"
        )
        optimizer_data.step()  # Update the data
        loss_avg += loss.item()

        if it % 10 == 0:
            log_and_print("%s iter = %04d, loss = %.4f" % (str(time.strftime("[%Y-%m-%d %H:%M:%S]", time.localtime())), it, loss_avg))
        end_time = time.time()
        log_and_print(f"time cost: {end_time - start_time}")


log_and_print(f"Final condensed dataset performance at iteration {it}\nbest_acc:{best_acc}\ntraining_time:{best_acc_training_time}")
log_and_print("Condensed dataset performance at each iteration:")
for acc in all_acc:
    log_and_print(acc)
