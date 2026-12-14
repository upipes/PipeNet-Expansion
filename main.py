import argparse
import datetime
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.backends.cudnn as cudnn
from rich import print

import baselines.adda as adda
import baselines.dann as dann
import baselines.g2kd as g2kd
import baselines.sourceonly as sonly
import baselines.tpds as tpds
import baselines.vgse as vgse
import dual_align
import utility.data_preparation as data_preparation
from utility.train_base import BASECLASSIFIER


parser = argparse.ArgumentParser(
    description="Physics-informed knowledge-guided cross-area subsurface diagnosis."
)

# Dataset and adaptation scenario settings
parser.add_argument("--cuda", action="store_true", default=False, help="Enable CUDA acceleration")
parser.add_argument("--dataroot", default="Feature-Generation-datasets", help="Directory of extracted backbone features")
parser.add_argument("--rootpath", default=".", help="Project root directory")
parser.add_argument(
    "--zstfrom",
    default="Road",
    choices=["SD", "Road", "real_world", "open_source"],
    help="Original-area dataset",
)
parser.add_argument(
    "--dataset",
    default="SD",
    choices=["SD", "Road", "real_world", "open_source"],
    help="New-area target dataset",
)
parser.add_argument("--zst", action="store_true", default=True, help="Enable cross-area adaptation evaluation")
parser.add_argument("--partial_da", action="store_true", default=False, help="5-to-3 partial adaptation setting")
parser.add_argument("--category_expansion", action="store_true", default=False, help="3-to-5 open-set adaptation setting")
parser.add_argument(
    "--unknown_rejection_threshold",
    type=float,
    default=-1.0,
    help="Fixed softmax confidence threshold for 3-way visual baselines in open-set evaluation (-1 uses source quantile)",
)
parser.add_argument(
    "--unknown_rejection_quantile",
    type=float,
    default=0.05,
    help="Source confidence quantile used to calibrate unknown rejection for visual baselines",
)
parser.add_argument("--numSeeds", type=int, default=1, help="Number of random seeds when --manualSeed is not specified")
parser.add_argument("--manualSeed", nargs="+", type=int, default=None, help="Explicit random seed list (e.g. 0 1 2 3 4)")
parser.add_argument("--save_path", default="result.csv", help="Per-seed result CSV output path")
parser.add_argument("--avg_save_path", default="result_avg.csv", help="Seed-averaged result CSV output path")

# Method, backbone, and knowledge settings
parser.add_argument(
    "--method",
    default="ours",
    choices=["ours", "ICIS", "wDAE", "SubReg", "VGSE"],
    help="Knowledge-guided adaptation method ('ours' for PKG+ISR+CTA, or prior-knowledge baselines: 'ICIS', 'wDAE', 'SubReg', 'VGSE')",
)
parser.add_argument(
    "--image_embedding",
    default="pretrained_resnet50",
    help="Pretrained visual backbone feature name (e.g. pretrained_resnet50, pretrained_convnext_tiny)",
)
parser.add_argument(
    "--class_embedding",
    default="sbert",
    choices=["sbert", "llama", "qwen"],
    help="Frozen text encoder for physics-informed descriptions",
)
parser.add_argument("--llm", default="gpt-6-luna", help="LLM identifier used for physics-informed knowledge generation")
parser.add_argument("--view_num", default=10, type=int, help="Number of diagnostic views per class")

# Prior-knowledge baseline options (wDAE, SubReg, VGSE, ICIS)
parser.add_argument(
    "--vgse_baseline",
    default=None,
    choices=["wavg", "smo"],
    help="Run VGSE CRM baseline ('wavg' or 'smo'); defaults to 'wavg' when --method VGSE",
)
parser.add_argument("--vgse_nbs", type=int, default=5, help="Number of VGSE CRM WAvg neighbors")
parser.add_argument("--vgse_eta", type=float, default=5.0, help="Eta hyperparameter for VGSE CRM WAvg")
parser.add_argument("--vgse_alpha", type=float, default=1.0, help="Alpha hyperparameter for VGSE CRM SMO")
parser.add_argument("--daegnn", action="store_true", default=False, help="Run wDAE-GNN baseline")
parser.add_argument("--subspace_proj", action="store_true", default=False, help="Run SubReg baseline")
parser.add_argument(
    "--single_autoencoder_baseline",
    action="store_true",
    default=False,
    help="Use single-autoencoder regressor (enabled automatically for wDAE and SubReg)",
)
parser.add_argument(
    "--no_sf_ttc",
    action="store_true",
    default=False,
    help="Disable source-free test-time calibration (SF-TTC) for prior-knowledge baselines",
)

# Comparative visual / domain-adaptation baselines (Table 1 & Table 2)
parser.add_argument("--source_only_benchmark", action="store_true", default=False, help="Run Ori-Only baseline")
parser.add_argument("--dann_benchmark", action="store_true", default=False, help="Run DANN baseline")
parser.add_argument("--adda_benchmark", action="store_true", default=False, help="Run ADDA baseline")
parser.add_argument("--tpds_benchmark", action="store_true", default=False, help="Run TPDS baseline")
parser.add_argument("--g2kd_benchmark", action="store_true", default=False, help="Run G2KD baseline")

# Training hyperparameters (None uses method-specific defaults)
parser.add_argument("--nepoch", type=int, default=None, help="Number of adaptation training epochs (default: 100 for ours/visual baselines, 250 for ICIS/wDAE/SubReg)")
parser.add_argument("--batch_size", type=int, default=None, help="Training mini-batch size (default: 16 for ours/visual baselines, 8 for ICIS/wDAE/SubReg)")
parser.add_argument("--lr", type=float, default=None, help="Learning rate for adaptation network (default: 1e-3 for ours/visual baselines, 1e-5 for ICIS/wDAE/SubReg)")
parser.add_argument("--beta1", type=float, default=0.9, help="Adam beta1 parameter")
parser.add_argument("--embed_dim", type=int, default=None, help="Latent dimension for prior-knowledge baselines (default: 1000 for ours, 2048 for ICIS/wDAE/SubReg)")
parser.add_argument("--num_layers", type=int, default=2, help="Number of MLP layers for prior-knowledge baselines")
parser.add_argument("--cos_sim_loss", action="store_true", default=True, help="Use cosine distance loss")
parser.add_argument("--strict_eval", action="store_true", default=True, help="Evaluate on target area only after final epoch")
parser.add_argument("--early_stopping_slope", action="store_true", default=False, help="Enable loss-slope early stopping for ICIS/wDAE/SubReg")
parser.add_argument("--include_unseen", action="store_true", default=True, help="Include new-area representations in reconstruction")

parser.add_argument("--classifier_nepoch", type=int, default=100, help="Epochs for original-area base classifier")
parser.add_argument("--classifier_lr", type=float, default=0.0001, help="Learning rate for original-area base classifier")
parser.add_argument("--classifier_beta1", type=float, default=0.9, help="Adam beta1 for original-area base classifier")

# Baseline-specific hyperparameters
parser.add_argument("--dann_hidden_dim", type=int, default=512, help="Hidden dimension for DANN")
parser.add_argument("--dann_domain_weight", type=float, default=0.1, help="Domain adversarial weight for DANN")
parser.add_argument("--adda_hidden_dim", type=int, default=512, help="Hidden dimension for ADDA")
parser.add_argument("--adda_adv_weight", type=float, default=0.1, help="Adversarial loss weight for ADDA")
parser.add_argument("--adda_pretrain_epochs", type=int, default=50, help="Source pretraining epochs for ADDA")
parser.add_argument("--tpds_align_weight", type=float, default=1.0, help="Pairwise alignment weight for TPDS")
parser.add_argument("--tpds_cc_weight", type=float, default=0.5, help="Category consistency weight for TPDS")
parser.add_argument("--tpds_im_weight", type=float, default=0.1, help="Information maximization weight for TPDS")
parser.add_argument("--tpds_neighbors", type=int, default=5, help="Neighbor count for TPDS")
parser.add_argument("--tpds_steps", type=int, default=3, help="Proxy distribution steps for TPDS")
parser.add_argument("--g2kd_dis_weight", type=float, default=1.0, help="Distillation loss weight for G2KD")
parser.add_argument("--g2kd_stu_weight", type=float, default=0.3, help="Student pseudo-label weight for G2KD")
parser.add_argument("--g2kd_ent_weight", type=float, default=0.1, help="Entropy regularization weight for G2KD")
parser.add_argument("--g2kd_neighbors", type=int, default=5, help="Neighbor count for G2KD")

opt = parser.parse_args()
opt.zst = True
opt.sf_ttc = not opt.no_sf_ttc

# Synchronize shorthand flags and --method for prior-knowledge baselines
if opt.daegnn:
    opt.method = "wDAE"
elif opt.subspace_proj:
    opt.method = "SubReg"
elif opt.vgse_baseline is not None:
    opt.method = "VGSE"

if opt.method == "wDAE":
    opt.daegnn = True
    opt.single_autoencoder_baseline = True
elif opt.method == "SubReg":
    opt.subspace_proj = True
    opt.single_autoencoder_baseline = True
elif opt.method == "VGSE" and opt.vgse_baseline is None:
    opt.vgse_baseline = "wavg"

is_visual_da_baseline = any(
    (
        opt.source_only_benchmark,
        opt.dann_benchmark,
        opt.adda_benchmark,
        opt.tpds_benchmark,
        opt.g2kd_benchmark,
    )
)
is_prior_knowledge_ae = (
    opt.method in ("ICIS", "wDAE", "SubReg") and not is_visual_da_baseline
)
if opt.nepoch is None:
    opt.nepoch = 250 if is_prior_knowledge_ae else 100
if opt.batch_size is None:
    if is_visual_da_baseline:
        opt.batch_size = 32
    elif is_prior_knowledge_ae:
        opt.batch_size = 8
    else:
        opt.batch_size = 16
if opt.lr is None:
    if is_visual_da_baseline:
        opt.lr = 1e-4
    elif is_prior_knowledge_ae:
        opt.lr = 1e-5
    else:
        opt.lr = 1e-3
if opt.embed_dim is None:
    opt.embed_dim = 2048 if (is_prior_knowledge_ae or is_visual_da_baseline) else 1000
if is_prior_knowledge_ae:
    opt.early_stopping_slope = True

if opt.partial_da and opt.category_expansion:
    parser.error("--partial_da and --category_expansion are mutually exclusive")
if not 0.0 <= opt.unknown_rejection_quantile <= 1.0:
    parser.error("--unknown_rejection_quantile must be between 0 and 1")
if opt.unknown_rejection_threshold > 1.0:
    parser.error("--unknown_rejection_threshold must not exceed 1")


def classifier_cache_path(opt, seed):
    return (
        f"{opt.rootpath}/models/base-classifiers/"
        f"{opt.zstfrom}_{opt.image_embedding}_seed{seed}_clr{opt.classifier_lr}_nep{opt.classifier_nepoch}"
    )


def main():
    os.makedirs(opt.rootpath, exist_ok=True)
    if opt.manualSeed is None:
        seedlist = [random.randint(1, 10000) for _ in range(opt.numSeeds)]
    else:
        opt.numSeeds = len(opt.manualSeed)
        seedlist = opt.manualSeed

    if torch.cuda.is_available() and not opt.cuda:
        print("WARNING: CUDA device detected; pass --cuda to enable GPU execution.")

    start_time = datetime.datetime.now()
    print(f"Start time: {start_time}")

    target_acc_seeds, shared_acc_seeds = [], []
    expansion_private_seeds = []
    open_known_seeds, open_unknown_seeds, open_h_seeds, open_overall_seeds = [], [], [], []
    model_runtime_seeds = []

    for seed in seedlist:
        print(f"Random Seed: {seed}")
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if opt.cuda:
            torch.cuda.manual_seed_all(seed)
        cudnn.benchmark = True

        data = data_preparation.DATA_LOADER(opt)

        # Load or train original-area base linear classifier
        base_dir = os.path.join(opt.rootpath, "models", "base-classifiers")
        os.makedirs(base_dir, exist_ok=True)
        model_path = classifier_cache_path(opt, seed)
        if os.path.isfile(model_path):
            opt.current_base_classifier_model = torch.load(model_path, weights_only=False)
        else:
            base_model = BASECLASSIFIER(
                data.train_feature,
                data_preparation.map_label(data.train_label, data.seenclasses),
                data,
                data.nclass,
                opt.cuda,
                seedinfo=seed,
                _lr=opt.classifier_lr,
                _beta1=opt.classifier_beta1,
                _nepoch=opt.classifier_nepoch,
                _batch_size=opt.batch_size,
                _embed_dim=opt.embed_dim,
                _num_layers=opt.num_layers,
                opt=opt,
            ).fit()
            torch.save(base_model, model_path)
            opt.current_base_classifier_model = base_model

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if opt.cuda:
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

        if opt.cuda and torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        common_kwargs = dict(
            _train_X=data.train_feature,
            _train_Y=data_preparation.map_label(data.train_label, data.seenclasses),
            data_loader=data,
            _nclass=data.nclass,
            _cuda=opt.cuda,
            seedinfo=seed,
            _lr=opt.lr,
            _beta1=opt.beta1,
            _nepoch=opt.nepoch,
            _batch_size=opt.batch_size,
            _embed_dim=opt.embed_dim,
            _num_layers=opt.num_layers,
            opt=opt,
        )

        if opt.source_only_benchmark:
            evaluated_model = sonly.SourceOnly(**common_kwargs)
            method_name = "Ori-Only"
            acc_target, acc_shared = evaluated_model.acc_unseen_zsl, evaluated_model.acc_unseen
        elif opt.dann_benchmark:
            evaluated_model = dann.DANN(**common_kwargs)
            method_name = "DANN"
            acc_target, acc_shared = evaluated_model.acc_unseen_zsl, evaluated_model.acc_unseen
        elif opt.adda_benchmark:
            evaluated_model = adda.ADDA(**common_kwargs)
            method_name = "ADDA"
            acc_target, acc_shared = evaluated_model.acc_unseen_zsl, evaluated_model.acc_unseen
        elif opt.tpds_benchmark:
            evaluated_model = tpds.TPDS(**common_kwargs)
            method_name = "TPDS"
            acc_target, acc_shared = evaluated_model.acc_unseen_zsl, evaluated_model.acc_unseen
        elif opt.g2kd_benchmark:
            evaluated_model = g2kd.G2KD(**common_kwargs)
            method_name = "G2KD"
            acc_target, acc_shared = evaluated_model.acc_unseen_zsl, evaluated_model.acc_unseen
        elif opt.method == "VGSE" or opt.vgse_baseline is not None:
            evaluated_model = vgse.VGSE_CRM(**common_kwargs)
            method_name = "VGSE"
            acc_target, acc_shared = evaluated_model.acc_target, evaluated_model.acc_zst_unseen
        else:
            evaluated_model = dual_align.Joint(
                data.train_feature,
                data_preparation.map_label(data.train_label, data.seenclasses),
                data,
                data.nclass,
                opt.cuda,
                seedinfo=seed,
                _lr=opt.lr,
                _beta1=opt.beta1,
                _nepoch=opt.nepoch,
                _batch_size=opt.batch_size,
                _embed_dim=opt.embed_dim,
                _num_layers=opt.num_layers,
                opt=opt,
            )
            evaluated_model.fit()
            method_name = "Ours" if opt.method == "ours" else opt.method
            acc_target, acc_shared = evaluated_model.acc_target, evaluated_model.acc_zst_unseen

        if opt.cuda and torch.cuda.is_available():
            torch.cuda.synchronize()
        runtime_sec = time.perf_counter() - t0
        model_runtime_seeds.append(runtime_sec)

        task_type = (
            "partial_5to3"
            if opt.partial_da
            else ("open_set_3to5" if opt.category_expansion else "closed_set")
        )

        res = {
            "method": method_name,
            "task_type": task_type,
            "source_dataset": opt.zstfrom,
            "target_dataset": opt.dataset,
            "backbone": opt.image_embedding,
            "llm": opt.llm,
            "class_embedding": opt.class_embedding,
            "seed": seed,
            "acc": f"{acc_target * 100:.1f}",
            "runtime_sec": round(runtime_sec, 4),
        }

        if opt.category_expansion:
            expansion_private_acc = evaluated_model.acc_expansion_private
            open_known_acc = evaluated_model.acc_open_known
            open_unknown_acc = evaluated_model.acc_open_unknown
            open_h = evaluated_model.acc_open_h
            open_overall_acc = evaluated_model.acc_open_overall
            print(
                f"[{method_name}] {opt.zstfrom} -> {opt.dataset} (Open-set): "
                f"Open-4 Acc={open_overall_acc * 100:.2f}%, All-5={acc_target * 100:.2f}%, "
                f"Shared-3={acc_shared * 100:.2f}%, Private-2={expansion_private_acc * 100:.2f}%"
            )
            res.update(
                {
                    "open4_acc": f"{open_overall_acc * 100:.1f}",
                    "all5_acc": f"{acc_target * 100:.1f}",
                    "shared3_acc": f"{acc_shared * 100:.1f}",
                    "private2_acc": f"{expansion_private_acc * 100:.1f}",
                    "known_oa": f"{open_known_acc * 100:.1f}",
                    "unknown_acc": f"{open_unknown_acc * 100:.1f}",
                    "open_h": f"{open_h * 100:.1f}",
                }
            )
            expansion_private_seeds.append(expansion_private_acc)
            open_known_seeds.append(open_known_acc)
            open_unknown_seeds.append(open_unknown_acc)
            open_h_seeds.append(open_h)
            open_overall_seeds.append(open_overall_acc)
        else:
            print(
                f"[{method_name}] {opt.zstfrom} -> {opt.dataset} ({task_type}): "
                f"Acc={acc_target * 100:.2f}% ({runtime_sec:.2f}s)"
            )

        save_dir = os.path.dirname(opt.save_path)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        if os.path.exists(opt.save_path):
            df = pd.concat([pd.read_csv(opt.save_path), pd.DataFrame([res])], ignore_index=True)
        else:
            df = pd.DataFrame([res])
        df.to_csv(opt.save_path, index=False)

        target_acc_seeds.append(acc_target)
        shared_acc_seeds.append(acc_shared)

    acc_std, acc_mean = torch.std_mean(torch.stack(target_acc_seeds), dim=0, unbiased=False)
    avg_res = {
        "method": method_name,
        "task_type": task_type,
        "source_dataset": opt.zstfrom,
        "target_dataset": opt.dataset,
        "backbone": opt.image_embedding,
        "llm": opt.llm,
        "class_embedding": opt.class_embedding,
        "seeds": " ".join(str(s) for s in seedlist),
        "acc": f"{acc_mean * 100:.1f}±{acc_std * 100:.1f}",
        "runtime_sec_mean": round(float(np.mean(model_runtime_seeds)), 4),
    }

    if opt.category_expansion:
        _, shared_mean = torch.std_mean(torch.stack(shared_acc_seeds), dim=0, unbiased=False)
        shared_std = torch.std(torch.stack(shared_acc_seeds), dim=0, unbiased=False)
        priv_std, priv_mean = torch.std_mean(torch.stack(expansion_private_seeds), dim=0, unbiased=False)
        open_std, open_mean = torch.std_mean(torch.stack(open_overall_seeds), dim=0, unbiased=False)
        avg_res.update(
            {
                "open4_acc": f"{open_mean * 100:.1f}±{open_std * 100:.1f}",
                "all5_acc": f"{acc_mean * 100:.1f}±{acc_std * 100:.1f}",
                "shared3_acc": f"{shared_mean * 100:.1f}±{shared_std * 100:.1f}",
                "private2_acc": f"{priv_mean * 100:.1f}±{priv_std * 100:.1f}",
            }
        )

    avg_save_dir = os.path.dirname(opt.avg_save_path)
    if avg_save_dir:
        os.makedirs(avg_save_dir, exist_ok=True)
    if os.path.exists(opt.avg_save_path):
        df_avg = pd.concat([pd.read_csv(opt.avg_save_path), pd.DataFrame([avg_res])], ignore_index=True)
    else:
        df_avg = pd.DataFrame([avg_res])
    df_avg.to_csv(opt.avg_save_path, index=False)

    end_time = datetime.datetime.now()
    print(f"Summary [{method_name}] {opt.zstfrom} -> {opt.dataset}: {avg_res['acc']}%")
    print(f"Total runtime: {(end_time - start_time).total_seconds():.2f}s")


if __name__ == "__main__":
    main()
