import os
import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.data import Dataset


DATASET_CLASS_NAMES = {
    "SD": ("cavity", "crack", "loose", "normal", "pipeline"),
    "Road": ("cavity", "crack", "loose", "normal", "pipeline"),
    "real_world": ("cavity", "crack", "loose", "normal", "pipeline"),
    "open_source": ("cavity", "normal", "pipeline"),
}


def dataset_class_names(dataset):
    if dataset not in DATASET_CLASS_NAMES:
        raise ValueError(
            f"Unknown dataset '{dataset}'. Supported datasets: {sorted(DATASET_CLASS_NAMES)}"
        )
    return DATASET_CLASS_NAMES[dataset]


class cos_sim_loss(nn.MSELoss):
    __constants__ = ["reduction"]

    def __init__(self, dim=1, size_average=None, reduce=None, reduction: str = "mean") -> None:
        super().__init__(size_average, reduce, reduction)
        assert reduction in ["none", None, "mean", "sum"]
        self.reduction = reduction
        self.cos = nn.CosineSimilarity(dim=dim, eps=1e-8)

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        loss = 1.0 - self.cos(input, target)
        if self.reduction in ("none", None):
            return loss.unsqueeze(-1)
        if self.reduction == "mean":
            return loss.mean()
        return loss.sum()


def weights_init(m):
    classname = m.__class__.__name__
    if classname.find("Linear") != -1:
        m.weight.data.normal_(0.0, 0.02)
        m.bias.data.fill_(0)
    elif classname.find("BatchNorm") != -1:
        m.weight.data.normal_(1.0, 0.02)
        m.bias.data.fill_(0)


def map_label(label, classes):
    mapped_label = torch.LongTensor(label.size())
    for i in range(classes.size(0)):
        mapped_label[label == classes[i]] = i
    return mapped_label


class GenericDataset(Dataset):
    def __init__(self, opt, _input, _target, cuda, transform=None):
        assert len(_input) == len(_target)
        self.opt = opt
        self.input = _input
        self.target = _target
        self.transform = transform
        self.cuda = cuda

    def __len__(self):
        return len(self.input)

    def __getitem__(self, idx):
        in_var = self.input[idx]
        target = self.target[idx]
        if self.cuda:
            in_var = in_var.cuda()
            target = target.cuda()
        if self.transform:
            in_var = self.transform(in_var)
        return in_var, target


class DATA_LOADER:
    def __init__(self, opt):
        self.read_matdataset(opt)
        self.index_in_epoch = 0
        self.epochs_completed = 0

    def read_matdataset(self, opt):
        feature_only_transfer_baseline = any(
            getattr(opt, flag, False)
            for flag in (
                "source_only_benchmark",
                "dann_benchmark",
                "adda_benchmark",
                "tpds_benchmark",
                "g2kd_benchmark",
            )
        )

        # Load new-area target features and ground-truth labels (for evaluation only)
        target_mat = sio.loadmat(f"{opt.dataroot}/{opt.dataset}/{opt.image_embedding}.mat")
        target_feature = target_mat["features"]
        target_label = target_mat["labels"].astype(int).squeeze() - 1

        target_class_names = dataset_class_names(opt.dataset)
        source_class_names = dataset_class_names(opt.zstfrom)
        self.source_class_names = source_class_names
        self.target_class_names = target_class_names

        if getattr(opt, "partial_da", False):
            if len(source_class_names) <= len(target_class_names):
                raise ValueError(
                    f"--partial_da requires C_o > C_n; got {opt.zstfrom}={len(source_class_names)}, "
                    f"{opt.dataset}={len(target_class_names)}."
                )
            missing_from_source = [name for name in target_class_names if name not in source_class_names]
            if missing_from_source:
                raise ValueError(f"Target classes missing from source: {missing_from_source}")
            source_name_to_index = {name: idx for idx, name in enumerate(source_class_names)}
            self.partial_source_class_indices = torch.tensor(
                [source_name_to_index[name] for name in target_class_names],
                dtype=torch.long,
            )
            self.partial_target_local_classes = torch.arange(len(target_class_names), dtype=torch.long)

        elif getattr(opt, "category_expansion", False):
            if len(source_class_names) >= len(target_class_names):
                raise ValueError(
                    f"--category_expansion requires C_o < C_n; got {opt.zstfrom}={len(source_class_names)}, "
                    f"{opt.dataset}={len(target_class_names)}."
                )
            missing_from_target = [name for name in source_class_names if name not in target_class_names]
            if missing_from_target:
                raise ValueError(f"Source classes missing from target: {missing_from_target}")
            target_name_to_index = {name: idx for idx, name in enumerate(target_class_names)}
            self.expansion_source_to_target_indices = torch.tensor(
                [target_name_to_index[name] for name in source_class_names],
                dtype=torch.long,
            )
            self.expansion_shared_target_indices = self.expansion_source_to_target_indices.clone()
            self.expansion_private_target_indices = torch.tensor(
                [idx for idx, name in enumerate(target_class_names) if name not in source_class_names],
                dtype=torch.long,
            )

        # Load physics-informed knowledge embeddings (O and N)
        if feature_only_transfer_baseline:
            self.attribute = None
        else:
            emb_dir = f"{opt.rootpath}/embeddings/{opt.class_embedding}"
            is_prior_baseline = getattr(opt, "method", "ours") in ("ICIS", "wDAE", "SubReg", "VGSE")
            src_default = f"{emb_dir}/{opt.zstfrom}_{opt.llm}_{opt.class_embedding}.npy"
            tgt_default = f"{emb_dir}/{opt.dataset}_{opt.llm}_{opt.class_embedding}.npy"
            src_baseline = f"{emb_dir}/baseline_{opt.zstfrom}_{opt.llm}_{opt.class_embedding}.npy"
            tgt_baseline = f"{emb_dir}/baseline_{opt.dataset}_{opt.llm}_{opt.class_embedding}.npy"
            src_emb_path = src_baseline if (is_prior_baseline and os.path.exists(src_baseline)) else src_default
            tgt_emb_path = tgt_baseline if (is_prior_baseline and os.path.exists(tgt_baseline)) else tgt_default
            attr_src = torch.from_numpy(np.load(src_emb_path, allow_pickle=True)).float()
            attr_tgt = torch.from_numpy(np.load(tgt_emb_path, allow_pickle=True)).float()
            opt.wordemb_dim = attr_src.shape[-1]
            attr_src = attr_src / attr_src.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            attr_tgt = attr_tgt / attr_tgt.norm(dim=-1, keepdim=True).clamp(min=1e-8)

            if is_prior_baseline:
                # Prior-knowledge baselines use global class embeddings (view 0)
                self.attribute = torch.cat([attr_src[:, 0, :], attr_tgt[:, 0, :]], dim=0)
            else:
                # Ours uses multi-view representations across all diagnostic views
                attr_all = torch.cat([attr_src, attr_tgt], dim=0)
                self.attribute = attr_all.reshape(attr_all.shape[0], -1)
            self.attribute_f = self.attribute

        self.test_unseen_feature = torch.from_numpy(target_feature).float()
        self.test_unseen_label = torch.from_numpy(target_label).long()

        # Load original-area training and validation features
        source_mat = sio.loadmat(f"{opt.dataroot}/{opt.zstfrom}/{opt.image_embedding}.mat")
        source_feature = source_mat["features"]
        source_label = source_mat["labels"].astype(int).squeeze() - 1

        trainval_loc = torch.arange(len(source_label) - 100)
        test_seen_loc = torch.arange(len(source_label) - 100, len(source_label))
        self.train_feature = torch.from_numpy(source_feature[trainval_loc]).float()
        self.train_label = torch.tensor([source_label[idx] for idx in trainval_loc]).long()
        self.test_seen_feature = torch.from_numpy(source_feature[test_seen_loc]).float()
        self.test_seen_label = torch.tensor([source_label[idx] for idx in test_seen_loc]).long()

        self.seenclasses = torch.from_numpy(np.unique(self.train_label.numpy()))
        self.unseenclasses = torch.from_numpy(np.unique(self.test_unseen_label.numpy()))
        self.unseenclasses = self.unseenclasses + len(self.seenclasses)
        self.seenclasses = torch.arange(len(self.seenclasses))

        self.nclass = len(self.seenclasses) + len(self.unseenclasses)
        if feature_only_transfer_baseline:
            self.attribute_f = torch.zeros((self.nclass, 1), dtype=torch.float32)

        self.ntrain = self.train_feature.size(0)
        self.train_mapped_label = map_label(self.train_label, self.seenclasses)
