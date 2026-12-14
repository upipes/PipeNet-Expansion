import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import trange

import utility.data_preparation as data_preparation
import utility.model_bases as model
from baselines.wDAEGNN.low_shot_learning.architectures.classifiers.weights_denoising_autoencoder import (
    WeightsDAE,
)
from regressor import REGRESSOR


class Joint(REGRESSOR):
    def __init__(
        self,
        _train_X,
        _train_Y,
        data_loader,
        _nclass,
        _cuda,
        seedinfo,
        train_base=False,
        _lr=0.001,
        _beta1=0.9,
        _nepoch=100,
        _batch_size=16,
        _embed_dim=1000,
        _num_layers=2,
        opt=None,
    ):
        super().__init__(
            _train_X,
            _train_Y,
            data_loader,
            _nclass,
            _cuda,
            seedinfo,
            train_base,
            _lr,
            _beta1,
            _nepoch,
            _batch_size,
            _embed_dim,
            _num_layers,
            opt,
        )
        self.opt = opt
        self.seedinfo = seedinfo
        self.lr = _lr
        self.beta1 = _beta1
        self.nepoch = _nepoch
        self.batch_size = _batch_size
        self.embed_dim = _embed_dim
        self.num_layers = _num_layers
        self.nclass = _nclass
        self.cuda = _cuda

        self.test_seen_feature = data_loader.test_seen_feature
        self.test_seen_label = data_loader.test_seen_label
        self.test_unseen_feature = data_loader.test_unseen_feature
        self.test_unseen_label = data_loader.test_unseen_label

        self.seenclasses = data_loader.seenclasses
        self.unseenclasses = data_loader.unseenclasses
        self.attribute_new = data_loader.attribute_f

        if self.cuda:
            self.target_weights = self.target_weights.cuda()

        self.use_isr_cta = self.opt.method == "ours"
        self.use_daegnn = getattr(self.opt, "daegnn", False) or self.opt.method == "wDAE"
        self.use_subspace_proj = getattr(self.opt, "subspace_proj", False) or self.opt.method == "SubReg"
        self.use_single_ae = (
            getattr(self.opt, "single_autoencoder_baseline", False)
            or self.use_daegnn
            or self.use_subspace_proj
        )
        # Keep opt.single_autoencoder_baseline in sync for REGRESSOR.pred_weights_and_val
        self.opt.single_autoencoder_baseline = self.use_single_ae

        if self.use_subspace_proj:
            base_weights_mat = torch.cat(
                (self.model.fc.weight.data, self.model.fc.bias.data.unsqueeze(1)), 1
            )
            tr_base = torch.transpose(base_weights_mat, 0, 1)
            self.Q, self.R = torch.linalg.qr(tr_base, mode="reduced")
            if self.cuda:
                self.Q = self.Q.cuda()
                self.R = self.R.cuda()

        if self.use_isr_cta:
            self.AE_attribute = None
            self.AE_weight = None
            self.model = model.ISRCTAModel(
                wordemb_dim=self.opt.wordemb_dim,
                weight_dim=self.target_weights.size(1),
                isr_dim=256,
                latent_dim=512,
                num_iters=3,
            )
        else:
            # Knowledge-guided baselines: ICIS (dual-AE), SubReg (single-AE + QR subspace), wDAE (single-AE + GNN)
            placeholder_weights = torch.zeros(len(self.unseenclasses), self.target_weights.size(1))
            if self.cuda:
                placeholder_weights = placeholder_weights.cuda()

            seen_dataset = data_preparation.GenericDataset(
                opt,
                _input=self.attribute_new[self.seenclasses],
                _target=self.target_weights,
                cuda=self.cuda,
            )
            if self.use_single_ae:
                dataset = seen_dataset
            elif getattr(self.opt, "include_unseen", True):
                dataset = data_preparation.GenericDataset(
                    opt,
                    _input=torch.cat(
                        (self.attribute_new[self.seenclasses], self.attribute_new[self.unseenclasses])
                    ),
                    _target=torch.cat((self.target_weights, placeholder_weights), dim=0),
                    cuda=self.cuda,
                )
            else:
                dataset = seen_dataset
            self.loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

            if self.use_single_ae:
                self.AE_attribute = None
                self.AE_weight = None
                self.model = model.AUTOENCODER(
                    self.opt,
                    input_dim=self.attribute_new.size(1),
                    embed_dim=self.embed_dim,
                    output_dim=self.target_weights.size(1),
                    num_layers=self.num_layers,
                )
                self.model.apply(data_preparation.weights_init)
            else:
                self.AE_attribute = model.AUTOENCODER(
                    self.opt,
                    input_dim=self.attribute_new.size(1),
                    embed_dim=self.embed_dim,
                    num_layers=self.num_layers,
                )
                self.AE_weight = model.AUTOENCODER(
                    self.opt,
                    input_dim=self.target_weights.size(1),
                    embed_dim=self.embed_dim,
                    num_layers=self.num_layers,
                )
                self.AE_attribute.apply(data_preparation.weights_init)
                self.AE_weight.apply(data_preparation.weights_init)
                self.model = model.JOINT_AUTOENCODER(
                    self.opt, autoencoder1=self.AE_attribute, autoencoder2=self.AE_weight
                )
                self.model.apply(data_preparation.weights_init)

        if getattr(opt, "cos_sim_loss", True):
            self.criterion = data_preparation.cos_sim_loss(reduction="none")
        else:
            self.criterion = nn.MSELoss(reduction="none")

        self.dae = None
        if self.use_daegnn:
            dae_num_features = self.target_weights.size(1)
            self.dae_meta_batch_size = min(4, len(self.seenclasses))
            self.dae_loader = DataLoader(dataset, batch_size=len(self.seenclasses), shuffle=False)
            self.dae = WeightsDAE(
                {
                    "gaussian_noise": 0.08,
                    "comp_reconstruction_loss": True,
                    "targets_as_input": False,
                    "dae_type": "RelationNetBasedGNN",
                    "num_layers": 2,
                    "num_features_input": dae_num_features,
                    "num_features_output": 2 * dae_num_features,
                    "num_features_hidden": 3 * dae_num_features,
                    "update_dropout": 0.7,
                    "nun_features_msg": 3 * dae_num_features,
                    "aggregation_dropout": 0.7,
                    "topK_neighbors": min(10, len(self.seenclasses)),
                    "temperature": 5.0,
                    "learn_temperature": False,
                }
            )
            self.dae_optimizer = optim.Adam(
                self.dae.parameters(), lr=_lr, betas=(_beta1, 0.999), weight_decay=0.0
            )

        if self.cuda:
            if self.AE_attribute is not None:
                self.AE_attribute.cuda()
            if self.AE_weight is not None:
                self.AE_weight.cuda()
            self.model.cuda()
            self.criterion.cuda()
            if self.dae is not None:
                self.dae.cuda()

        self.unseen_model = model.LINEAR(self.test_seen_feature.size(1), len(self.unseenclasses))
        self.ext_model = model.LINEAR(
            self.test_seen_feature.size(1), len(self.seenclasses) + len(self.unseenclasses)
        )
        self.ext_model.fc.weight.data[: len(self.seenclasses), :] = self.target_weights[:, :-1]
        self.ext_model.fc.bias.data[: len(self.seenclasses)] = self.target_weights[:, -1]

        if self.cuda:
            self.ext_model.cuda()
            self.unseen_model.cuda()

        if self.use_isr_cta:
            self.weight_optimizer = optim.Adam(self.model.parameters(), lr=1e-3, weight_decay=1e-4)
        else:
            self.weight_optimizer = optim.Adam(
                self.model.parameters(), lr=_lr, betas=(_beta1, 0.999), weight_decay=0.0
            )

    def _load_module3_intervention(self, N, device):
        """Load Module-3 verified single-view intervention embeddings and confusable pairs."""
        src = self.opt.zstfrom
        tgt = self.opt.dataset
        llm = self.opt.llm
        emb_backend = self.opt.class_embedding
        int_path = f"{self.opt.rootpath}/embeddings/{emb_backend}/{src}_to_{tgt}_{llm}_{emb_backend}_intervention.npy"
        m3_json_path = f"{self.opt.rootpath}/LLM_query/cot_physics/{llm}/module3/{src}_to_{tgt}.json"

        if os.path.exists(int_path):
            N_tilde = torch.from_numpy(np.load(int_path, allow_pickle=True)).float().to(device)
            N_tilde = F.normalize(N_tilde, dim=-1)
            if os.path.exists(m3_json_path):
                with open(m3_json_path, "r", encoding="utf-8") as f:
                    m3_meta = json.load(f)
                tgt_classes = m3_meta["target_classes"]
                confusable = torch.tensor(
                    [tgt_classes.index(it["paired_class"]) for it in m3_meta["interventions"]],
                    dtype=torch.long,
                    device=device,
                )
                return N_tilde, confusable
            _, confusable = model.build_intervention_knowledge(N)
            return N_tilde, confusable

        return model.build_intervention_knowledge(N)

    def _fit_isr_cta(self):
        """Train Iterative State Refinement (ISR) and Causal Transformation Alignment (CTA)
        without accessing any new-area B-scan samples."""
        device = next(self.model.parameters()).device
        Co = len(self.seenclasses)
        Cn = len(self.unseenclasses)
        wordemb_dim = self.opt.wordemb_dim

        att_seen_flat = self.attribute_new[self.seenclasses].to(device)
        att_unseen_flat = self.attribute_new[self.unseenclasses].to(device)
        O = F.normalize(att_seen_flat.view(Co, -1, wordemb_dim), dim=-1)
        N = F.normalize(att_unseen_flat.view(Cn, -1, wordemb_dim), dim=-1)
        N_tilde, confusable = self._load_module3_intervention(N, device)

        is_partial = bool(getattr(self.opt, "partial_da", False))
        is_open = bool(getattr(self.opt, "category_expansion", False))
        if is_partial:
            sh_src = self.partial_source_class_indices.tolist()
            sh_tgt = list(range(Cn))
            priv_tgt = []
        elif is_open:
            sh_src = list(range(Co))
            sh_tgt = self.expansion_shared_target_indices.tolist()
            priv_tgt = self.expansion_private_target_indices.tolist()
        else:
            sh_src = list(range(Co))
            sh_tgt = list(range(Cn))
            priv_tgt = []

        X_s = self.train_X.to(device).float()
        y_s = self.train_Y.to(device).long()
        W_o = self.target_weights.to(device).detach()
        Xs_aug = torch.cat([X_s, torch.ones(X_s.size(0), 1, device=device, dtype=X_s.dtype)], dim=1)

        with torch.no_grad():
            T_phys, T_int, G_phys, w_cv, d_int, cert = model.compute_isr_physics_transport(
                O,
                N,
                N_tilde,
                sh_src,
                sh_tgt,
                confusable=confusable,
                is_partial=is_partial,
                is_open=is_open,
            )
            Y_s_oh = F.one_hot(y_s, Co).float()
            if not is_open:
                Y_s_phys = Y_s_oh @ T_phys.T
                conf_loc = confusable
                d_int_loc = d_int
                cert_mean = float(cert.mean().item())
            else:
                T_sh = T_phys[sh_tgt]
                T_sh = T_sh / T_sh.sum(dim=-1, keepdim=True).clamp(min=1e-8)
                Y_s_phys = Y_s_oh @ T_sh.T
                sh_map = {ti: li for li, ti in enumerate(sh_tgt)}
                conf_loc = torch.tensor(
                    [sh_map.get(int(confusable[ti].item()), -1) for ti in sh_tgt],
                    dtype=torch.long,
                    device=device,
                )
                d_int_loc = d_int[sh_tgt]
                cert_mean = float(cert[sh_tgt].mean().item())

            is_relu_feat = bool((X_s < -1e-4).float().mean().item() < 0.05)
            if is_relu_feat:
                Xs_u = F.normalize(X_s.clamp(min=0).sqrt(), dim=-1)
            else:
                Xs_u = F.normalize(X_s, dim=-1)
            s_rel = Y_s_phys.sum(dim=1).clamp(min=1e-6)
            ms_u = (Xs_u * s_rel.unsqueeze(1)).sum(dim=0, keepdim=True) / s_rel.sum().clamp(min=1e-6)

        def cos_dist(a, b):
            return (1.0 - F.cosine_similarity(a, b, dim=-1)).mean()

        self.model.train()
        num_epochs = max(1, min(int(self.nepoch), 100))
        for _ in trange(num_epochs):
            self.weight_optimizer.zero_grad()
            out = self.model(O, N, N_tilde, W_o, sh_src, sh_tgt, T_phys=T_phys, T_int=T_int, w_cv=w_cv)
            W_o_hat, W_n, W_nt = out["W_o_hat"], out["W_n"], out["W_nt"]

            L_rec = cos_dist(out["Z_rec"], out["Z"]) + cos_dist(out["W_o_rec"], W_o)
            L_align = cos_dist(W_o_hat, W_o) + cos_dist(out["O_from_W"], out["O_p"])
            L_sep = model.intervention_hinge_separation(W_n, W_nt, confusable, d_int, margin=0.15)
            L_src = F.cross_entropy(Xs_aug @ W_o_hat.T, y_s)

            loss = L_rec + L_align + 0.30 * L_sep + 0.5 * L_src
            loss.backward()
            self.weight_optimizer.step()

        self.model.eval()
        with torch.no_grad():
            out = self.model(O, N, N_tilde, W_o, sh_src, sh_tgt, T_phys=T_phys, T_int=T_int, w_cv=w_cv)
            W_n_init = out["W_n"].detach()
            W_nt_ref = out["W_nt"].detach()
            self.model.cache_synthesized_weights(att_unseen_flat, W_n_init)

        self._tta_context = {
            "Xs_u": Xs_u.detach(),
            "Y_s_phys": Y_s_phys.detach(),
            "s_rel": s_rel.detach(),
            "ms_u": ms_u.detach(),
            "W_n_init": W_n_init,
            "W_nt_ref": W_nt_ref,
            "G_phys": G_phys.detach(),
            "confusable": confusable.detach(),
            "conf_loc": conf_loc.detach(),
            "d_int": d_int.detach(),
            "d_int_loc": d_int_loc.detach(),
            "cert_mean": cert_mean,
            "sh_tgt": sh_tgt,
            "priv_tgt": priv_tgt,
            "Cn": Cn,
            "is_partial": is_partial,
            "is_open": is_open,
            "is_relu_feat": is_relu_feat,
        }

        acc_target, acc_zst_unseen = self.pred_weights_and_val(weight_model=self.model)
        self.acc_target, self.acc_zst_unseen = acc_target, acc_zst_unseen

    def _run_test_time_adaptation(self):
        """Unsupervised calibration on unlabeled field inspection scans under learned weight
        and intervention separation constraints."""
        ctx = getattr(self, "_tta_context", None)
        if ctx is None:
            return

        device = self.unseen_model.fc.weight.device
        X_t = self.test_unseen_feature.to(device).float()
        Nt = X_t.size(0)
        Xt_aug = torch.cat([X_t, torch.ones(Nt, 1, device=device, dtype=X_t.dtype)], dim=1)

        Xs_u = ctx["Xs_u"].to(device)
        Y_s_phys = ctx["Y_s_phys"].to(device)
        s_rel = ctx["s_rel"].to(device)
        ms_u = ctx["ms_u"].to(device)
        W_n0 = ctx["W_n_init"].to(device)
        W_nt_ref = ctx["W_nt_ref"].to(device)
        G_phys = ctx["G_phys"].to(device)
        confusable = ctx["confusable"].to(device)
        conf_loc = ctx["conf_loc"].to(device)
        d_int = ctx["d_int"].to(device)
        d_int_loc = ctx["d_int_loc"].to(device)
        cert_mean = float(ctx["cert_mean"])
        sh_tgt = ctx["sh_tgt"]
        priv_tgt = ctx["priv_tgt"]
        Cn = ctx["Cn"]
        is_partial = ctx["is_partial"]
        is_open = ctx["is_open"]
        is_relu_feat = ctx.get("is_relu_feat", True)
        is_resnet50 = "resnet50" in str(getattr(self.opt, "image_embedding", "")).lower()

        with torch.no_grad():
            Z_cta = Xt_aug @ W_n0.T
            Z_cta = (Z_cta - Z_cta.mean(dim=0, keepdim=True)) / Z_cta.std().clamp(min=1e-6)
            p_cta0 = F.softmax(Z_cta * 2.5, dim=-1)

            if is_relu_feat:
                Xt_u = F.normalize(X_t.clamp(min=0).sqrt(), dim=-1)
            else:
                Xt_u = F.normalize(X_t, dim=-1)
            known_w = None
            open_q = 0.38 if is_resnet50 else 0.42
            if is_open:
                k_s0 = min(5, max(1, Xs_u.size(0)))
                k_t0 = min(12, max(1, Nt - 1))
                if is_resnet50:
                    s0 = (Xt_u @ Xs_u.T).topk(k_s0, dim=-1).values.mean(-1)
                    sim_tt = Xt_u @ Xt_u.T
                else:
                    mt_u0 = Xt_u.mean(0, keepdim=True)
                    Xs_c0 = F.normalize(Xs_u - ms_u, dim=-1)
                    Xt_c0 = F.normalize(Xt_u - mt_u0, dim=-1)
                    s0 = (Xt_c0 @ Xs_c0.T).topk(k_s0, dim=-1).values.mean(-1)
                    sim_tt = Xt_c0 @ Xt_c0.T
                s0 = (s0 - s0.mean()) / (s0.std() + 1e-6)
                sim_tt.fill_diagonal_(-1e9)
                kv0, ki0 = sim_tt.topk(k_t0, dim=-1)
                kw0 = F.softmax(kv0 / 0.08, dim=-1)
                for _ in range(3):
                    s0 = 0.35 * s0 + 0.65 * (s0[ki0] * kw0).sum(-1)
                th0 = torch.quantile(s0, open_q)
                known_w = torch.sigmoid((s0 - th0) * 6.0)
                wn = known_w / known_w.sum().clamp(min=1e-6)
                mt_u = (Xt_u * wn.unsqueeze(1)).sum(0, keepdim=True)
            else:
                mt_u = Xt_u.mean(0, keepdim=True)

            Xs_v1 = F.normalize(Xs_u - ms_u, dim=-1)
            Xt_v1 = F.normalize(Xt_u - mt_u, dim=-1)
            Xs_v2, Xt_v2 = model.coral_transform(
                Xs_u,
                Xt_u,
                ms_u,
                mt_u,
                alpha=0.25,
                wt=known_w,
                ws=(s_rel if is_partial else None),
            )

            p_cta_in = (
                p_cta0[:, sh_tgt] / p_cta0[:, sh_tgt].sum(dim=-1, keepdim=True).clamp(min=1e-6)
                if is_open
                else p_cta0
            )
            eta_cta = 0.05 if is_partial else 0.25
            p1, W1 = model.physics_guided_manifold_adapt(
                Xs_v1,
                Y_s_phys,
                Xt_v1,
                cert_mean=cert_mean,
                conf_local=conf_loc,
                d_int=d_int_loc,
                is_open=is_open,
                is_partial=is_partial,
                known_w=known_w,
                p_cta0=p_cta_in,
                eta_cta=eta_cta,
            )
            p2, W2 = model.physics_guided_manifold_adapt(
                Xs_v2,
                Y_s_phys,
                Xt_v2,
                cert_mean=cert_mean,
                conf_local=conf_loc,
                d_int=d_int_loc,
                is_open=is_open,
                is_partial=is_partial,
                known_w=known_w,
                p_cta0=p_cta_in,
                eta_cta=eta_cta,
            )
            p_tta = 0.50 * p1 + 0.50 * p2

            if not is_open:
                q_tta = p_tta
            else:
                if is_resnet50:
                    score_k, _ = model.open_knownness_rich(
                        Xs_u, Xt_u, Xs_v1, Xt_v1, W1, Xs_v2, Xt_v2, W2
                    )
                else:
                    def _zn(v):
                        return (v - v.mean()) / (v.std() + 1e-6)

                    k_s = min(5, max(1, Xs_u.size(0)))
                    k_t = min(12, max(1, Nt - 1))
                    s_coral = _zn((Xt_v2 @ Xs_v2.T).topk(k_s, dim=-1).values.mean(-1))
                    sp2 = F.normalize(
                        (Y_s_phys.T @ Xs_v2) / Y_s_phys.sum(0, keepdim=True).T.clamp(min=1e-5),
                        dim=-1,
                    )
                    s_proto = _zn((Xt_v2 @ sp2.T).max(-1).values)
                    ent_p = -(p_tta * p_tta.clamp(min=1e-7).log()).sum(-1)
                    s_ent = _zn(-ent_p)
                    s_ml = _zn((Xt_v1 @ W1).max(-1).values + (Xt_v2 @ W2).max(-1).values)
                    Q1, _ = torch.linalg.qr(W1)
                    Q2, _ = torch.linalg.qr(W2)
                    fs_d = F.normalize(
                        torch.cat([F.normalize(Xs_v1 @ Q1, dim=-1), F.normalize(Xs_v2 @ Q2, dim=-1)], dim=-1),
                        dim=-1,
                    )
                    ft_d = F.normalize(
                        torch.cat([F.normalize(Xt_v1 @ Q1, dim=-1), F.normalize(Xt_v2 @ Q2, dim=-1)], dim=-1),
                        dim=-1,
                    )
                    s_sub = _zn((ft_d @ fs_d.T).topk(k_s, dim=-1).values.mean(-1))
                    score_k = 0.25 * s_ent + 0.20 * s_ml + 0.20 * s_proto + 0.20 * s_coral + 0.15 * s_sub
                    emb = F.normalize(torch.cat([Xt_v2, ft_d], dim=-1), dim=-1)
                    sim_tt = emb @ emb.T
                    sim_tt.fill_diagonal_(-1e9)
                    kv, ki = sim_tt.topk(k_t, dim=-1)
                    kw = F.softmax(kv / 0.08, dim=-1)
                    for _ in range(3):
                        score_k = 0.35 * score_k + 0.65 * (score_k[ki] * kw).sum(-1)

                p_known_phys = p_cta0[:, sh_tgt].sum(dim=-1)
                s_phys = (p_known_phys - p_known_phys.mean()) / (p_known_phys.std() + 1e-6)
                score_k = 0.70 * score_k + 0.30 * s_phys
                th = torch.quantile(score_k, open_q)
                w_is_known = torch.sigmoid((score_k - th) / (score_k.std() * 0.15 + 1e-6)).unsqueeze(1)
                p_priv = p_cta0[:, priv_tgt] / p_cta0[:, priv_tgt].sum(dim=-1, keepdim=True).clamp(min=1e-6)
                q_tta = torch.zeros(Nt, Cn, device=device)
                q_tta[:, sh_tgt] = w_is_known * p_tta
                q_tta[:, priv_tgt] = (1.0 - w_is_known) * p_priv

        W_init = torch.cat(
            [self.unseen_model.fc.weight.data, self.unseen_model.fc.bias.data.unsqueeze(1)], dim=1
        ).detach()
        if is_resnet50:
            x_scale = 1.0
            Xt_fit = Xt_aug
            W_start = W_init.clone()
        else:
            x_scale = float(X_t.norm(dim=-1).mean().clamp(min=1e-4).item()) / 15.0
            Xt_fit = torch.cat([X_t / x_scale, torch.ones(Nt, 1, device=device, dtype=X_t.dtype)], dim=1)
            W_start = W_init.clone()
            W_start[:, :-1] = W_start[:, :-1] * x_scale

        W_tta = nn.Parameter(W_start)
        W_anc_ref = W_start.detach()
        opt_tta = optim.Adam([W_tta], lr=1e-2, weight_decay=1e-4)
        for _ in range(100):
            opt_tta.zero_grad()
            logits = Xt_fit @ W_tta.T
            L_cal = -(q_tta * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
            L_anc = (1.0 - F.cosine_similarity(W_tta, W_anc_ref, dim=-1)).mean()
            W_norm = F.normalize(W_tta, dim=-1)
            L_topo = F.mse_loss(W_norm @ W_norm.T, G_phys)
            L_sep = model.intervention_hinge_separation(W_tta, W_nt_ref, confusable, d_int, margin=0.15)
            (L_cal + 0.20 * L_anc + 0.20 * L_sep + (0.0 if is_open else 0.05 * L_topo)).backward()
            opt_tta.step()

        with torch.no_grad():
            self.unseen_model.fc.weight.data.copy_(W_tta.data[:, :-1] / x_scale)
            self.unseen_model.fc.bias.data.copy_(W_tta.data[:, -1])
            self.ext_model.fc.weight.data[len(self.seenclasses) :, :].copy_(W_tta.data[:, :-1] / x_scale)
            self.ext_model.fc.bias.data[len(self.seenclasses) :].copy_(W_tta.data[:, -1])

    def val_zst(self):
        if getattr(self, "use_isr_cta", False):
            self._run_test_time_adaptation()
        return super().val_zst()

    def fit(self):
        if self.use_isr_cta:
            self._fit_isr_cta()
            return

        # Knowledge-guided baseline training loop (ICIS / SubReg / wDAE stage 1)
        counter = 0
        breaking = False
        epoch_losses = []
        acc_target, acc_zst_unseen = 0.0, 0.0

        for epoch in trange(self.nepoch):
            epoch_loss = 0.0
            for batch in self.loader:
                mask = torch.where(torch.sum(torch.abs(batch[1]), dim=-1) > 0.0, 1.0, 0.0)[:, None]
                if self.cuda:
                    mask = mask.cuda()
                mask_sum = torch.clamp(mask.sum(), min=1.0)

                self.model.zero_grad()
                if self.use_single_ae:
                    att, weights = batch
                    output = self.model(att)
                    loss = self.criterion(output, weights).mean()
                    if self.use_subspace_proj:
                        mut = output @ self.Q
                        mutnorm = mut / torch.norm(self.Q.T, dim=1).unsqueeze(0)
                        proj_weights = (mutnorm @ self.Q.T).squeeze()
                        subspace_proj_loss = 0.001 * torch.norm(output - proj_weights, dim=-1).mean()
                        loss = loss + subspace_proj_loss
                else:
                    att_from_att, att_from_weight, weight_from_weight, weight_from_att, _, _ = self.model(batch)

                    att_from_att_loss = self.criterion(att_from_att, batch[0]).mean()
                    att_from_weight_loss = (self.criterion(att_from_weight, batch[0]) * mask).sum(0).mean() / mask_sum
                    weight_from_weight_loss = (self.criterion(weight_from_weight, batch[1]) * mask).sum(0).mean() / mask_sum
                    weight_from_att_loss = (self.criterion(weight_from_att, batch[1]) * mask).sum(0).mean() / mask_sum

                    loss = att_from_att_loss + att_from_weight_loss + weight_from_weight_loss + weight_from_att_loss

                epoch_loss += loss.detach()
                loss.backward()
                self.weight_optimizer.step()

            epoch_loss /= len(self.loader)
            epoch_losses.append(epoch_loss)

            if getattr(self.opt, "early_stopping_slope", False) and epoch > 20:
                threshold = 2e-3 if getattr(self.opt, "cos_sim_loss", True) else 2e-6
                slope = -(
                    torch.mean(torch.stack(epoch_losses)[-10:])
                    - torch.mean(torch.stack(epoch_losses)[-20:-10])
                ) / 10.0
                if 0 < slope < threshold:
                    counter += 1
                    if counter == 5:
                        breaking = True
                else:
                    counter = 0

            if ((not getattr(self.opt, "strict_eval", True)) or (epoch + 1 == self.nepoch) or breaking) and not self.use_daegnn:
                self.model.eval()
                acc_target, acc_zst_unseen = self.pred_weights_and_val(weight_model=self.model)
                self.model.train()

            if breaking:
                print("Stopping early (slope criterion)")
                break

        # wDAE-GNN stage 2: denoising autoencoder over classifier weights
        if self.use_daegnn:
            print("Starting training of wDAE-GNN")
            comp_loss = nn.MSELoss(reduction="none")
            counter = 0
            breaking = False
            epoch_losses = []
            for epoch in trange(self.nepoch):
                epoch_loss = 0.0
                for batch in self.dae_loader:
                    self.model.zero_grad()
                    self.dae.zero_grad()
                    att, weights = batch
                    if self.use_single_ae:
                        output = self.model(att).detach()
                    else:
                        _, _, _, output, _, _ = self.model(batch)
                        output = output.detach()
                    perm = torch.randperm(weights.size(0))
                    weights_input = weights.unsqueeze(0).repeat(self.dae_meta_batch_size, 1, 1)
                    num_idxs = max(1, weights.size(0) // self.dae_meta_batch_size)
                    for i in range(self.dae_meta_batch_size):
                        idx = perm[i * num_idxs : (i + 1) * num_idxs]
                        if len(idx) > 0:
                            weights_input[i][idx] = output[idx]

                    recon = self.dae(weights_input)
                    loss = comp_loss(recon, weights_input).mean()
                    loss.backward()
                    self.dae_optimizer.step()
                    epoch_loss += loss.detach()

                epoch_loss /= len(self.dae_loader)
                epoch_losses.append(epoch_loss)

                if getattr(self.opt, "early_stopping_slope", False) and epoch > 20:
                    threshold = 2e-3 if getattr(self.opt, "cos_sim_loss", True) else 2e-6
                    slope = -(
                        torch.mean(torch.stack(epoch_losses)[-10:])
                        - torch.mean(torch.stack(epoch_losses)[-20:-10])
                    ) / 10.0
                    if slope < threshold:
                        counter += 1
                        if counter == 5:
                            breaking = True
                    else:
                        counter = 0

                if (not getattr(self.opt, "strict_eval", True)) or (epoch + 1 == self.nepoch) or breaking:
                    self.model.eval()
                    self.dae.eval()
                    acc_target, acc_zst_unseen = self.pred_weights_and_val(
                        weight_model=self.model, daegnn=self.dae
                    )
                    self.model.train()
                    self.dae.train()

                if breaking:
                    print("Stopping early (wDAE-GNN slope criterion)")
                    break

        self.acc_target, self.acc_zst_unseen = acc_target, acc_zst_unseen
