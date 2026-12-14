import torch.nn as nn
import torch
import torch.nn.functional as F
import math


class LINEAR(nn.Module):
    def __init__(self, input_dim, nclass, bias=True):
        super(LINEAR, self).__init__()
        self.fc = nn.Linear(input_dim, nclass, bias)

    def forward(self, x):
        return self.fc(x)


class AUTOENCODER(nn.Module):
    def __init__(self, opt, input_dim, embed_dim, output_dim=None, num_layers=2):
        super(AUTOENCODER, self).__init__()
        self.opt = opt
        self.input_dim = input_dim
        self.output_dim = input_dim if output_dim is None else output_dim
        if num_layers == 2:
            self.encoder = nn.Sequential(
                nn.Linear(self.input_dim, embed_dim),
                nn.ReLU(inplace=True),
            )
            self.decoder = nn.Sequential(
                nn.Linear(embed_dim, self.output_dim),
            )
        elif num_layers == 3:
            self.encoder = nn.Sequential(
                nn.Linear(self.input_dim, embed_dim),
                nn.ReLU(inplace=True),
            )
            self.decoder = nn.Sequential(
                nn.Linear(embed_dim, 4096),
                nn.ReLU(inplace=True),
                nn.Linear(4096, self.output_dim),
            )
        else:
            self.encoder = nn.Sequential(
                nn.Linear(self.input_dim, embed_dim),
                nn.ReLU(inplace=True),
                nn.Linear(embed_dim, embed_dim),
                nn.ReLU(inplace=True),
            )
            self.decoder = nn.Sequential(
                nn.Linear(embed_dim, 1000),
                nn.ReLU(inplace=True),
                nn.Linear(1000, self.output_dim),
            )

    def encode(self, x):
        return self.encoder(x)

    def decode(self, x):
        return self.decoder(x)

    def forward(self, x):
        return self.decode(self.encode(x))


class JOINT_AUTOENCODER(nn.Module):
    def __init__(self, opt, autoencoder1, autoencoder2):
        super(JOINT_AUTOENCODER, self).__init__()
        self.ae1 = autoencoder1
        self.ae2 = autoencoder2
        self.opt = opt

    def encode1(self, x):
        return self.ae1.encode(x)

    def encode2(self, x):
        return self.ae2.encode(x)

    def decode1(self, x):
        return self.ae1.decode(x)

    def decode2(self, x):
        return self.ae2.decode(x)

    def forward(self, x):
        att_in, weight_in = x
        latent_att = self.encode1(att_in)
        latent_weight = self.encode2(weight_in)
        att_from_att = self.decode1(latent_att)
        att_from_weight = self.decode1(latent_weight)
        weight_from_weight = self.decode2(latent_weight)
        weight_from_att = self.decode2(latent_att)
        return att_from_att, att_from_weight, weight_from_weight, weight_from_att, latent_att, latent_weight

    def predict(self, x):
        return self.decode2(self.encode1(x))


def build_intervention_knowledge(N):
    """Construct domain-aware intervention knowledge N_tilde by pairing each class
    with its most semantically confusable target class across alternating views."""
    N_c = F.normalize(N - N.mean(dim=0, keepdim=True), dim=-1)
    cls_mean = F.normalize(N_c.mean(dim=1), dim=-1)
    sim = cls_mean @ cls_mean.T
    sim.fill_diagonal_(-1e9)
    confusable = sim.argmax(dim=-1)
    N_tilde = N.clone()
    if N.size(1) > 1:
        for i in range(N.size(0)):
            j = confusable[i].item()
            N_tilde[i, 1::2, :] = N[j, 1::2, :]
    else:
        for i in range(N.size(0)):
            j = confusable[i].item()
            N_tilde[i] = 0.5 * N[i] + 0.5 * N[j]
    return N_tilde, confusable


def build_knn_graph(X, k=10, tau=0.1):
    """Build target local cosine k-NN graph and symmetric normalized Laplacian."""
    N = X.size(0)
    k_eff = min(k, max(1, N - 1))
    sim = X @ X.T
    sim.fill_diagonal_(-1e9)
    kv, ki = sim.topk(k_eff, dim=-1)
    kw = F.softmax(kv / tau, dim=-1)
    A = torch.zeros(N, N, device=X.device, dtype=X.dtype)
    A.scatter_(1, ki, kw)
    S = 0.5 * (A + A.T)
    d = S.sum(1).clamp(min=1e-6).rsqrt()
    L = torch.eye(N, device=X.device, dtype=X.dtype) - (S * d.unsqueeze(1)) * d.unsqueeze(0)
    return L, ki, kw


def coral_transform(Xs_u, Xt_u, ms_u, mt_u, alpha=0.25, wt=None, ws=None):
    """Shrinkage-regularized CORAL alignment on unit-normalized power features.
    Supports optional physics-relevance source weighting `ws` (for Partial DA) and target weighting `wt` (for Open-Set).
    """
    xs_c = Xs_u - ms_u
    xt_c = Xt_u - mt_u
    if ws is not None:
        wsn = ws / ws.sum().clamp(min=1e-6)
        Cs = (xs_c * wsn.unsqueeze(1)).T @ xs_c
    else:
        Cs = (xs_c.T @ xs_c) / max(1, xs_c.size(0))
    if wt is not None:
        wn = wt / wt.sum().clamp(min=1e-6)
        Ct = (xt_c * wn.unsqueeze(1)).T @ xt_c
    else:
        Ct = (xt_c.T @ xt_c) / max(1, xt_c.size(0))
    D = Xs_u.size(1)
    eye = torch.eye(D, device=Xs_u.device, dtype=Xs_u.dtype)
    Cs_s = (1.0 - alpha) * Cs + alpha * (Cs.trace() / D) * eye
    Ct_s = (1.0 - alpha) * Ct + alpha * (Ct.trace() / D) * eye
    es, Us = torch.linalg.eigh(Cs_s)
    et, Ut = torch.linalg.eigh(Ct_s)
    Cs_inv_sqrt = (Us * es.clamp(min=1e-6).rsqrt()) @ Us.T
    Ct_sqrt = (Ut * et.clamp(min=1e-6).sqrt()) @ Ut.T
    return F.normalize((xs_c @ Cs_inv_sqrt) @ Ct_sqrt, dim=-1), F.normalize(xt_c, dim=-1)


def sinkhorn_barycenter(Xs, ys, Xt, n_sh, eps=0.05, n_iters=40):
    """Balanced entropic Optimal Transport barycentric transport from source to target."""
    Ns, Nt = Xs.size(0), Xt.size(0)
    C = (2.0 - 2.0 * (Xs @ Xt.T)).clamp(min=0.0)
    C = C / (C.mean() + 1e-6)
    cls_cnt = torch.bincount(ys, minlength=n_sh).float().clamp(min=1.0)
    a = (1.0 / cls_cnt)[ys]
    a = a / a.sum().clamp(min=1e-8)
    b = torch.full((Nt,), 1.0 / Nt, device=Xs.device, dtype=Xs.dtype)
    log_K = -C / eps
    u = torch.zeros(Ns, device=Xs.device, dtype=Xs.dtype)
    v = torch.zeros(Nt, device=Xs.device, dtype=Xs.dtype)
    log_a = a.clamp(min=1e-12).log()
    log_b = b.clamp(min=1e-12).log()
    for _ in range(n_iters):
        u = log_a - torch.logsumexp(log_K + v.unsqueeze(0), dim=1)
        v = log_b - torch.logsumexp(log_K + u.unsqueeze(1), dim=0)
    T = torch.exp(log_K + u.unsqueeze(1) + v.unsqueeze(0))
    Xs_bar = F.normalize((T / T.sum(1, keepdim=True).clamp(min=1e-12)) @ Xt, dim=-1)
    return Xs_bar, T


def sinkhorn_balance(P, max_iter=3, eps=0.5):
    Q = P.clamp(min=1e-7).clone()
    for _ in range(max_iter):
        col = Q.sum(0, keepdim=True).clamp(min=1e-6)
        Q = Q * (col.mean() / col).pow(eps)
        Q = Q / Q.sum(1, keepdim=True).clamp(min=1e-6)
    return Q


def transductive_manifold_adapt(Xs, ys, Xt, n_sh, is_open=False, is_partial=False, known_w=None):
    """Support-aware Optimal Transport + Conditional-Mean-Aligned Graph Laplacian Ridge."""
    D = Xs.size(1)
    Ns = Xs.size(0)
    eye = torch.eye(D, device=Xs.device, dtype=Xs.dtype)
    Y_s = F.one_hot(ys, n_sh).float()
    cls_cnt = Y_s.sum(0).clamp(min=1.0)
    ws = (1.0 / cls_cnt)[ys]
    ws = ws / ws.mean()

    L_t, ki, kw = build_knn_graph(Xt, k=10, tau=0.1)
    XtLXt = Xt.T @ (L_t @ Xt)
    lam = 4.0 * Ns / 500.0
    gamma_lap = 2.0 * Ns / 500.0

    def logits_to_prob(Z, temp=3.0, wt_mask=None):
        if wt_mask is not None:
            wn = wt_mask / wt_mask.sum().clamp(min=1e-6)
            m = (Z * wn.unsqueeze(1)).sum(0, keepdim=True)
            s = (((Z - m) ** 2) * wn.unsqueeze(1)).sum().sqrt().clamp(min=1e-6)
        else:
            m = Z.mean(0, keepdim=True)
            s = Z.std().clamp(min=1e-6)
        return F.softmax(((Z - m) / s) * temp, dim=-1)

    is_closed = (not is_partial) and (not is_open)
    if is_closed:
        Xs_ot, _ = sinkhorn_barycenter(Xs, ys, Xt, n_sh, eps=0.05)
        X_src = F.normalize(0.45 * Xs + 0.55 * Xs_ot, dim=-1)
        n_rounds = 4
        bal_pow = 0.65
        max_alpha = 0.55
        max_beta_c = 1.0
    elif is_partial:
        X_src = Xs
        n_rounds = 6
        bal_pow = 0.25
        max_alpha = 0.80
        max_beta_c = 1.5
    else:
        X_src = Xs
        n_rounds = 6
        bal_pow = 0.0
        max_alpha = 0.65
        max_beta_c = 1.5

    XsWs = X_src * ws.unsqueeze(1)
    A0 = XsWs.T @ X_src + gamma_lap * XtLXt + lam * eye
    W = torch.linalg.solve(A0, XsWs.T @ Y_s)
    p = logits_to_prob(Xt @ W, temp=3.0, wt_mask=known_w if is_open else None)

    for r in range(n_rounds):
        for _ in range(2):
            p = 0.45 * p + 0.55 * (p[ki] * kw.unsqueeze(-1)).sum(dim=1)
        if bal_pow > 0:
            p = sinkhorn_balance(p, max_iter=3, eps=bal_pow)

        ent = -(p * p.clamp(min=1e-7).log()).sum(-1) / math.log(max(2, n_sh))
        conf = (1.0 - ent).clamp(min=0.05)
        wt = conf * (known_w if (is_open and known_w is not None) else 1.0)
        pw = p * wt.unsqueeze(1)

        Zs = F.normalize(X_src @ W, dim=-1)
        Zt = F.normalize(Xt @ W, dim=-1)
        tp_z = F.normalize((pw.T @ Zt) / pw.sum(0, keepdim=True).T.clamp(min=1e-5), dim=-1)
        sp_z = torch.stack([F.normalize(Zs[ys == c].mean(0), dim=-1) for c in range(n_sh)])
        proto_z = F.normalize(0.75 * tp_z + 0.25 * sp_z, dim=-1)
        p_pz = F.softmax((Zt @ proto_z.T) / 0.12, dim=-1)

        tp_x = F.normalize((pw.T @ Xt) / pw.sum(0, keepdim=True).T.clamp(min=1e-5), dim=-1)
        sp_x = torch.stack([F.normalize(X_src[ys == c].mean(0), dim=-1) for c in range(n_sh)])
        proto_x = F.normalize(0.75 * tp_x + 0.25 * sp_x, dim=-1)
        p_px = F.softmax((Xt @ proto_x.T) / 0.10, dim=-1)

        if is_closed:
            p = 0.50 * p + 0.30 * p_pz + 0.20 * p_px
            p = sinkhorn_balance(p, max_iter=3, eps=bal_pow)
        else:
            p = 0.40 * p + 0.30 * p_pz + 0.30 * p_px
            if bal_pow > 0:
                p = sinkhorn_balance(p, max_iter=3, eps=bal_pow)

        C_cond = torch.zeros(D, D, device=Xs.device, dtype=Xs.dtype)
        for c in range(n_sh):
            mu_s = X_src[ys == c].mean(0)
            mu_t = (pw[:, c:c+1] * Xt).sum(0) / pw[:, c].sum().clamp(min=1e-5)
            diff = (mu_s - mu_t).unsqueeze(1)
            C_cond = C_cond + diff @ diff.T

        wt_n = wt / wt.mean().clamp(min=1e-5)
        alpha_t = max_alpha * (r + 1) / n_rounds
        beta_c = max_beta_c * (Ns / 500.0) * ((r + 1) / n_rounds)
        A = (
            XsWs.T @ X_src
            + alpha_t * (Xt * wt_n.unsqueeze(1)).T @ Xt
            + gamma_lap * XtLXt
            + beta_c * C_cond
            + lam * eye
        )
        B = XsWs.T @ Y_s + alpha_t * (Xt * wt_n.unsqueeze(1)).T @ p
        W = torch.linalg.solve(A, B)
        p_new = logits_to_prob(Xt @ W, temp=3.0, wt_mask=known_w if is_open else None)
        p = 0.40 * p + 0.60 * p_new

    return p, W


def open_knownness_rich(Xs_u, Xt_u, Xs_v1, Xt_v1, W1, Xs_v2, Xt_v2, W2, k_src=5, k_tgt=12):
    """Unsupervised multi-cue knownness score smoothed on the target local manifold."""
    def znorm(x):
        return (x - x.mean()) / (x.std() + 1e-6)

    k_s = min(k_src, max(1, Xs_u.size(0)))
    k_t = min(k_tgt, max(1, Xt_u.size(0) - 1))

    s_raw = znorm((Xt_u @ Xs_u.T).topk(k_s, dim=-1).values.mean(dim=-1))
    s_mal = znorm((Xt_v1 @ Xs_v1.T).topk(k_s, dim=-1).values.mean(dim=-1))

    Q1, _ = torch.linalg.qr(W1)
    Q2, _ = torch.linalg.qr(W2)
    fs_d = F.normalize(torch.cat([F.normalize(Xs_v1 @ Q1, dim=-1), F.normalize(Xs_v2 @ Q2, dim=-1)], dim=-1), dim=-1)
    ft_d = F.normalize(torch.cat([F.normalize(Xt_v1 @ Q1, dim=-1), F.normalize(Xt_v2 @ Q2, dim=-1)], dim=-1), dim=-1)
    s_sub = znorm((ft_d @ fs_d.T).topk(k_s, dim=-1).values.mean(dim=-1))
    s_eng = znorm(torch.logsumexp((Xt_v1 @ W1) * 2.0, dim=-1))

    score = 0.30 * s_raw + 0.25 * s_mal + 0.30 * s_sub + 0.15 * s_eng
    emb = F.normalize(torch.cat([Xt_v1, ft_d], dim=-1), dim=-1)
    sim_tt = emb @ emb.T
    sim_tt.fill_diagonal_(-1e9)
    kv, ki = sim_tt.topk(k_t, dim=-1)
    kw = F.softmax(kv / 0.08, dim=-1)
    for _ in range(3):
        score = 0.35 * score + 0.65 * (score[ki] * kw).sum(dim=-1)
    return score, ft_d


def intervention_hinge_separation(W_n, W_nt, confusable, d_int, margin=0.15):
    """Intervention-aware confusable-pair margin repulsion loss:
    Repels class i classifier weight W_n[i] away from its confusable class's
    intervention auxiliary weight W_nt[U(i)] and confusable weight W_n[U(i)], weighted by
    Module-3 intervention divergence d_int[i].
    """
    Wn = F.normalize(W_n, dim=-1)
    Wnt = F.normalize(W_nt, dim=-1)
    sim_int_conf = (Wn * Wnt[confusable].detach()).sum(dim=-1)
    sim_pair = (Wn * Wn[confusable].detach()).sum(dim=-1)
    return (d_int * (F.relu(sim_int_conf - margin) + F.relu(sim_pair - margin))).mean()


def compute_isr_physics_transport(
    O, N, N_tilde, sh_src, sh_tgt,
    confusable=None,
    is_partial=False, is_open=False,
    use_isr=True, use_interv=True,
    tau_v=14.0, tau_s=0.14,
):
    """Physics-driven multi-view cross-area correspondence T_phys (Cn x Co), intervention correspondence T_int,
    target-area physical topology G_phys, view-invariance weights w_cv, intervention divergence d_int,
    and transport certainty cert from PKG embeddings (O, N, N_tilde).
    """
    Oc = F.normalize(O - O.mean(dim=0, keepdim=True), dim=-1)
    Nc = F.normalize(N - N.mean(dim=0, keepdim=True), dim=-1)
    Ntc = F.normalize(N_tilde - N.mean(dim=0, keepdim=True), dim=-1)
    Cn, V, _ = Nc.shape
    Co = Oc.size(0)

    int_sal = (0.5 * (1.0 - (Nc * Ntc).sum(dim=-1))).clamp(0.0, 1.0)
    d_int = int_sal.max(dim=-1).values  # (Cn,)

    S_v = torch.einsum("nvd,ovd->nov", Nc, Oc)
    S_int_v = torch.einsum("nvd,ovd->nov", Ntc, Oc)

    if use_isr:
        r_glob = (Oc[sh_src] * Nc[sh_tgt]).sum(dim=-1).mean(dim=0)
        r_cv = r_glob.unsqueeze(0).expand(Cn, V).clone()
        for sc, tc in zip(sh_src, sh_tgt):
            r_cv[tc] = 0.70 * (Oc[sc] * Nc[tc]).sum(dim=-1) + 0.30 * r_glob
        w_cv = F.softmax(r_cv * tau_v, dim=-1)
    else:
        w_cv = torch.full((Cn, V), 1.0 / V, device=O.device, dtype=O.dtype)

    S = (S_v * w_cv.unsqueeze(1)).sum(dim=-1)
    S_int = (S_int_v * w_cv.unsqueeze(1)).sum(dim=-1)

    if use_interv and (confusable is not None):
        S_conf = S[confusable]
        if is_open:
            sh_mask = torch.zeros(Cn, device=O.device, dtype=O.dtype)
            sh_mask[sh_tgt] = 1.0
            d_eff = (d_int * sh_mask).unsqueeze(1)
        else:
            d_eff = d_int.unsqueeze(1)
        S_raw_eff = S * (1.0 + 2.2 * d_eff) - 1.8 * d_eff * S_conf
        S_eff = 1.15 * torch.tanh(S_raw_eff / 1.15)
    else:
        S_eff = S

    T = F.softmax(S_eff / tau_s, dim=-1)
    is_closed = (not is_partial) and (not is_open)
    if is_closed:
        for _ in range(10):
            T = T / T.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            T = T / T.sum(dim=-2, keepdim=True).clamp(min=1e-8)
        T = T / T.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    elif is_partial:
        for _ in range(5):
            col = T.sum(dim=0, keepdim=True).clamp(min=1.0)
            T = T / col.pow(0.55)
            T = T / T.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    else:
        for _ in range(5):
            col = T.sum(dim=0, keepdim=True).clamp(min=1.0)
            T = T / col.pow(0.35)
            T = T / T.sum(dim=-1, keepdim=True).clamp(min=1e-8)

    T_ent = -(T * T.clamp(min=1e-8).log()).sum(dim=-1) / math.log(max(2, Co))
    cert = (1.0 - T_ent).clamp(min=0.05)

    T_int = F.softmax(S_int / tau_s, dim=-1)
    N_pool = F.normalize((Nc * w_cv.unsqueeze(-1)).sum(dim=1), dim=-1)
    G_phys = N_pool @ N_pool.T
    return T, T_int, G_phys, w_cv, d_int, cert


def physics_guided_manifold_adapt(
    Xs, Y_s_phys, Xt,
    cert_mean=1.0, conf_local=None, d_int=None,
    is_open=False, is_partial=False,
    known_w=None, p_cta0=None, eta_cta=0.25,
):
    """Physics-guided manifold calibration with intervention-based confusable-pair prototype separation."""
    D = Xs.size(1)
    Ns = Xs.size(0)
    Cn = Y_s_phys.size(1)
    eye = torch.eye(D, device=Xs.device, dtype=Xs.dtype)
    cls_mass = Y_s_phys.sum(0).clamp(min=1e-4)
    ws = (Y_s_phys * (1.0 / cls_mass).unsqueeze(0)).sum(1)
    ws = ws / ws.mean().clamp(min=1e-6)

    L_t, ki, kw = build_knn_graph(Xt, k=10, tau=0.1)
    XtLXt = Xt.T @ (L_t @ Xt)

    # Physics-certainty modulated regularization
    rho_p = min(1.0, max(0.15, float(cert_mean) / 0.72))
    lam = (4.0 * Ns / 500.0) * (1.0 + 3.0 * (1.0 - rho_p))
    gamma_lap = (2.0 * Ns / 500.0) * rho_p

    def logits_to_prob(Z, temp=3.0, wt_mask=None):
        if wt_mask is not None:
            wn = wt_mask / wt_mask.sum().clamp(min=1e-6)
            m = (Z * wn.unsqueeze(1)).sum(0, keepdim=True)
            s = (((Z - m) ** 2) * wn.unsqueeze(1)).sum().sqrt().clamp(min=1e-6)
        else:
            m = Z.mean(0, keepdim=True)
            s = Z.std().clamp(min=1e-6)
        return F.softmax(((Z - m) / s) * temp, dim=-1)

    is_closed = (not is_partial) and (not is_open)
    if is_closed:
        ys_soft_arg = Y_s_phys.argmax(dim=-1)
        Xs_ot, _ = sinkhorn_barycenter(Xs, ys_soft_arg, Xt, Cn, eps=0.05)
        ot_w = 0.55 * rho_p
        X_src = F.normalize((1.0 - ot_w) * Xs + ot_w * Xs_ot, dim=-1)
        n_rounds = 4
        bal_pow = 0.65 * rho_p
        max_alpha = 0.55 * rho_p
        max_beta_c = 1.0 * rho_p
    elif is_partial:
        X_src = Xs
        n_rounds = 6
        bal_pow = 0.25 * rho_p
        max_alpha = 0.80 * rho_p
        max_beta_c = 1.5 * rho_p
    else:
        X_src = Xs
        n_rounds = 6
        bal_pow = 0.0
        max_alpha = 0.65 * rho_p
        max_beta_c = 1.5 * rho_p

    XsWs = X_src * ws.unsqueeze(1)
    A0 = XsWs.T @ X_src + gamma_lap * XtLXt + lam * eye
    W = torch.linalg.solve(A0, XsWs.T @ Y_s_phys)
    p = logits_to_prob(Xt @ W, temp=3.0, wt_mask=known_w if is_open else None)
    if p_cta0 is not None and eta_cta > 0:
        p = (1.0 - eta_cta) * p + eta_cta * p_cta0

    has_int = (conf_local is not None) and (d_int is not None) and (float(d_int.mean()) > 1e-4)

    for r in range(n_rounds):
        for _ in range(2):
            p = 0.45 * p + 0.55 * (p[ki] * kw.unsqueeze(-1)).sum(dim=1)
        if bal_pow > 1e-5:
            p = sinkhorn_balance(p, max_iter=3, eps=bal_pow)

        ent = -(p * p.clamp(min=1e-7).log()).sum(-1) / math.log(max(2, Cn))
        conf = (1.0 - ent).clamp(min=0.05)
        wt = conf * (known_w if (is_open and known_w is not None) else 1.0)
        pw = p * wt.unsqueeze(1)

        Zs = F.normalize(X_src @ W, dim=-1)
        Zt = F.normalize(Xt @ W, dim=-1)
        tp_z = F.normalize((pw.T @ Zt) / pw.sum(0, keepdim=True).T.clamp(min=1e-5), dim=-1)
        sp_z = F.normalize((Y_s_phys.T @ Zs) / Y_s_phys.sum(0, keepdim=True).T.clamp(min=1e-5), dim=-1)
        proto_z = F.normalize(0.75 * tp_z + 0.25 * sp_z, dim=-1)

        tp_x = F.normalize((pw.T @ Xt) / pw.sum(0, keepdim=True).T.clamp(min=1e-5), dim=-1)
        sp_x = F.normalize((Y_s_phys.T @ X_src) / Y_s_phys.sum(0, keepdim=True).T.clamp(min=1e-5), dim=-1)
        proto_x = F.normalize(0.75 * tp_x + 0.25 * sp_x, dim=-1)

        # Gentle Module-3 confusable-pair prototype orthogonalization
        if has_int and (not is_partial):
            px_sep = proto_x.clone()
            pz_sep = proto_z.clone()
            for i in range(Cn):
                k = int(conf_local[i].item())
                if 0 <= k < Cn and k != i:
                    eta_i = min(0.10, 0.18 * float(d_int[i].item()))
                    ov_x = (proto_x[i] * proto_x[k]).sum().clamp(min=0.0)
                    px_sep[i] = F.normalize(proto_x[i] - eta_i * ov_x * proto_x[k], dim=-1)
                    ov_z = (proto_z[i] * proto_z[k]).sum().clamp(min=0.0)
                    pz_sep[i] = F.normalize(proto_z[i] - eta_i * ov_z * proto_z[k], dim=-1)
            proto_x, proto_z = px_sep, pz_sep

        p_pz = F.softmax((Zt @ proto_z.T) / 0.12, dim=-1)
        p_px = F.softmax((Xt @ proto_x.T) / 0.10, dim=-1)

        if is_closed:
            p = 0.50 * p + 0.30 * p_pz + 0.20 * p_px
            if bal_pow > 1e-5:
                p = sinkhorn_balance(p, max_iter=3, eps=bal_pow)
        else:
            p = 0.40 * p + 0.30 * p_pz + 0.30 * p_px
            if bal_pow > 1e-5:
                p = sinkhorn_balance(p, max_iter=3, eps=bal_pow)

        C_cond = torch.zeros(D, D, device=Xs.device, dtype=Xs.dtype)
        for c in range(Cn):
            mu_s = (Y_s_phys[:, c:c + 1] * X_src).sum(0) / Y_s_phys[:, c].sum().clamp(min=1e-5)
            mu_t = (pw[:, c:c + 1] * Xt).sum(0) / pw[:, c].sum().clamp(min=1e-5)
            diff = (mu_s - mu_t).unsqueeze(1)
            C_cond = C_cond + diff @ diff.T

        wt_n = wt / wt.mean().clamp(min=1e-5)
        alpha_t = max_alpha * (r + 1) / n_rounds
        beta_c = max_beta_c * (Ns / 500.0) * ((r + 1) / n_rounds)
        A = (
            XsWs.T @ X_src
            + alpha_t * (Xt * wt_n.unsqueeze(1)).T @ Xt
            + gamma_lap * XtLXt
            + beta_c * C_cond
            + lam * eye
        )
        B = XsWs.T @ Y_s_phys + alpha_t * (Xt * wt_n.unsqueeze(1)).T @ p
        W = torch.linalg.solve(A, B)
        p_new = logits_to_prob(Xt @ W, temp=3.0, wt_mask=known_w if is_open else None)
        p = 0.40 * p + 0.60 * p_new

    return p, W


class ISRModule(nn.Module):
    """Iterative State Refinement (K=3 shared cross-attention iterations across O, N, N_tilde)
    weighted by physics view-invariance attention (zero hard-coded class-index copying)."""
    def __init__(self, in_dim, hidden_dim=256, num_heads=4, num_iters=3):
        super(ISRModule, self).__init__()
        self.num_iters = num_iters
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim))
        self.role_emb = nn.Parameter(torch.randn(3, 1, 1, hidden_dim) * 0.05)
        self.cross_attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.norm2 = nn.LayerNorm(hidden_dim)

    def _step(self, q, kv):
        delta, _ = self.cross_attn(q, kv, kv)
        h = self.norm1(q + delta)
        return self.norm2(h + self.ffn(h))

    def forward(self, O, N, N_tilde, sh_src, sh_tgt, T_phys=None, w_cv=None):
        O_c = F.normalize(O - O.mean(dim=0, keepdim=True), dim=-1)
        N_c = F.normalize(N - N.mean(dim=0, keepdim=True), dim=-1)
        Nt_c = F.normalize(N_tilde - N.mean(dim=0, keepdim=True), dim=-1)

        h_O = self.in_proj(O_c) + self.role_emb[0]
        h_N = self.in_proj(N_c) + self.role_emb[1]
        h_Nt = self.in_proj(Nt_c) + self.role_emb[2]

        Co, Cn = h_O.size(0), h_N.size(0)
        for _ in range(self.num_iters):
            if T_phys is not None:
                # Pure content-driven cross-area context weighted strictly by physics transport T_phys
                T_rev = T_phys.T / T_phys.T.sum(dim=-1, keepdim=True).clamp(min=1e-6)
                ctx_O = torch.einsum("on,nvd->ovd", T_rev, h_N)
                ctx_N_from_O = torch.einsum("no,ovd->nvd", T_phys, h_O)
            else:
                ctx_O = h_N.mean(dim=0, keepdim=True).expand(Co, -1, -1)
                ctx_N_from_O = h_O.mean(dim=0, keepdim=True).expand(Cn, -1, -1)
            n_O = self._step(h_O, ctx_O)
            n_Nt = self._step(h_Nt, h_N)
            n_N = self._step(h_N, torch.cat([ctx_N_from_O, h_Nt], dim=1))
            h_O, h_N, h_Nt = n_O, n_N, n_Nt

        if w_cv is not None:
            w_o = w_cv.mean(dim=0, keepdim=True).unsqueeze(-1)
            O_p = (h_O * w_o).sum(dim=1)
            N_p = (h_N * w_cv.unsqueeze(-1)).sum(dim=1)
            Nt_p = (h_Nt * w_cv.unsqueeze(-1)).sum(dim=1)
        else:
            O_p, N_p, Nt_p = h_O.mean(dim=1), h_N.mean(dim=1), h_Nt.mean(dim=1)
        return O_p, N_p, Nt_p


class ISRCTAModel(nn.Module):
    """Physics-Transported Dual-Stream Cross-Modal Transfer Autoencoder with ISR."""
    def __init__(self, wordemb_dim, weight_dim=2049, isr_dim=256, latent_dim=512, num_iters=3):
        super(ISRCTAModel, self).__init__()
        self.isr = ISRModule(wordemb_dim, isr_dim, num_heads=4, num_iters=num_iters)
        self.E_A = nn.Sequential(nn.Linear(isr_dim, latent_dim), nn.ReLU(inplace=True))
        self.D_A = nn.Sequential(
            nn.Linear(latent_dim, 512), nn.ReLU(inplace=True), nn.Linear(512, isr_dim)
        )
        self.E_W = nn.Sequential(nn.Linear(weight_dim, latent_dim), nn.ReLU(inplace=True))
        self.D_Wf = nn.Sequential(
            nn.Linear(latent_dim, 1024), nn.ReLU(inplace=True), nn.Linear(1024, weight_dim)
        )
        self.D_Wi = nn.Sequential(
            nn.Linear(latent_dim, 1024), nn.ReLU(inplace=True), nn.Linear(1024, weight_dim)
        )
        self._cached_target_attrs = None
        self._cached_W_n = None

    def forward(self, O, N, N_tilde, W_o, sh_src, sh_tgt, T_phys=None, T_int=None, w_cv=None):
        O_p, N_p, Nt_p = self.isr(O, N, N_tilde, sh_src, sh_tgt, T_phys=T_phys, w_cv=w_cv)
        Z = torch.cat([O_p, N_p, Nt_p], dim=0)
        z_A = self.E_A(Z)
        Z_rec = self.D_A(z_A)

        Co, Cn = O_p.size(0), N_p.size(0)
        z_O, z_N, z_Nt = z_A[:Co], z_A[Co:Co + Cn], z_A[Co + Cn:]

        z_W = self.E_W(W_o)
        W_o_rec = self.D_Wf(z_W)
        W_o_hat = self.D_Wf(z_O)
        O_from_W = self.D_A(z_W)

        W_n_raw = self.D_Wf(z_N)
        W_nt_raw = self.D_Wi(z_Nt)
        if T_phys is not None:
            W_n = T_phys @ W_o + 0.35 * (W_n_raw - T_phys @ W_o_hat)
            T_i = T_int if T_int is not None else T_phys
            W_nt = T_i @ W_o + 0.35 * (W_nt_raw - T_i @ W_o_hat)
        else:
            W_n, W_nt = W_n_raw, W_nt_raw
        return {
            "Z": Z, "Z_rec": Z_rec, "O_p": O_p, "O_from_W": O_from_W,
            "W_o_rec": W_o_rec, "W_o_hat": W_o_hat, "W_n": W_n, "W_nt": W_nt,
        }

    def cache_synthesized_weights(self, target_attrs_flat, W_n):
        self._cached_target_attrs = target_attrs_flat.detach().clone()
        self._cached_W_n = W_n.detach().clone()

    def predict(self, x):
        if self._cached_W_n is None or self._cached_target_attrs is None:
            raise RuntimeError("ISRCTAModel weights have not been synthesized yet.")
        target_attrs = self._cached_target_attrs.to(x.device)
        W_n = self._cached_W_n.to(x.device)
        diff = (target_attrs.unsqueeze(0) - x.unsqueeze(1)).abs().sum(dim=-1)
        idx = diff.argmin(dim=-1)
        return W_n[idx]
