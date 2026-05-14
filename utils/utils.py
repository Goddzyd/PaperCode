import os
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Union
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import euclidean_distances
from utils.get_args import threshold, get_args

os.environ.setdefault('OMP_NUM_THREADS', '1')

class HyP(nn.Module):

    def __init__(self):
        super().__init__()
        self.args = get_args()
        torch.manual_seed(self.args.hypseed)


        self.proxies = nn.Parameter(
            torch.randn(self.args.numclass, self.args.output_dim)
        )
        nn.init.kaiming_normal_(self.proxies, mode='fan_out')


        self.label_graph = torch.eye(self.args.numclass)
        try:
            if self.args.dataset == 'coco':
                path = './utils/cooccur_matrix_coco.npy'
            elif self.args.dataset in ['mirflckr25k', 'flickr25k']:
                path = './utils/cooccur_matrix_flickr.npy'
            else:
                path = './utils/cooccur_matrix.npy'
            self.label_graph = torch.from_numpy(np.load(path)).float()
        except Exception:
            print("Warning: 未找到共现图文件，使用单位矩阵作为 label graph。")

        self.saa_tau_p   = getattr(self.args, 'saa_tau_p',   0.2)
        self.saa_thresh  = getattr(self.args, 'saa_thresh',  0.05)

        self.ddc_sigma   = getattr(self.args, 'ddc_sigma',   1.0)
        self.ddc_lam1    = getattr(self.args, 'ddc_lambda1', 1.0)
        self.ddc_lam2    = getattr(self.args, 'ddc_lambda2', 1.0)
        self.lcpc_beta   = getattr(self.args, 'lcpc_beta',   0.5)
        self.lcpc_rho    = getattr(self.args, 'lcpc_rho',    0.5)

        self.mmd_tau_w   = getattr(self.args, 'mmd_tau_w',   1.0)
        self.mmd_sigma   = getattr(self.args, 'mmd_sigma',   1.0)

        self.sa_eta      = getattr(self.args, 'alpha',       0.8)

        self.lambda_lmgra = getattr(self.args, 'lambda_inf', 0.1)


        self._A_tilde = None


    @staticmethod
    def _gaussian_kernel(H, sigma):

        d2 = torch.cdist(H, H, p=2).pow(2)
        return torch.exp(-d2 / (sigma ** 2 + 1e-8))

    @staticmethod
    def _soft_assign(H, m, temp=0.5):

        n = H.size(0)
        if n < m:
            Y = torch.zeros(n, m, device=H.device)
            for i in range(n):
                Y[i, i % m] = 1.0
            return Y
        with torch.no_grad():
            km = KMeans(n_clusters=m, n_init=3, random_state=0).fit(
                H.detach().cpu().numpy()
            )
            centers = torch.from_numpy(km.cluster_centers_).to(H.device).float()
        d2 = ((H.unsqueeze(1) - centers.unsqueeze(0)) ** 2).sum(-1)
        return F.softmax(-d2 / temp, dim=1)

    @staticmethod
    def _entropy(p, dim=-1):
        return -(p * torch.log(p + 1e-12)).sum(dim=dim)

    @staticmethod
    def _mutual_information(Y_v, Y_t):

        n = Y_v.size(0)
        P = (Y_v.t() @ Y_t) / max(1, n)
        P_v = P.sum(1, keepdim=True)
        P_t = P.sum(0, keepdim=True)
        P_ind = P_v @ P_t + 1e-12
        mi = (P * (torch.log(P + 1e-12) - torch.log(P_ind))).sum()
        return mi.clamp(min=0.0)

    def _mmd2(self, X, Y):

        sigma = self.mmd_sigma
        def k(A, B):
            d2 = torch.cdist(A, B, p=2).pow(2)
            return torch.exp(-d2 / (2 * sigma ** 2 + 1e-8))
        return k(X, X).mean() + k(Y, Y).mean() - 2 * k(X, Y).mean()


    def _build_A_tilde(self, device):

        if (self._A_tilde is None) or (self._A_tilde.device != device):
            Pi = self.label_graph.to(device)
            A  = (Pi >= self.saa_thresh).float()
            I  = torch.eye(Pi.size(0), device=device)
            self._A_tilde = torch.maximum(A, I)
        return self._A_tilde

    def _saa_aggregate(self, label):

        device = label.device
        Pi      = self.label_graph.to(device)
        A_tilde = self._build_A_tilde(device)

        L     = label.float()
        PA    = Pi * A_tilde
        numer = L @ PA
        denom = L @ A_tilde + 1e-6
        score = numer / denom

        mask_ps = (L @ A_tilde) > 0
        score_m = score.masked_fill(~mask_ps, float('-inf'))
        weights = F.softmax(score_m / self.saa_tau_p, dim=1)


        bad = torch.isnan(weights).any(dim=1)
        if bad.any():
            weights = weights.clone()
            weights[bad] = 1.0 / weights.size(1)

        p_bar = weights @ self.proxies
        return weights, p_bar

    def _label_relation_masks(self, label):

        L = label.float()
        overlap = L @ L.t()
        B = L.size(0)
        eye = torch.eye(B, device=label.device)
        M_plus  = (overlap > 0).float() * (1 - eye)
        M_minus = (overlap == 0).float()
        return M_plus, M_minus

    def _lcpc(self, H, M_plus, M_minus, m):

        Y = self._soft_assign(H, m=m, temp=0.5)
        K = self._gaussian_kernel(H, sigma=self.ddc_sigma)


        YtKY  = Y.t() @ K @ Y
        diag  = torch.diag(YtKY).clamp(min=1e-12)
        norm  = torch.sqrt(diag.unsqueeze(0) * diag.unsqueeze(1) + 1e-12)
        r1    = YtKY / norm
        upper = torch.triu(torch.ones_like(r1), diagonal=1)
        D_CS1 = (r1 * upper).sum() / m


        YtY  = Y.t() @ Y
        D_2  = (YtY - torch.diag(torch.diag(YtY))).pow(2).sum()

        E   = torch.eye(m, device=H.device)
        Amat = (-((Y.unsqueeze(1) - E.unsqueeze(0)) ** 2).sum(-1)).exp()
        LtKL = Amat.t() @ K @ Amat
        diag2 = torch.diag(LtKL).clamp(min=1e-12)
        norm2 = torch.sqrt(diag2.unsqueeze(0) * diag2.unsqueeze(1) + 1e-12)
        r3    = LtKL / norm2
        D_CS3 = (r3 * upper).sum() / m

        L_DDC = D_CS1 + self.ddc_lam1 * D_2 + self.ddc_lam2 * D_CS3


        ap = 1.0 / max(1.0, float(M_plus.sum().item()))
        am = 1.0 / max(1.0, float(M_minus.sum().item()))
        sup_plus  = torch.diagonal(Y.t() @ (K * M_plus)  @ Y).sum()
        sup_minus = torch.diagonal(Y.t() @ (K * M_minus) @ Y).sum()
        L_sup = -ap * sup_plus + self.lcpc_rho * am * sup_minus

        L_LCPC = L_DDC + self.lcpc_beta * L_sup
        return Y, L_LCPC


    def _ferca(self, H_v, H_t, Y_v, Y_t):


        B  = H_v.size(0)
        Hv = F.normalize(H_v, dim=1)
        Ht = F.normalize(H_t, dim=1)
        S  = Hv @ Ht.t() / self.args.rcl_tau1


        c_v = Y_v.argmax(dim=1)
        c_t = Y_t.argmax(dim=1)
        I_fn = (c_v.unsqueeze(1) == c_t.unsqueeze(0)).float()
        eye  = torch.eye(B, device=H_v.device)
        I_fn = I_fn * (1 - eye)
        keep = 1 - I_fn

        S_masked = S.masked_fill(keep == 0, float('-inf'))
        l_fea = -(torch.diagonal(S) - torch.logsumexp(S_masked, dim=1)).mean()

        mi  = self._mutual_information(Y_v, Y_t)
        h_v = self._entropy(Y_v.mean(dim=0))
        h_t = self._entropy(Y_t.mean(dim=0))
        w_fea = torch.exp(2 * mi / (h_v + h_t + 1e-8))
        return w_fea * l_fea


    def _clurca(self, H_v, H_t, Y_v, Y_t):

        mu_v = (Y_v.t() @ H_v) / (Y_v.sum(0, keepdim=True).t() + 1e-8)
        mu_t = (Y_t.t() @ H_t) / (Y_t.sum(0, keepdim=True).t() + 1e-8)
        mu_v = F.normalize(mu_v, dim=1)
        mu_t = F.normalize(mu_t, dim=1)
        m = mu_v.size(0)


        S = mu_v @ mu_t.t() / self.args.rcl_tau3
        labels = torch.arange(m, device=H_v.device)
        l_clu = F.cross_entropy(S, labels)

        with torch.no_grad():
            mmd2 = self._mmd2(H_v, H_t).clamp(min=0.0)
        w_clu = torch.exp(-mmd2 / (self.mmd_tau_w + 1e-8))


        h_v = self._entropy(Y_v.mean(dim=0))
        h_t = self._entropy(Y_t.mean(dim=0))
        return w_clu * l_clu - h_v - h_t


    def _l_anchor(self, h, label, p_bar=None):

        h_n = F.normalize(h, dim=1)
        P_n = F.normalize(self.proxies, dim=1)
        cos = h_n @ P_n.t()

        L   = label.float()
        pos = (-cos) * L
        neg = F.relu(cos - threshold) * (1 - L)

        pos_cnt = L.sum().clamp(min=1.0)
        neg_cnt = (1 - L).sum().clamp(min=1.0)
        L_a = pos.sum() / pos_cnt + neg.sum() / neg_cnt

        if p_bar is not None:
            pb = F.normalize(p_bar, dim=1)
            L_a = L_a + (1.0 - (h_n * pb).sum(dim=1)).mean()
        return L_a

    def _l_negpair(self, h_v, h_t, label, Y_fused):

        multi = label.sum(dim=1) > 1
        if multi.sum().item() < 2:
            return torch.tensor(0.0, device=h_v.device)

        L = label.float()
        no_overlap = (L @ L.t()) == 0
        mm = multi.unsqueeze(0) & multi.unsqueeze(1)

        c = Y_fused.argmax(dim=1)
        same_clu = c.unsqueeze(0) == c.unsqueeze(1)

        N_mask = (mm & no_overlap & (~same_clu)).float()
        denom  = N_mask.sum().clamp(min=1.0)

        vn = F.normalize(h_v, dim=1)
        tn = F.normalize(h_t, dim=1)
        cos_vv = vn @ vn.t()
        cos_tt = tn @ tn.t()
        cos_vt = vn @ tn.t()

        L_vv = (F.relu(cos_vv - threshold) * N_mask).sum() / denom
        L_tt = (F.relu(cos_tt - threshold) * N_mask).sum() / denom
        L_vt = (F.relu(cos_vt - threshold) * N_mask).sum() / denom
        return L_vv + L_tt + L_vt


    def forward(self, x, y, label):
        B = x.size(0)

        m = max(2, min(int(self.args.rcl_Ksub), B - 1))


        M_plus, M_minus = self._label_relation_masks(label)


        Y_v, L_LCPC_v = self._lcpc(x, M_plus, M_minus, m=m)
        Y_t, L_LCPC_t = self._lcpc(y, M_plus, M_minus, m=m)
        L_LCPC = 0.5 * (L_LCPC_v + L_LCPC_t)


        L_FeRCA = self._ferca(x, y, Y_v, Y_t)


        L_CluRCA = self._clurca(x, y, Y_v, Y_t)


        F_feat = 0.5 * (x + y)
        Y_fused, _ = self._lcpc(F_feat, M_plus, M_minus, m=m)


        L_LMGRA = L_FeRCA + L_CluRCA + L_LCPC


        _, p_bar = self._saa_aggregate(label)


        L_anchor = self._l_anchor(x, label, p_bar=p_bar) \
                 + self._l_anchor(y, label, p_bar=p_bar)
        L_NegPair = self._l_negpair(x, y, label, Y_fused)
        L_SA = L_anchor + self.sa_eta * L_NegPair


        total_loss = L_SA + self.lambda_lmgra * L_LMGRA
        return total_loss



@torch.no_grad()
def build_cooccur_from_train_labels(train_labels: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:

    L = (train_labels > 0).float()
    co = L.t() @ L
    diag = torch.diag(co)
    norm = torch.sqrt(diag[:, None] * diag[None, :]) + eps
    co = co / norm
    return torch.clamp(co, 0.0, 1.0)



def compute_metrics(x):
    sx = np.sort(-x, axis=1)
    d  = np.diag(-x)[:, np.newaxis]
    ind = np.where((sx - d) == 0)[1]
    return {
        'R1':  float(np.sum(ind == 0)) * 100 / len(ind),
        'R5':  float(np.sum(ind < 5)) * 100 / len(ind),
        'R10': float(np.sum(ind < 10)) * 100 / len(ind),
        'MR':  np.median(ind) + 1,
        'MedianR': np.median(ind) + 1,
        'MeanR':   np.mean(ind) + 1,
        'cols': [int(i) for i in list(ind)],
    }


def calc_neighbor(a: torch.Tensor, b: torch.Tensor):
    return (a.matmul(b.transpose(0, 1)) > 0).float()


def euclidean_similarity(a: Union[torch.Tensor, np.ndarray], b: Union[torch.Tensor, np.ndarray]):
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        return torch.cdist(a, b, p=2.0)
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        return euclidean_distances(a, b)
    raise ValueError(f"Inputs must be both tensors or numpy arrays, got {type(a)} and {type(b)}")


def euclidean_dist_matrix(t1: torch.Tensor, t2: torch.Tensor):
    a2 = torch.sum(t1.pow(2), dim=1, keepdim=True)
    b2 = torch.sum(t2.pow(2), dim=1, keepdim=True).t()
    return torch.sqrt(a2 + b2 - 2 * t1.mm(t2.t()))


def cosine_similarity(a: Union[torch.Tensor, np.ndarray], b: Union[torch.Tensor, np.ndarray]):
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        an = F.normalize(a, p=2, dim=1) if a.nelement() > 0 else a
        bn = F.normalize(b, p=2, dim=1) if b.nelement() > 0 else b
        return an.mm(bn.t())
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        an = a / np.linalg.norm(a, axis=1, keepdims=True) if a.size > 0 else a
        bn = b / np.linalg.norm(b, axis=1, keepdims=True) if b.size > 0 else b
        return np.dot(an, bn.T)
    raise ValueError(f"Inputs must be both tensors or numpy arrays, got {type(a)} and {type(b)}")


def calc_map_k(qB, rB, query_L, retrieval_L, k=None, rank=0):
    num_query = query_L.shape[0]
    qB = torch.sign(qB)
    rB = torch.sign(rB)
    map = 0.0
    k = k if k is not None else retrieval_L.shape[0]
    for i in range(num_query):
        q_L = query_L[i].unsqueeze(0) if query_L.dim() == 1 else query_L[i]
        gnd = (q_L.mm(retrieval_L.t()) > 0).squeeze().float()
        tsum = gnd.sum()
        if tsum == 0:
            continue
        hamm = calcHammingDist(qB[i], rB).squeeze()
        _, ind = torch.sort(hamm)
        gnd_sorted = gnd[ind]
        total = min(k, tsum.int().item())
        tindex = torch.nonzero(gnd_sorted[:total]).squeeze().float() + 1.0
        if tindex.numel() == 0:
            continue
        map += (torch.arange(1, total + 1, dtype=torch.float32).to(rank) / tindex).mean()
    return map / num_query if num_query > 0 else 0.0


def calcHammingDist(B1, B2):
    if len(B1.shape) < 2:
        B1 = B1.unsqueeze(0)
    if len(B2.shape) < 2:
        B2 = B2.unsqueeze(0)
    q = B2.shape[1]
    if isinstance(B1, torch.Tensor):
        return 0.5 * (q - B1.mm(B2.t()))
    if isinstance(B1, np.ndarray):
        return 0.5 * (q - np.dot(B1, B2.T))
    raise ValueError("Inputs must be tensors or numpy arrays")