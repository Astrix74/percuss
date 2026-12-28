"""只按 study/protocol.md 的“终考评分细则”另写的评分程序，不调用 percuss 里的校准和评分代码，用来和正式程序逐项对数。"""
import numpy as np
from scipy.special import expit, logit
from sklearn.model_selection import StratifiedKFold

from percuss.anatomy.sites import PATCH_SITE

SITE11 = np.array([0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11])  # LCC RCC LCC-RCC AMC Summit | AC LC RC 前间隔 后间隔 游离壁
LEFT11 = np.arange(11) < 5
LEFT_PATCH = np.isin(PATCH_SITE, [0, 1, 2, 3, 4, 5, 13])
ONEHOT = (PATCH_SITE[:, None] == np.arange(15)).astype(float)
OUTER, SEPTAL = [6, 11], [7, 8, 9, 10]
CS = (0.0003, 0.001, 0.003, 0.01, 0.03)
cut = lambda p: np.clip(p, 1e-6, 1 - 1e-6)


# ---- 逻辑回归：牛顿法，截距不惩罚，目标是损失之和加 0.5 * alpha * |w|^2 ----
def newton(X, y, alpha):
    A = np.column_stack((np.ones(len(X)), X)); R = np.diag(np.r_[0.0, np.full(X.shape[1], alpha)]); y = y.astype(float)
    f = lambda w: np.logaddexp(0, A @ w).sum() - y @ (A @ w) + 0.5 * w @ R @ w
    w = np.zeros(A.shape[1])
    for _ in range(500):
        p = expit(A @ w); g = A.T @ (p - y) + R @ w
        if np.abs(g).max() < 1e-10: return w
        step = np.linalg.solve(A.T @ (A * (p * (1 - p))[:, None]) + R + 1e-14 * np.eye(len(w)), g); t = 1.0
        while f(w - t * step) > f(w) + 1e-12 and t > 1e-10: t /= 2
        w = w - t * step
    if np.abs(g).max() > 1e-6: raise ArithmeticError("牛顿法没有收敛")
    return w


def one(x, y): return newton(np.asarray(x, float)[:, None], y, 0.001)
def use(w, x): return expit(w[0] + w[1] * np.asarray(x, float))


def wide_fit(X, y, C):
    """640 维先用奇异值分解降到病人数，解完全等价。"""
    mu, sd = X.mean(0), X.std(0); sd = np.where(sd == 0, 1, sd); U, S, V = np.linalg.svd((X - mu) / sd, full_matrices=False)
    k = S > S[0] * 1e-12; w = newton(U[:, k] * S[k], y, 1 / C)
    return lambda Q: expit(w[0] + ((Q - mu) / sd) @ (V[k].T @ w[1:]))


def wide(X, y):
    n = min(5, int(y.sum()), int((~y).sum())); best = None
    for C in CS:
        q = np.empty(len(y))
        for a, b in StratifiedKFold(n, shuffle=True, random_state=0).split(X, y): q[b] = wide_fit(X[a], y[a], C)(X[b])
        v = bloss(q, y).mean()
        if best is None or v < best[0]: best = (v, C)
    return wide_fit(X, y, best[1]), best[1]


# ---- 指标 ----
def bloss(p, y): p = cut(p); return -np.where(y, np.log(p), np.log(1 - p))


def draws(m, y=None):
    rng = np.random.default_rng(0); out = []
    while len(out) < 2000:
        i = rng.integers(0, m, m)
        if y is None or 0 < y[i].sum() < m: out.append(i)
    return np.stack(out)


def auc(s, y, D):
    """第一个数是原样本，其余 2000 个是重抽。"""
    M = np.sign(s[y][:, None] - s[~y][None]) / 2 + 0.5; W = np.vstack((np.ones(len(y)), [np.bincount(i, minlength=len(y)) for i in D]))
    a, b = W[:, y], W[:, ~y]; return ((a @ M) * b).sum(1) / (a.sum(1) * b.sum(1))


def mean(v, D): v = np.asarray(v, float); return np.r_[v.mean(), v[D].mean(1)]
def ci(v): return [float(v[0]), *map(float, np.quantile(v[1:], [0.025, 0.975]))]


# ---- 主模型的校准 ----
def side_raw(P): return cut(P[:, LEFT_PATCH].sum(1))
def eleven(P): q = (P @ ONEHOT)[:, SITE11]; return q / q.sum(1, keepdims=True)


def calibrate(P, left, site):
    w = one(logit(side_raw(P)), left); n = np.array([(site == s).sum() for s in range(13)]) + 1; n = np.r_[n / n.mean(), 1, 1][PATCH_SITE]
    k = np.isin(site, SITE11); lab = np.searchsorted(SITE11, site[k]); best = None
    for T in (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 10.0):
        v = -np.log(eleven(apply((w, T, n), P[k]))[np.arange(k.sum()), lab]).mean()
        if best is None or v < best[0]: best = (v, T)
    return w, best[1], n


def apply(c, P):
    w, T, n = c; l = use(w, logit(side_raw(P))); q = np.clip(P.astype(float), 1e-30, 1) ** (1 / T) * n; out = np.empty_like(q)
    for m, t in ((LEFT_PATCH, l), (~LEFT_PATCH, 1 - l)): out[:, m] = q[:, m] / q[:, m].sum(1, keepdims=True) * t[:, None]
    return out


def site_items(q, lab):
    o = np.argsort(-q, axis=1, kind="stable"); r = (o == lab[:, None]).argmax(1); c = np.cumsum(np.take_along_axis(q, o, 1), 1); k = (c >= 0.8).argmax(1) + 1
    return dict(loss=-np.log(cut(q[np.arange(len(lab)), lab])), top3=r < 3, cover=r < k, size=k)


def v2(x): a = x[:, 3]; return a.max(1) / np.maximum(a.max(1) - a.min(1), 1e-6)


def score(F, G, models=None, sizes=(10, 20, 40)):
    """F 是拟合病人，G 是考试病人，字典含 ids left site ectopic sinus has_pvc has_sinus P。models 是 {训练名: [5, 考试人数, 48]}。"""
    def order(d): i = np.argsort(np.array([int(x) for x in d["ids"]])); return {k: np.asarray(v)[i] for k, v in d.items()}, i
    F, _ = order(F); G, perm = order(G); models = {k: v[:, perm] for k, v in (models or {}).items()}
    k = F["has_pvc"]; F = {a: b[k] for a, b in F.items()}; flat = lambda d: np.concatenate((d["ectopic"], d["sinus"]), 1).reshape(len(d["ids"]), -1).astype(float)
    base = F["left"].mean(); c = calibrate(F["P"], F["left"], F["site"]); lr, C = wide(flat(F), F["left"]); R = {"C": C, "校准": [*map(float, c[0]), c[1]], "左侧比例": float(base)}
    pm, pl = np.full(len(G["ids"]), base), np.full(len(G["ids"]), base); h = G["has_pvc"]
    pm[h] = use(c[0], logit(side_raw(G["P"][h]))); pl[h] = lr(flat(G)[h])
    R["缺早搏 左右"] = [int((~h & G["left"]).sum()), int((~h & ~G["left"]).sum())]; ns = h & ~G["has_sinus"]; R["缺正常 左右"] = [int((ns & G["left"]).sum()), int((ns & ~G["left"]).sum())]

    def side(m):
        y, a, b = G["left"][m], pm[m], pl[m]; D = draws(len(y), y); A, B = auc(a, y, D), auc(b, y, D); la, lb, l0 = (mean(bloss(x, y), D) for x in (a, b, np.full(len(y), base)))
        return dict(人数=[int(y.sum()), int((~y).sum())], AUC=ci(A), AUC_逻辑回归=ci(B), AUC_差=ci(A - B), 损失=ci(la), 损失_逻辑回归=ci(lb), 损失_比例=ci(l0), 损失_差=ci(la - l0), 答对=[int(((a >= .5) == y).sum()), int(((b >= .5) == y).sum()), int((~y).sum())])
    keep = h & G["has_sinus"]; R["主要"] = side(keep); R["敏感性"] = side(np.ones(len(h), bool))
    pm = pm[keep]; models = {a: b[:, keep] for a, b in models.items()}; G = {a: b[keep] for a, b in G.items()}; y = G["left"]; D = draws(len(y), y)

    # 靠外壁还是靠间隔
    def ratio(d): s = d["P"] @ ONEHOT; return s[:, OUTER].sum(1) / s[:, OUTER + SEPTAL].sum(1)
    a, b = np.isin(F["site"], OUTER + SEPTAL), np.isin(G["site"], OUTER + SEPTAL); ya, yb = np.isin(F["site"][a], OUTER), np.isin(G["site"][b], OUTER); E = draws(len(yb), yb)
    ra, rb = cut(ratio(F)[a]), cut(ratio(G)[b]); p = use(one(logit(ra), ya), logit(rb)); l0 = mean(bloss(np.full(len(yb), ya.mean()), yb), E); u, v = auc(rb, yb, E), mean(bloss(p, yb), E)
    ia, ib = (d["ectopic"][m][:, 0, 2:26].astype(float).sum(1) for d, m in ((F, a), (G, b))); w = one((ia - ia.mean()) / ia.std(), ya); pi = use(w, (ib - ia.mean()) / ia.std()); f, Cw = wide(flat(F)[a], ya); pf = f(flat(G)[b])
    R["外壁"] = dict(人数=[int(yb.sum()), int((~yb).sum())], AUC=ci(u), 损失=ci(v), 损失_比例=ci(l0), 损失_差=ci(v - l0), 给出=bool(ci(u)[1] > .5 and ci(v - l0)[2] < 0), I导联=[ci(auc(pi, yb, E)), ci(mean(bloss(pi, yb), E))], 逻辑回归=[Cw, ci(auc(pf, yb, E)), ci(mean(bloss(pf, yb), E))])

    # 11 个部位
    k = np.isin(G["site"], SITE11); lab = np.searchsorted(SITE11, G["site"][k]); E = draws(len(lab)); q = eleven(apply(c, G["P"][k])); n = np.array([(F["site"] == s).sum() for s in SITE11]) + 1.0; prior = np.tile(n / n.sum(), (len(lab), 1)); l = pm[k]
    both = np.where(LEFT11, n / n[LEFT11].sum() * l[:, None], n / n[~LEFT11].sum() * (1 - l[:, None])); T = {a: {i: mean(v, E) for i, v in site_items(x, lab).items()} for a, x in (("主模型", q), ("人数", prior), ("左右加人数", both))}
    R["部位"] = {"病人数": len(lab), **{a: {i: ci(v) for i, v in t.items()} for a, t in T.items()}, **{f"主模型减{a}": {i: ci(T["主模型"][i] - T[a][i]) for i in T[a]} for a in ("人数", "左右加人数")}}

    # 两条简单规则
    for name, fn in (("V2", lambda d: v2(d["ectopic"])), ("移行比", lambda d: v2(d["ectopic"]) / np.maximum(v2(d["sinus"]), 1e-6))):
        k = F["has_sinus"] | (name == "V2"); a, b = fn(F), fn(G); R[name] = dict(AUC=ci(auc(b, y, D)), 损失=ci(mean(bloss(use(one(a[k], F["left"][k]), b), y), D)), 答对=int(((use(one(a[k], F["left"][k]), b) >= .5) == y).sum()))

    # 几种训练，每折单独打分再平均
    k = np.isin(G["site"], SITE11); t = {}
    for name, ps in models.items():
        z = [{"AUC": auc(p[:, LEFT_PATCH].sum(1), y, D), **{i: mean(v, E) for i, v in site_items(eleven(p[k]), lab).items() if i != "top3"}} for p in ps]; t[name] = {i: np.mean([x[i] for x in z], 0) for i in z[0]}
    R["训练"] = {a: {i: ci(v) for i, v in b.items()} for a, b in t.items()}; R["训练减x2"] = {a: {i: ci(v - t["x2"][i]) for i, v in b.items()} for a, b in t.items() if a != "x2"} if "x2" in t else {}

    # 较有把握的一半
    i = np.argsort(-np.maximum(pm, 1 - pm), kind="stable")[: -(-len(pm) // 2)]; ok = (pm[i] >= .5) == y[i]; R["一半"] = dict(左=[int(ok[y[i]].sum()), int(y[i].sum())], 右=[int(ok[~y[i]].sum()), int((~y[i]).sum())], 全猜右=int((~y[i]).sum()))

    # 校准需要多少人
    x, z, N = logit(side_raw(F["P"])), logit(side_raw(G["P"])), len(F["left"]); R["校准人数"] = {}
    for n in [s for s in sizes if s < N] + [N]:
        rng = np.random.default_rng([20261228, n]); o = []
        while len(o) < (500 if n < N else 1):
            j = rng.choice(N, n, replace=False) if n < N else np.arange(N)
            if 0 < F["left"][j].sum() < n: o.append((bloss(use(one(x[j], F["left"][j]), z), y).mean(), bloss(np.full(len(y), F["left"][j].mean()), y).mean()))
        o = np.array(o); R["校准人数"][n] = {a: [float(v.mean()), *map(float, np.quantile(v, [.025, .975]))] for a, v in zip(("校准", "只报比例"), o.T)}
    return R
