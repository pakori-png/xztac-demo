import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from xztac.features import build_table
from xztac.simulate import simulate


def split_users(sim, seed):
    """Users, not requests, are split 50/20/30, with every scenario present in each part."""
    rng = np.random.default_rng(1000 + seed); part = {}
    groups = {}
    for u in sim["users"]: groups.setdefault(sim["plan"].get(u, ("none",))[0], []).append(u)
    for g in sorted(groups):
        us = sorted(groups[g]); rng.shuffle(us); a, b = round(.5 * len(us)), round(.7 * len(us)) if len(us) > 10 else max(round(.5 * len(us)) + 1, round(.7 * len(us)))
        for i, u in enumerate(us): part[u] = "train" if i < a else ("val" if i < b else "test")
    return part


def prepare(seed, sim=None):
    sim = sim or simulate(seed); X, _ = build_table(sim); ev = sim["events"]
    y = np.array([e["label"] for e in ev]); t = np.array([e["t"] for e in ev]); part = split_users(sim, seed)
    p = np.array([part[e["user"]] for e in ev]); ok = t >= 24 * sim["warmup"]
    return sim, X, y, {k: np.flatnonzero(ok & (p == k)) for k in ("train", "val", "test")}


def metrics(y, pred, score=None):
    from sklearn.metrics import average_precision_score, roc_auc_score
    tp, fp = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum()); fn, tn = int((~pred & (y == 1)).sum()), int((~pred & (y == 0)).sum())
    P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    d = dict(tp=tp, fp=fp, fn=fn, tn=tn, accuracy=(tp + tn) / len(y), precision=P, recall=R, f1=2 * P * R / max(P + R, 1e-12), fpr=fp / max(fp + tn, 1), fnr=1 - R)
    if score is not None: d.update(roc_auc=roc_auc_score(y, score), pr_auc=average_precision_score(y, score))
    return d
