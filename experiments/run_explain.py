"""LIME with its default sampling against sampling around the request itself, and latency on an otherwise idle machine."""
import os, sys
import numpy as np, pandas as pd
from common import prepare
from xztac.engine import BehaviourModel, Explainer, ZeroTrustService
from xztac.features import FeatureStore
from xztac.policy import FACTORS, factor_table, rbac_ok
OUT = sys.argv[1]; W = pd.read_csv(OUT + "/access_weights.csv").set_index("seed"); rows, lat = [], []
top = lambda v, k: set(np.argsort(-v)[:k]); jac = lambda a, b: len(a & b) / len(a | b)
for seed in W.index:
    sim, X, y, ix = prepare(seed); ev, U, R, te = sim["events"], sim["users"], sim["resources"], ix["test"]; m = BehaviourModel(seed).fit(X[ix["train"]], y[ix["train"]]); w = W.loc[seed, FACTORS].to_numpy(float)
    tev = [ev[i] for i in te]; s = factor_table(tev, U, R, X[te], m.risk(X[te])) @ w; ok = rbac_ok(tev, U, R)
    hit = np.random.default_rng(seed).permutation(np.flatnonzero((y[te] == 1) & (s >= 60) & ok))[:20]; A = m.augment(X[te][hit]); b0 = 100 * m.rf.predict_proba(A)[:, 1]
    for mode in (False, True):
        x = Explainer(m, mode); sv = x.shap_values(A)
        for i in range(len(hit)):
            l1, r2 = x.lime_values(A[i]); l2, _ = x.lime_values(A[i]); z = A[i].copy(); j = list(top(l1, 3)); z[j] = m.median[j]
            rows.append(dict(seed=seed, local=mode, r2=r2, stability=jac(top(l1, 5), top(l2, 5)), shap_overlap=jac(top(sv[i], 5), top(l1, 5)), drop3=b0[i] - 100 * m.rf.predict_proba(z[None])[0, 1]))
    if seed <= 3:
        def fresh(e_):
            fs = FeatureStore(U, R)
            for e in ev:
                if e["t"] < 24 * 60: fs.update(e)
            return ZeroTrustService(m, w, U, R, fs, e_)
        pick = np.random.default_rng(seed).choice(te, 300, replace=False)
        for mode in ("off", "shap", "lime"):
            z = fresh(mode != "off"); q = [ev[i] for i in pick[:300 if mode != "lime" else 100]]
            for e in q[:5]: z.request(e, lime=mode == "lime", learn=False)
            for e in q: o = z.request(e, lime=mode == "lime", learn=False); lat.append(dict(seed=seed, mode=mode, total_ms=o["total_ms"]))
    print(seed, flush=True)
pd.DataFrame(rows).to_csv(OUT + "/explain_lime.csv", index=False); pd.DataFrame(lat).to_csv(OUT + "/latency_idle.csv", index=False)
