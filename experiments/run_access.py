"""Main evaluation: 10 independently simulated organisations. Writes results/access_*.csv and .json."""
import json, os, sys, time, resource
import numpy as np, pandas as pd
from common import metrics, prepare
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xztac.adapters import from_native, to_native
from xztac.engine import ALL, BehaviourModel, Explainer, ZeroTrustService
from xztac.features import FEATURES, FeatureStore
from xztac.policy import FACTORS, abac_ok, factor_table, fit_weights, rbac_ok
from xztac.simulate import ENVS, SCENARIOS

SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 10
OUT = sys.argv[2] if len(sys.argv) > 2 else "results"; os.makedirs(OUT, exist_ok=True)
EXPECT = dict(privilege_misuse={"action_privilege_deviation", "sensitivity", "sensitivity_deviation", "off_hours", "hour_deviation"},
    compromised_credentials={"new_device", "new_location", "failed_logins_24h", "off_hours", "hour_deviation", "new_resource"},
    abnormal_data_access={"new_resource", "resource_rarity", "distinct_resources_24h", "volume_deviation", "requests_24h_ratio", "volume_24h_ratio", "sensitivity_deviation"},
    unauthorised_transfer={"external_destination", "volume_log_mb", "volume_deviation", "volume_24h_ratio", "off_hours", "hour_deviation"},
    suspicious_login={"failed_logins_24h", "off_hours", "hour_deviation", "new_location"},
    beyond_responsibility={"other_department", "new_resource", "resource_rarity", "sensitivity", "sensitivity_deviation"})
systems, models, scen, env, wts, xai, abl, loso, bands, lat = ([] for _ in range(10))
sub = lambda ev, ix: [ev[i] for i in ix]
for seed in range(1, SEEDS + 1):
    t0 = time.time(); sim, X, y, ix = prepare(seed); ev, U, Rz = sim["events"], sim["users"], sim["resources"]; tr, va, te = ix["train"], ix["val"], ix["test"]
    ok = {k: rbac_ok(sub(ev, ix[k]), U, Rz) for k in ("val", "test")}; yt = y[te]
    F = lambda k, b: factor_table(sub(ev, ix[k]), U, Rz, X[ix[k]], b)
    t1 = time.time(); m = BehaviourModel(seed).fit(X[tr], y[tr]); fit_s = time.time() - t1
    def zt(risk):
        w = fit_weights(F("val", risk(X[va])), y[va], ok["val"]); s = F("test", risk(X[te])) @ w; return w, s, (s >= 60) | ~ok["test"]
    w, s, pred = zt(m.risk); wts.append(dict(seed=seed, **dict(zip(FACTORS, w))))
    sc = np.where(ok["test"], s, 100.)
    # non-explainable Zero Trust: same policy engine around an opaque neural network
    nn = make_pipeline(StandardScaler(), MLPClassifier((64, 32), early_stopping=True, max_iter=60, random_state=seed)).fit(m.augment(X[tr]), y[tr])
    _, s_nn, p_nn = zt(lambda Z: 100 * nn.predict_proba(m.augment(Z))[:, 1]); _, s_cx, p_cx = zt(lambda Z: np.zeros(len(Z)))
    ab = ~abac_ok(sub(ev, te), U, Rz)
    P = {"RBAC": ~ok["test"], "ABAC": ab, "Zero Trust, rules only": p_cx, "Zero Trust, neural network (non-explainable)": p_nn, "Proposed system": pred}
    S = {"Zero Trust, rules only": s_cx, "Zero Trust, neural network (non-explainable)": s_nn, "Proposed system": s}
    scen_t = np.array([e["scenario"] for e in sub(ev, te)]); env_t = np.array([Rz[e["resource"]]["env"] for e in sub(ev, te)]); usr = np.array([e["user"] for e in sub(ev, te)])
    for k, p in P.items():
        systems.append(dict(seed=seed, system=k, n=len(te), insiders=len(set(usr[yt == 1])), insiders_caught=len(set(usr[(yt == 1) & p])), **metrics(yt, p, np.where(ok["test"], S[k], 100.) if k in S else p.astype(float))))
        for q in SCENARIOS: scen.append(dict(seed=seed, system=k, scenario=q, n=int((scen_t == q).sum()), caught=int((p & (scen_t == q)).sum())))
    for q in ENVS: z = env_t == q; env.append(dict(seed=seed, env=q, **metrics(yt[z], pred[z])))
    band = np.where(~ok["test"] | (s >= 80), "deny", np.where(s >= 60, "restrict", np.where(s >= 30, "step_up", "grant")))
    for lab in (0, 1): bands.append(dict(seed=seed, label=lab, n=int((yt == lab).sum()), **{b: int(((band == b) & (yt == lab)).sum()) for b in ("grant", "step_up", "restrict", "deny")}))
    # behaviour model against other classifiers; cut-off chosen on validation F1
    A = {k: m.augment(X[v]) for k, v in ix.items()}
    cand = {"Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)), "Decision Tree": DecisionTreeClassifier(max_depth=12, min_samples_leaf=5, class_weight="balanced", random_state=seed),
            "Gradient Boosting": HistGradientBoostingClassifier(class_weight="balanced", random_state=seed)}
    prob = {k: (lambda c: (c.predict_proba(A["val"])[:, 1], c.predict_proba(A["test"])[:, 1]))(c.fit(A["train"], y[tr])) for k, c in cand.items()}
    prob["Neural Network"] = nn.predict_proba(A["val"])[:, 1], nn.predict_proba(A["test"])[:, 1]; prob["Isolation Forest alone"] = A["val"][:, -1], A["test"][:, -1]
    prob["Isolation Forest + Random Forest (selected)"] = m.risk(X[va]) / 100, m.risk(X[te]) / 100
    m0 = BehaviourModel(seed, use_iso=False).fit(X[tr], y[tr]); prob["Random Forest alone"] = m0.risk(X[va]) / 100, m0.risk(X[te]) / 100
    for k, (pv, pt) in prob.items():
        cs = np.quantile(pv, np.linspace(.9, .9995, 200)); c = max(cs, key=lambda c: metrics(y[va], pv >= c)["f1"]); models.append(dict(seed=seed, model=k, **metrics(yt, pt >= c, pt)))
    # ablation of the risk score
    for nme, drop in (("full score", []), ("without identity, device and location", [0, 1, 2]), ("without sensitivity and privilege", [4, 5]), ("without behaviour", [3])):
        keep = [j for j in range(6) if j not in drop]; Fv, Ft = F("val", m.risk(X[va])).copy(), F("test", m.risk(X[te])).copy(); Fv[:, drop] = 0; Ft[:, drop] = 0
        ww = fit_weights(Fv, y[va], ok["val"]); abl.append(dict(seed=seed, variant=nme, **metrics(yt, (Ft @ ww >= 60) | ~ok["test"])))
    # unseen scenario: remove one scenario from training and validation, test on it
    if seed <= 5:
        st = np.array([e["scenario"] for e in ev])
        for q in SCENARIOS:
            a, v = tr[st[tr] != q], va[st[va] != q]; mq = BehaviourModel(seed).fit(X[a], y[a]); okv = rbac_ok(sub(ev, v), U, Rz)
            wq = fit_weights(factor_table(sub(ev, v), U, Rz, X[v], mq.risk(X[v])), y[v], okv); pq = (F("test", mq.risk(X[te])) @ wq >= 60) | ~ok["test"]; z = scen_t == q
            loso.append(dict(seed=seed, scenario=q, n=int(z.sum()), unseen=int((pq & z).sum()), seen=int((pred & z).sum()), fp_unseen=int((pq & (yt == 0)).sum())))
    # explanations, on malicious requests the system stopped through its score
    x = Explainer(m); hit = np.flatnonzero((yt == 1) & (s >= 60) & ok["test"]); rng = np.random.default_rng(seed); hit = rng.permutation(hit)[:60]
    At = A["test"][hit]; sv = x.shap_values(At); b0 = 100 * m.rf.predict_proba(At)[:, 1]; base = 100 * np.ravel(x.shap.expected_value)[1]
    top = lambda v, k: set(np.argsort(-v)[:k]); jac = lambda a, b: len(a & b) / len(a | b)
    for i in range(len(hit)):
        def drop(js): z = At[i].copy(); z[list(js)] = m.median[list(js)]; return z
        rs = [rng.choice(len(ALL), 3, replace=False) for _ in range(10)]; bb = 100 * m.rf.predict_proba(np.array([drop(top(sv[i], 3))] + [drop(r) for r in rs]))[:, 1]
        row = dict(seed=seed, scenario=scen_t[hit[i]], b=b0[i], additivity_error=abs(base + sv[i].sum() - b0[i]), drop_top3=b0[i] - bb[0], drop_random3=b0[i] - bb[1:].mean(),
                   expected_in_top3=len({ALL[j] for j in top(sv[i], 3)} & EXPECT[scen_t[hit[i]]]), expected_size=len(EXPECT[scen_t[hit[i]]]))
        nz = At[i] + rng.normal(0, .02, len(ALL)) * At[i]; row["shap_stability"] = jac(top(sv[i], 5), top(x.shap_values(nz[None])[0], 5))
        if i < 20:
            l1, r2 = x.lime_values(At[i]); l2, _ = x.lime_values(At[i]); row.update(lime_r2=r2, lime_stability=jac(top(l1, 5), top(l2, 5)), shap_lime=jac(top(sv[i], 5), top(l1, 5)), drop_lime3=b0[i] - 100 * m.rf.predict_proba(drop(top(l1, 3))[None])[0, 1])
        xai.append(row)
    if seed == 1:
        import joblib; os.makedirs("models", exist_ok=True)
        joblib.dump(dict(iso=m.iso, rf=m.rf, bg=m.bg, median=m.median, weights=w), "models/xztac.joblib", compress=3)
    # latency, enforcement across environments and counterfactuals: replay through the live service
    if seed <= 3:
        def fresh(explain):
            fs = FeatureStore(U, Rz); cut = 24 * 60
            for e in ev:
                if e["t"] < cut: fs.update(e)
            return ZeroTrustService(m, w, U, Rz, fs, explain)
        pick = rng.choice(te, 300, replace=False); mal = rng.choice(te[yt == 1], 100, replace=False)
        for mode in ("off", "shap", "lime"):
            sv_ = fresh(mode != "off"); q = [ev[i] for i in pick[: 300 if mode != "lime" else 100]]
            sv_.request(q[0], lime=mode == "lime", learn=False)
            for e in q: o = sv_.request(e, lime=mode == "lime", learn=False); lat.append(dict(seed=seed, mode=mode, decision_ms=o["decision_ms"], total_ms=o["total_ms"]))
        sv_ = fresh(True); same = differ = cf = cfn = safe = 0
        for i in np.r_[pick, mal]:
            o = [sv_.request(from_native(to_native(ev[i], q), q), learn=False) for q in ENVS]; g = len({(z["decision"], z["score"]) for z in o}) == 1; same += g; differ += not g
            if o[0]["decision"] != "GRANT" and o[0]["allowed_by_role"]: cfn += 1; cf += o[0]["change"] is not None
            n = to_native(ev[i], "public_cloud"); n.pop("device"); n["userIdentity"].pop("mfaAuthenticated"); z = sv_.request(from_native(n, "public_cloud"), learn=False); safe += z["score"] >= o[0]["score"] - .05
        wts[-1].update(env_same=same, env_differ=differ, cf_found=cf, cf_total=cfn, missing_not_lower=safe)
    wts[-1].update(fit_s=fit_s, rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, events=len(ev), malicious=int(y.sum()), n_train=len(tr), n_val=len(va), n_test=len(te), mal_train=int(y[tr].sum()), mal_test=int(yt.sum()))
    print(seed, round(time.time() - t0), "s", {k: round(metrics(yt, p)["f1"], 3) for k, p in P.items()}, np.round(w, 2), flush=True)
    for n_, d in dict(systems=systems, models=models, scenarios=scen, environments=env, weights=wts, explanations=xai, ablation=abl, unseen=loso, bands=bands, latency=lat).items(): pd.DataFrame(d).to_csv(f"{OUT}/access_{n_}.csv", index=False)
