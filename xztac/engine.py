"""Behaviour model, explanations and the end-to-end decision service."""
import time
import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from .features import FEATURES, PLAIN, FeatureStore
from .policy import FACTORS, context_risks, decide
from .simulate import permitted

ALL = FEATURES + ["isolation_score"]
BINARY = {"off_hours", "weekend", "new_device", "new_location", "new_resource", "other_department", "external_destination"}
PLAIN = {**PLAIN, "isolation_score": "the overall pattern does not look like normal activity"}


class BehaviourModel:
    """Isolation Forest (learns normal activity) feeding a Random Forest (learns known insider signs)."""
    def __init__(self, seed=0, trees=150, use_iso=True, n_jobs=2):
        self.use_iso = use_iso
        self.iso = IsolationForest(n_estimators=100, random_state=seed, n_jobs=n_jobs)
        self.rf = RandomForestClassifier(trees, max_depth=12, min_samples_leaf=5, class_weight="balanced_subsample", random_state=seed, n_jobs=n_jobs)

    def augment(self, X):
        return np.column_stack([X, -self.iso.score_samples(X)]) if self.use_iso else X

    def fit(self, X, y):
        if self.use_iso: self.iso.fit(X[y == 0])
        self.bg = self.augment(X)[np.random.default_rng(0).choice(len(X), min(3000, len(X)), replace=False)]
        self.median = np.median(self.bg, axis=0)
        self.rf.fit(self.augment(X), y); return self

    def risk(self, X): return 100 * self.rf.predict_proba(self.augment(X))[:, 1]


class Explainer:
    def __init__(self, model, lime_local=True):
        import shap
        from lime.lime_tabular import LimeTabularExplainer
        self.m = model; self.names = ALL if model.use_iso else FEATURES
        self.shap = shap.TreeExplainer(model.rf)
        self.lime = LimeTabularExplainer(model.bg, feature_names=self.names, class_names=["normal", "suspicious"], discretize_continuous=False,
                                         sample_around_instance=lime_local, random_state=0)

    def shap_values(self, A):
        v = np.asarray(self.shap.shap_values(A, check_additivity=False))
        v = v[1] if v.shape[0] == 2 and v.ndim == 3 and v.shape[2] == len(self.names) else v[..., 1]
        return 100 * v

    def lime_values(self, a, samples=1000):
        ex = self.lime.explain_instance(a, self.m.rf.predict_proba, num_features=len(self.names), num_samples=samples, labels=(1,))
        w = np.zeros(len(self.names))
        for j, c in ex.as_map()[1]: w[j] = c * (a[j] - ex_mean(self.lime, j)) / ex_sd(self.lime, j)
        return 100 * w, ex.score


def ex_mean(l, j): return l.scaler.mean_[j]
def ex_sd(l, j): return l.scaler.scale_[j] or 1.


class ZeroTrustService:
    """Policy decision point: call request(event) for every access, whatever environment it comes from."""
    def __init__(self, model, weights, users, resources, store=None, explain=True):
        self.model, self.w = model, np.asarray(weights); self.users, self.resources = users, resources
        self.store = store or FeatureStore(users, resources); self.x = Explainer(model) if explain else None
        for f in (model.rf, model.iso): f.n_jobs = 1

    def request(self, e, lime=False, learn=True):
        t0 = time.perf_counter(); u, r = self.users[e["user"]], self.resources[e["resource"]]
        x = self.store.compute(e); A = self.model.augment(x[None]); b = 100 * self.model.rf.predict_proba(A)[0, 1]
        i, d, l, s, p = context_risks(e, u, r, x[4]); f = np.array([i, d, l, b, s, p]); pts = self.w * f
        score = float(pts.sum()); ok = permitted(u, r, e["action"]); dec, band = decide(score, ok)
        out = dict(decision=dec, band=band, score=round(score, 1), allowed_by_role=bool(ok),
                   factors={k: dict(risk=round(float(a), 1), weight=round(float(w), 3), points=round(float(q), 1)) for k, a, w, q in zip(FACTORS, f, self.w, pts)})
        out["decision_ms"] = 1000 * (time.perf_counter() - t0)
        if self.x: out.update(self.explain(e, x, A, out, lime))
        out["total_ms"] = 1000 * (time.perf_counter() - t0)
        if learn and dec in ("GRANT", "STEP_UP"): self.store.update(e)
        return out

    def explain(self, e, x, A, out, lime):
        sv = self.x.shap_values(A)[0]; order = np.argsort(-sv); wb = self.w[3]
        top = [dict(feature=ALL[j], value=round(float(A[0, j]), 2), points=round(float(wb * sv[j]), 1), text=PLAIN[ALL[j]]) for j in order[:8]
               if wb * sv[j] >= 1 and not (ALL[j] in BINARY and A[0, j] == 0)][:5]
        res = dict(shap={ALL[j]: round(float(sv[j]), 2) for j in range(len(sv))}, reasons=top, text=self.sentence(e, out, top), change=self.counterfactual(e, x, out))
        if lime:
            v, r2 = self.x.lime_values(A[0]); res["lime_reasons"] = [PLAIN[ALL[j]] for j in np.argsort(-v)[:6] if v[j] >= 1 and not (ALL[j] in BINARY and A[0, j] == 0)][:3]; res["lime"] = {ALL[j]: round(float(v[j]), 2) for j in range(len(v))}; res["lime_r2"] = round(float(r2), 2)
        return res

    def sentence(self, e, out, top):
        verb = dict(GRANT="Access was granted", STEP_UP="Extra authentication is required", RESTRICT="Access was restricted and an administrator was alerted", DENY="Access was denied")[out["decision"]]
        why = []
        if not out["allowed_by_role"]: return verb + " because the user's role does not permit this action on this resource."
        f = out["factors"]
        if out["decision"] == "GRANT":
            noted = [t["text"] for t in top[:2]] if f["behaviour"]["risk"] >= 15 else []
            return f"Access was granted because the risk ({out['score']:.1f} of 100) is below 30." + (" Noted for monitoring: " + "; ".join(noted) + "." if noted else "")
        if f["identity"]["risk"] >= 40: why.append("the sign-in was weak (no second factor or repeated failures)")
        if f["device"]["risk"] >= 40: why.append("the device is not managed or not up to date")
        if f["location"]["risk"] >= 40: why.append("the location is unusual or hidden")
        if f["behaviour"]["risk"] >= 25: why += [t["text"] for t in top[:3]]
        if not why: why = ["the resource and action are sensitive"]
        return f"{verb} (risk {out['score']:.1f} of 100) because " + "; ".join(why) + "."

    def counterfactual(self, e, x, out):
        """Smallest set of changes a legitimate user could make that lowers the decision band."""
        if out["decision"] == "GRANT" or not out["allowed_by_role"]: return None
        opts = dict()
        if not e["mfa"]: opts["complete multi-factor authentication"] = dict(mfa=True)
        if not (e["managed"] and e["patched"] and e["encrypted"]): opts["use a managed, updated and encrypted device"] = dict(managed=True, patched=True, encrypted=True, device=self.users[e["user"]]["device"])
        if e["city"] not in self.store.p[e["user"]].loc or e["vpn"]: opts["connect from the usual location without a VPN"] = dict(city=self.users[e["user"]]["home"], vpn=False)
        if not 7 <= e["t"] % 24 < 19: opts["repeat the request in working hours"] = dict(t=e["t"] // 24 * 24 + 10)
        if e["mb"] > 20: opts["request a smaller amount of data"] = dict(mb=3.)
        if e["external"]: opts["keep the data inside the organisation"] = dict(external=False)
        from itertools import combinations
        rank = ["GRANT", "STEP_UP", "RESTRICT", "DENY"]; now = rank.index(out["decision"]); u, r = self.users[e["user"]], self.resources[e["resource"]]
        for n in (1, 2, 3):
            cands = [(c, {**e, **{k: v for o in c for k, v in opts[o].items()}}) for c in combinations(opts, n)]
            if not cands: break
            Xs = np.array([self.store.compute(z) for _, z in cands]); B = 100 * self.model.rf.predict_proba(self.model.augment(Xs))[:, 1]; best = None
            for (c, z), xx, b in zip(cands, Xs, B):
                i, d, l, s, p = context_risks(z, u, r, xx[4]); sc = float(self.w @ [i, d, l, b, s, p])
                if rank.index(decide(sc, True)[0]) < now and (best is None or sc < best[1]): best = (c, sc)
            if best: return dict(steps=list(best[0]), new_score=round(best[1], 1), new_decision=decide(best[1], True)[0])
        return None
