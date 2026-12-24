"""Policy engine: R = w1 I + w2 D + w3 L + w4 B + w5 S + w6 P, each factor and R on a 0-100 scale.
Bands follow Table 2.3: 0-29 grant, 30-59 step-up and monitor, 60-79 restrict and alert, 80-100 deny and suspend."""
import numpy as np
from .features import PRIV
from .simulate import permitted

FACTORS = ["identity", "device", "location", "behaviour", "sensitivity", "privilege"]
BANDS = [(80, "DENY", "critical"), (60, "RESTRICT", "high"), (30, "STEP_UP", "moderate"), (0, "GRANT", "low")]
HOME_CITIES = {"Port Harcourt", "Lagos", "Abuja", "Enugu", "Kano"}
SENS = {1: 10, 2: 35, 3: 65, 4: 100}


def context_risks(e, user, resource, new_location=False):
    i = min(100, 50 * (not e["mfa"]) + 10 * min(e["failed"], 5) + 15 * (user["account_age"] < 30))
    d = 45 * (not e["managed"]) + 25 * (not e["patched"]) + 30 * (not e["encrypted"])
    l = min(100, 50 * (e["city"] not in HOME_CITIES) + 25 * bool(new_location) + 25 * e["vpn"])
    return i, d, l, SENS[resource["sensitivity"]], PRIV[e["action"]]


def factor_table(events, users, resources, X, behaviour):
    F = np.empty((len(events), 6))
    for k, e in enumerate(events):
        i, d, l, s, p = context_risks(e, users[e["user"]], resources[e["resource"]], X[k, 4])
        F[k] = i, d, l, behaviour[k], s, p
    return F


def rbac_ok(events, users, resources):
    return np.array([permitted(users[e["user"]], resources[e["resource"]], e["action"]) for e in events])


def abac_ok(events, users, resources):
    """Fixed attribute rules: role permission, plus device, MFA, location and hours for sensitive resources."""
    out = []
    for e in events:
        u, r = users[e["user"]], resources[e["resource"]]; ok = permitted(u, r, e["action"])
        if r["sensitivity"] >= 3:
            ok = ok and e["managed"] and e["mfa"] and e["city"] in HOME_CITIES and 6 <= e["t"] % 24 < 21
        out.append(ok and e["failed"] < 5)
    return np.array(out)


def fit_weights(F, y, allowed, n=4000, floor=.03, seed=0):
    """Choose the six weights on validation data: best F1 at R >= 60, each weight at least `floor`."""
    rng = np.random.default_rng(seed); best = (-1, None)
    for a in (np.ones(6), np.array([1, 1, 1, 8, 1, 1.])):
        for w in rng.dirichlet(a, n // 2):
            w = floor + (1 - 6 * floor) * w; pred = (F @ w >= 60) | ~allowed
            tp = (pred & (y == 1)).sum(); f1 = 2 * tp / max(pred.sum() + (y == 1).sum(), 1)
            if f1 > best[0]: best = (f1, w)
    return best[1]


def decide(score, allowed):
    if not allowed: return "DENY", "no role permission"
    for cut, d, band in BANDS:
        if score >= cut: return d, band
