"""Behavioural features, computed one request at a time from the user's own past.
The same code builds the training table and scores live requests, so the two cannot drift apart."""
import math
from collections import defaultdict, deque
import numpy as np

PRIV = dict(read=10, write=35, download=45, share=60, delete=70, configure=85, grant=100)
FEATURES = ["hour_deviation", "off_hours", "weekend", "new_device", "new_location", "new_resource",
            "resource_rarity", "requests_1h", "requests_24h_ratio", "volume_log_mb", "volume_deviation",
            "volume_24h_ratio", "sensitivity", "sensitivity_deviation", "sensitive_share_24h",
            "distinct_resources_24h", "other_department", "failed_logins_24h", "action_privilege_deviation",
            "environments_1h", "external_destination"]
PLAIN = dict(hour_deviation="the request came at an unusual time for this user", off_hours="the request was outside working hours (07:00-19:00)",
    weekend="the request was made at the weekend", new_device="the device has not been used by this user before",
    new_location="the location is new for this user", new_resource="the user has never opened this resource before",
    resource_rarity="the user rarely opens this resource", requests_1h="many requests were made within one hour",
    requests_24h_ratio="far more requests than this user's daily norm", volume_log_mb="a large amount of data was requested",
    volume_deviation="much more data than this user normally moves in one request", volume_24h_ratio="much more data than this user normally moves in a day",
    sensitivity="the resource is highly sensitive", sensitivity_deviation="the resource is more sensitive than this user's usual work",
    sensitive_share_24h="most recent requests were for sensitive resources", distinct_resources_24h="many different resources were opened in 24 hours",
    other_department="the resource belongs to another department", failed_logins_24h="there were repeated failed sign-ins in the last 24 hours",
    action_privilege_deviation="the action needs more privilege than this user normally uses",
    environments_1h="several cloud environments were used within one hour", external_destination="the data was going outside the organisation")


class _P:
    def __init__(s):
        s.n = 0; s.hsin = s.hcos = 0.; s.vm = s.vs = 0.; s.sm = s.pm = 0.
        s.dev = set(); s.loc = set(); s.res = defaultdict(int); s.recent = deque()
        s.days = set(); s.mb = 0.


class FeatureStore:
    def __init__(self, users, resources):
        self.users, self.resources, self.p = users, resources, defaultdict(_P)

    def compute(self, e):
        p, r, u = self.p[e["user"]], self.resources[e["resource"]], self.users[e["user"]]
        while p.recent and e["t"] - p.recent[0][0] > 24: p.recent.popleft()
        h = e["t"] % 24; lv = math.log1p(e["mb"]); rec = p.recent
        n24 = len(rec) + 1; mb24 = sum(x[1] for x in rec) + e["mb"]
        if p.n >= 5:
            mean = math.atan2(p.hsin, p.hcos) * 12 / math.pi
            hd = abs((h - mean + 12) % 24 - 12); sd = max(math.sqrt(p.vs / p.n), .3); vz = (lv - p.vm) / sd
            nd = max(len(p.days), 1); nr = n24 / (p.n / nd); vr = mb24 / max(p.mb / nd, 1.)
            newd, newl, newr = e["device"] not in p.dev, e["city"] not in p.loc, r["id"] not in p.res
            rar = 1 - p.res.get(r["id"], 0) / p.n; sdv = r["sensitivity"] - p.sm; pdv = PRIV[e["action"]] - p.pm
        else:
            hd = vz = sdv = pdv = 0.; nr = vr = 1.; newd = newl = newr = False; rar = .5
        last = [x for x in rec if e["t"] - x[0] <= 1]
        return np.array([hd, not 7 <= h < 19, int(e["t"] // 24) % 7 >= 5, newd, newl, newr, rar, len(last) + 1, min(nr, 20), lv, vz,
            min(vr, 50), r["sensitivity"], sdv, (sum(x[2] >= 3 for x in rec) + (r["sensitivity"] >= 3)) / n24,
            len({x[3] for x in rec} | {r["id"]}), r["dept"] not in ("Shared", u["dept"]),
            sum(x[4] for x in rec) + e["failed"], pdv, len({x[5] for x in last} | {r["env"]}), e["external"]], float)

    def update(self, e):
        p, r = self.p[e["user"]], self.resources[e["resource"]]
        a = (e["t"] % 24) * math.pi / 12; lv = math.log1p(e["mb"]); p.n += 1
        p.hsin += math.sin(a); p.hcos += math.cos(a); d = lv - p.vm; p.vm += d / p.n; p.vs += d * (lv - p.vm)
        p.sm += (r["sensitivity"] - p.sm) / p.n; p.pm += (PRIV[e["action"]] - p.pm) / p.n
        p.dev.add(e["device"]); p.loc.add(e["city"]); p.res[r["id"]] += 1; p.days.add(int(e["t"] // 24)); p.mb += e["mb"]
        p.recent.append((e["t"], e["mb"], r["sensitivity"], r["id"], e["failed"], r["env"]))


def build_table(sim):
    fs = FeatureStore(sim["users"], sim["resources"]); X = np.empty((len(sim["events"]), len(FEATURES)))
    for i, e in enumerate(sim["events"]):
        X[i] = fs.compute(e); fs.update(e)
    return X, fs
