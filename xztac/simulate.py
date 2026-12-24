"""Simulated hybrid cloud organisation: users, devices, resources, access requests.

The generator writes ordinary work, harmless irregularities (travel, overtime, new laptops,
project moves, month-end downloads) and six insider threat scenarios taken from the study's scope.
Labels are used only for training and evaluation; the policy engine never sees them.
"""
import numpy as np

DEPTS = ["Finance", "HR", "Engineering", "Sales", "Legal", "IT"]
ENVS = ["private_cloud", "public_cloud", "on_premises"]
CITIES = ["Port Harcourt", "Lagos", "Abuja", "Enugu", "Kano"]
FOREIGN = ["Accra", "London", "Dubai", "Unknown"]
SCENARIOS = ["privilege_misuse", "compromised_credentials", "abnormal_data_access",
             "unauthorised_transfer", "suspicious_login", "beyond_responsibility"]
ACTIONS = ["read", "write", "download", "share", "delete", "configure", "grant"]


def make_resources(rng):
    res = []
    for d in DEPTS + ["Shared"]:
        for k in range(12):
            res.append(dict(id=f"{d[:3].upper()}-{k+1:02d}", dept=d,
                            sensitivity=int(rng.choice([1, 2, 3, 4], p=[.6, .4, 0, 0] if d == "Shared" else [.2, .35, .3, .15])),
                            env=str(rng.choice(ENVS))))
    return res


def permitted(user, resource, action):
    """Baseline role permission (RBAC)."""
    if user["role"] == "admin":
        return resource["dept"] in ("IT", "Shared") or action in ("read", "configure", "grant")
    if action in ("configure", "grant"):
        return False
    if action == "delete" and user["role"] != "senior":
        return False
    limit = 4 if user["role"] == "senior" else 3
    return resource["dept"] in ("Shared", user["dept"], *user["extra_depts"]) and resource["sensitivity"] <= limit


def make_users(rng, n, resources):
    users = []
    for i in range(n):
        dept = DEPTS[i % len(DEPTS)]
        role = "admin" if dept == "IT" and rng.random() < .5 else ("senior" if rng.random() < .3 else "staff")
        u = dict(id=f"U{i+1:03d}", dept=dept, role=role, extra_depts=[],
                 home=str(rng.choice(CITIES, p=[.5, .2, .15, .1, .05])), start=float(rng.normal(8.6, .8)),
                 length=float(rng.normal(8.2, .7)), mu_mb=float(rng.normal(1.2, .6)), rate=float(rng.gamma(9, .6)),
                 account_age=int(rng.integers(20, 2500)), device=f"D{i+1:03d}", patched=bool(rng.random() < .9),
                 managed=bool(rng.random() < .95))
        if rng.random() < .1:
            u["extra_depts"] = [str(rng.choice([d for d in DEPTS if d != dept]))]
        ok = [r for r in resources if permitted(u, r, "read")]
        pick = rng.choice(len(ok), size=min(8, len(ok)), replace=False)
        u["usual"] = [ok[j] for j in pick]
        u["pref"] = rng.dirichlet(np.ones(len(pick)) * 1.2)
        users.append(u)
    return users


def _base(rng, u, day):
    hour = u["start"] + rng.random() * u["length"]
    r = u["usual"][rng.choice(len(u["usual"]), p=u["pref"])]
    if u["role"] == "admin":
        a = str(rng.choice(["read", "write", "download", "configure", "grant"], p=[.55, .15, .1, .17, .03]))
    elif u["role"] == "senior":
        a = str(rng.choice(["read", "write", "download", "share", "delete"], p=[.56, .2, .16, .06, .02]))
    else:
        a = str(rng.choice(["read", "write", "download", "share"], p=[.6, .21, .15, .04]))
    if not permitted(u, r, a):
        a = "read"
    return dict(t=day * 24 + hour, user=u["id"], resource=r["id"], action=a,
                mb=float(np.exp(rng.normal(u["mu_mb"] + (1. if a == "download" else 0), .9))),
                device=u["device"], managed=u["managed"], patched=u["patched"], encrypted=True,
                city=u["home"], vpn=bool(rng.random() < .05), mfa=bool(rng.random() < .97),
                failed=int(rng.random() < .04) * int(rng.integers(1, 3)),
                external=bool(a == "share" and rng.random() < .3), label=0, scenario="")


def simulate(seed=0, n_users=300, days=90, insiders_per_scenario=8, warmup=14):
    rng = np.random.default_rng(seed)
    resources = make_resources(rng)
    users = make_users(rng, n_users, resources)
    by_role = {r: [u for u in users if u["role"] == r] for r in ("admin", "senior", "staff")}
    chosen, plan = set(), {}
    for s in SCENARIOS:
        pool = by_role["admin"] + by_role["senior"] if s == "privilege_misuse" else users
        pool = [u for u in pool if u["id"] not in chosen]
        for j in rng.choice(len(pool), size=insiders_per_scenario, replace=False):
            u = pool[j]; chosen.add(u["id"])
            start = int(rng.integers(30, days - 12))
            plan[u["id"]] = (s, start, start + int(rng.integers(3, 11)), float(rng.uniform(.3, 1)))
    ev = []
    for u in users:
        # harmless irregularities, given to every user at the same rates
        travel = [(int(a), int(a) + int(rng.integers(2, 6)), str(rng.choice(CITIES + FOREIGN[:3])))
                  for a in rng.integers(0, days, rng.poisson(.5))]
        overtime = [(int(a), int(a) + int(rng.integers(1, 5))) for a in rng.integers(0, days, rng.poisson(.8))]
        laptop = int(rng.integers(0, days)) if rng.random() < .15 else None
        project = int(rng.integers(0, days)) if rng.random() < .15 else None
        if project is not None:
            ok = [r for r in resources if permitted(u, r, "read") and r not in u["usual"]]
            newres = [ok[j] for j in rng.choice(len(ok), size=min(4, len(ok)), replace=False)] if ok else []
        for day in range(days):
            wd = day % 7 < 5
            if rng.random() < (.93 if wd else .06):
                for _ in range(rng.poisson(u["rate"])):
                    e = _base(rng, u, day)
                    for a, b, c in travel:
                        if a <= day < b:
                            e["city"], e["vpn"] = c, bool(rng.random() < .6)
                    if any(a <= day < b for a, b in overtime) and rng.random() < .4:
                        e["t"] = day * 24 + 18 + rng.random() * 5
                    if laptop is not None and day >= laptop:
                        e["device"] = u["device"] + "b"
                    if project is not None and day >= project and newres and rng.random() < .4:
                        r = newres[rng.integers(len(newres))]; e["resource"] = r["id"]
                        if not permitted(u, r, e["action"]): e["action"] = "read"
                    if day % 30 >= 27 and rng.random() < .15:
                        e["action"], e["mb"] = "download", e["mb"] * float(rng.uniform(4, 25))
                    if rng.random() < .004:
                        e["resource"] = resources[rng.integers(len(resources))]["id"]
                    if rng.random() < .01:
                        e.update(device=f"P-{u['id']}", managed=False, patched=bool(rng.random() < .6), encrypted=bool(rng.random() < .5))
                    ev.append(e)
            if u["id"] in plan:
                s, a, b, k = plan[u["id"]]
                if a <= day < b:
                    ev += [_malicious(rng, u, day, s, k, resources) for _ in range(rng.poisson(1.5 + 5 * k))]
    ev.sort(key=lambda e: e["t"])
    return dict(events=ev, users={u["id"]: u for u in users}, resources={r["id"]: r for r in resources},
                plan=plan, warmup=warmup)


def _malicious(rng, u, day, s, k, resources):
    """k in [0.3, 1] is how blatant the insider is; every sign appears only with some probability."""
    e = _base(rng, u, day); e["label"], e["scenario"] = 1, s
    R = lambda f: (lambda c: c[rng.integers(len(c))]["id"] if c else e["resource"])([r for r in resources if f(r)])
    hit = lambda p: rng.random() < p * k
    late = lambda: day * 24 + float(rng.choice([rng.uniform(0, 5), rng.uniform(19, 24)]))
    if s == "privilege_misuse":
        acts = ["configure", "grant"] if u["role"] == "admin" else ["delete", "download"]
        e["action"] = str(rng.choice(acts)); e["resource"] = R(lambda r: r["sensitivity"] >= 3 and permitted(u, r, e["action"]))
        if hit(.6): e["t"] = late()
    elif s == "compromised_credentials":
        if hit(.9): e.update(device=f"X-{u['id']}", managed=False, patched=False, encrypted=bool(rng.random() < .4))
        if hit(.9): e.update(city=str(rng.choice(FOREIGN)), vpn=bool(rng.random() < .6))
        if hit(.6): e["t"] = late()
        if hit(.6): e["mfa"] = False
        if hit(.6): e["failed"] = int(rng.integers(2, 7))
        if hit(.8): e["resource"] = R(lambda r: permitted(u, r, "read"))
        if hit(.6): e["action"] = "download"; e["mb"] *= float(rng.uniform(1, 10))
    elif s == "abnormal_data_access":
        e["resource"] = R(lambda r: permitted(u, r, "read") and r["sensitivity"] >= 2)
        e["action"] = str(rng.choice(["read", "download"])); e["mb"] *= float(rng.uniform(1, 1 + 8 * k))
        if hit(.4): e["t"] = late()
    elif s == "unauthorised_transfer":
        e["action"] = str(rng.choice(["download", "share"])); e["external"] = bool(rng.random() < .3 + .6 * k)
        e["mb"] *= float(rng.uniform(2, 2 + 40 * k))
        if hit(.5): e["t"] = late()
        if hit(.7): e["resource"] = R(lambda r: permitted(u, r, "read") and r["sensitivity"] >= 3)
    elif s == "suspicious_login":
        e["failed"] = int(rng.integers(1, 3 + int(6 * k)))
        if hit(.7): e["t"] = late()
        if hit(.5): e["mfa"] = False
        if hit(.5): e["vpn"] = True
        if hit(.5): e["city"] = str(rng.choice(CITIES + FOREIGN))
    else:
        e["resource"] = R(lambda r: r["dept"] not in ("Shared", u["dept"], *u["extra_depts"]) and r["sensitivity"] >= 3)
        e["action"] = str(rng.choice(["read", "download"]))
        if hit(.4): e["t"] = late()
    return e
