"""Loader for the CERT Insider Threat Test Dataset (r4.2 to r6.2).

    from xztac.cert import load_cert
    sim = load_cert("path/to/r6.2", "path/to/answers", release="r6.2", max_users=300)

The result has the same form as xztac.simulate.simulate(), so the experiments run on it unchanged.
CERT has no resource sensitivity, location, MFA or patch fields; neutral values are used for these, so on
CERT only the behaviour, device-ownership and privilege parts of the risk score carry information."""
import csv, glob, os
from datetime import datetime
import numpy as np

T0 = datetime(2010, 1, 4)
FMT = "%m/%d/%Y %H:%M:%S"
hrs = lambda s: (datetime.strptime(s, FMT) - T0).total_seconds() / 3600


def _rows(path):
    if os.path.exists(path):
        csv.field_size_limit(10**9)
        with open(path, newline="", encoding="utf-8", errors="replace") as f: yield from csv.DictReader(f)


def load_cert(root, answers, release="r6.2", max_users=300, seed=0, http=False):
    bad = {}
    tag = release.lstrip("r")
    for p in glob.glob(os.path.join(answers, "**", f"{release}*.csv"), recursive=True) + glob.glob(os.path.join(answers, f"r{tag}*", "*.csv")):
        for row in csv.reader(open(p, encoding="utf-8", errors="replace")):
            if len(row) > 3: bad[row[1]] = "cert_" + os.path.basename(p).split("-")[1].split(".")[0]
    people = {}
    for p in sorted(glob.glob(os.path.join(root, "LDAP", "*.csv"))):
        for r in _rows(p): people.setdefault(r["user_id"], r)
    logon = list(_rows(os.path.join(root, "logon.csv")))
    insiders = {r["user"] for f in ("logon", "device", "file", "email") for r in _rows(os.path.join(root, f + ".csv")) if r["id"] in bad}
    rest = [u for u in sorted(people) if u not in insiders]
    keep = insiders | set(np.random.default_rng(seed).choice(rest, min(max_users, len(rest)), replace=False))
    pcs = {}
    for r in logon:
        if r["user"] in keep: pcs.setdefault(r["user"], {}).setdefault(r["pc"], 0); pcs[r["user"]][r["pc"]] += 1
    own = {u: max(c, key=c.get) for u, c in pcs.items()}
    users = {u: dict(id=u, dept=people.get(u, {}).get("department") or "Other", role="admin" if "ITAdmin" in people.get(u, {}).get("role", "") else "senior",
                     extra_depts=[], home="Lagos", start=8.5, length=8., account_age=1000, device=own.get(u, "?")) for u in keep}
    res, ev = {}, []

    def add(r, rid, action, mb, external=False, sens=2):
        res.setdefault(rid, dict(id=rid, dept="Shared", sensitivity=sens, env="on_premises"))
        mine = r["pc"] == own.get(r["user"])
        ev.append(dict(t=hrs(r["date"]), user=r["user"], resource=rid, action=action, mb=mb, device=r["pc"], managed=True, patched=True, encrypted=True, city="Lagos", vpn=False,
                       mfa=True, failed=0, external=external, label=int(r["id"] in bad), scenario=bad.get(r["id"], "")))
    for r in logon:
        if r["user"] in keep and r["activity"] == "Logon": add(r, "PC:" + r["pc"], "read", .01)
    for r in _rows(os.path.join(root, "device.csv")):
        if r["user"] in keep and r["activity"] == "Connect": add(r, "USB:" + r["pc"], "write", .01, True, 3)
    decoy = {r.get("decoy_filename") for r in _rows(os.path.join(root, "decoy_file.csv"))}
    for r in _rows(os.path.join(root, "file.csv")):
        if r["user"] in keep:
            a = r.get("activity", "File Copy"); act = dict(zip(["File Open", "File Write", "File Copy", "File Delete"], ["read", "write", "download", "delete"])).get(a, "read")
            add(r, "FILE:" + os.path.splitext(r["filename"])[1], act, max(len(r.get("content", "")), 1) / 1e6, r.get("to_removable_media") == "True" or "activity" not in r, 4 if r["filename"] in decoy else 2)
    for r in _rows(os.path.join(root, "email.csv")):
        if r["user"] in keep and r.get("activity", "Send") == "Send":
            add(r, "EMAIL", "share", float(r["size"]) / 1e6, any("@dtaa.com" not in x for x in r["to"].split(";")))
    if http:
        for r in _rows(os.path.join(root, "http.csv")):
            if r["user"] in keep and r.get("activity", "") in ("WWW Upload", "WWW Download"):
                add(r, "WEB:" + r["url"].split("/")[2], "share" if "Upload" in r["activity"] else "download", len(r.get("content", "")) / 1e6, "Upload" in r["activity"])
    ev.sort(key=lambda e: e["t"])
    plan = {}
    for e in ev:
        if e["label"]: plan.setdefault(e["user"], (e["scenario"],))
    return dict(events=ev, users=users, resources=res, plan=plan, warmup=14)
