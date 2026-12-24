"""Web prototype: sign-in with a second factor, device check, access requests, explanations, admin console, audit trail."""
import copy, hashlib, json, os, secrets, sqlite3, time
from datetime import datetime
from functools import wraps
import joblib, numpy as np
from flask import Flask, abort, flash, g, redirect, render_template, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash
from xztac.adapters import from_native, to_native
from xztac.engine import BehaviourModel, ZeroTrustService
from xztac.features import PLAIN, FeatureStore
from xztac.simulate import ACTIONS, CITIES, FOREIGN, simulate

HERE = os.path.dirname(os.path.abspath(__file__)); MODEL = os.path.join(HERE, "models", "xztac.joblib")
app = Flask(__name__); app.secret_key = os.environ.get("SECRET_KEY") or secrets.token_hex(32)
if os.environ.get("SPACE_ID"):  # Hugging Face shows the app inside a frame, so the sign-in cookie must be allowed there
    app.config.update(SESSION_COOKIE_SAMESITE="None", SESSION_COOKIE_SECURE=True, SESSION_COOKIE_PARTITIONED=True)
DB = os.environ.get("XZTAC_DB", os.path.join(HERE, "xztac.db"))
DEMO = [("ada", "staff"), ("bola", "senior"), ("chidi", "admin")]


def build_service():
    """Organisation 1 of the experiments, with 60 days of ordinary activity already learnt."""
    sim = simulate(1); d = joblib.load(MODEL); m = BehaviourModel.__new__(BehaviourModel); m.use_iso = True
    m.iso, m.rf, m.bg, m.median = d["iso"], d["rf"], d["bg"], d["median"]
    fs = FeatureStore(sim["users"], sim["resources"])
    for e in sim["events"]:
        if e["t"] < 60 * 24 and not e["label"]: fs.update(e)
    names = {}
    for name, role in DEMO:
        u = next(u for u in sim["users"].values() if u["role"] == role and u["id"] not in sim["plan"] and u["id"] not in names.values() and u["managed"] and u["patched"] and u["account_age"] > 60 and u["home"] == "Port Harcourt" and fs.p[u["id"]].n > 150)
        names[name] = u["id"]
    return sim, ZeroTrustService(m, d["weights"], sim["users"], sim["resources"], fs), names


SIM, ZT, NAMES = build_service(); R, U = SIM["resources"], SIM["users"]


def db():
    if "db" not in g: g.db = sqlite3.connect(DB); g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close(_=None):
    if "db" in g: g.pop("db").close()


def init_db():
    c = sqlite3.connect(DB)
    c.executescript("""create table if not exists account(name text primary key, pw text, uid text, is_admin int, suspended int default 0, failed int default 0);
    create table if not exists audit(id integer primary key, at text, name text, event text, result text, prev text, hash text, review text);""")
    pw = os.environ.get("DEMO_PASSWORD", "ZeroTrust-Demo")
    for n, uid in NAMES.items(): c.execute("insert or ignore into account(name,pw,uid,is_admin) values(?,?,?,0)", (n, generate_password_hash(pw), uid))
    c.execute("insert or ignore into account(name,pw,uid,is_admin) values('secadmin',?,null,1)", (generate_password_hash(pw),)); c.commit(); c.close()


init_db()
digest = lambda prev, *x: hashlib.sha256((prev + "|" + "|".join(x)).encode()).hexdigest()


def audit(name, event, result):
    c = db(); c.execute("begin immediate"); last = c.execute("select hash from audit order by id desc limit 1").fetchone(); prev = last["hash"] if last else "0" * 64
    at, a, b = datetime.now().isoformat(timespec="seconds"), json.dumps(event, sort_keys=True), json.dumps(result, sort_keys=True)
    i = c.execute("insert into audit(at,name,event,result,prev,hash) values(?,?,?,?,?,?)", (at, name, a, b, prev, digest(prev, at, name, a, b))).lastrowid; c.commit(); return i


def verify():
    prev = "0" * 64
    for r in db().execute("select * from audit order by id"):
        if r["prev"] != prev or r["hash"] != digest(prev, r["at"], r["name"], r["event"], r["result"]): return False, r["id"]
        prev = r["hash"]
    return True, None


def account(): return db().execute("select * from account where name=?", (session.get("name", ""),)).fetchone()


def need(admin=False):
    def deco(f):
        @wraps(f)
        def w(*a, **k):
            acc = account()
            if not acc or acc["suspended"]: session.clear(); return redirect(url_for("login"))
            if admin and not acc["is_admin"]: abort(403)
            g.acc = acc; return f(*a, **k)
        return w
    return deco


@app.before_request
def csrf():
    session.setdefault("csrf", secrets.token_hex(16))
    if request.method == "POST" and not secrets.compare_digest(request.form.get("csrf", ""), session["csrf"]): abort(400)


@app.route("/", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        n = request.form["name"].strip().lower(); acc = db().execute("select * from account where name=?", (n,)).fetchone()
        if acc and acc["suspended"]: flash("This account is suspended. A security administrator must restore it.")
        elif acc and check_password_hash(acc["pw"], request.form["password"]):
            tok = session["csrf"]; session.clear(); session.update(csrf=tok, name=n, mfa=bool(acc["is_admin"]), code=f"{secrets.randbelow(10**6):06d}", failed=acc["failed"])
            db().execute("update account set failed=0 where name=?", (n,)); db().commit()
            return redirect(url_for("admin" if acc["is_admin"] else "mfa"))
        else:
            if acc: db().execute("update account set failed=failed+1 where name=?", (n,)); db().commit()
            flash("Wrong name or password.")
    return render_template("login.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        n, pw = request.form["name"].strip().lower(), request.form["password"]
        if not (n.isalnum() and 3 <= len(n) <= 20) or len(pw) < 10: flash("Use 3-20 letters or digits for the name and at least 10 characters for the password.")
        elif db().execute("select 1 from account where name=?", (n,)).fetchone(): flash("That name is taken.")
        else:
            uid = f"N{secrets.token_hex(3)}"; make_user(uid)
            db().execute("insert into account(name,pw,uid,is_admin) values(?,?,?,0)", (n, generate_password_hash(pw), uid)); db().commit(); flash("Account created with the lowest role (staff, Finance). Sign in."); return redirect(url_for("login"))
    return render_template("register.html")


def make_user(uid):
    U[uid] = dict(id=uid, dept="Finance", role="staff", extra_depts=[], home="Port Harcourt", account_age=0, device="D-" + uid, patched=True, managed=True)


for row in sqlite3.connect(DB).execute("select uid from account where uid like 'N%'").fetchall(): make_user(row[0])


@app.route("/mfa", methods=["GET", "POST"])
@need()
def mfa():
    if request.method == "POST":
        if request.form.get("skip"): session["mfa"] = False; return redirect(url_for("access"))
        if secrets.compare_digest(request.form.get("code", ""), session.get("code", "x")): session["mfa"] = True; return redirect(url_for("access"))
        session["failed"] = session.get("failed", 0) + 1; flash("That code is not correct.")
    return render_template("mfa.html", code=session.get("code"))


@app.route("/access", methods=["GET", "POST"])
@need()
def access():
    acc = g.acc
    if acc["is_admin"]: return redirect(url_for("admin"))
    u = U[acc["uid"]]; result = None; form = request.form
    if request.method == "POST":
        try: hour, mb = float(form["hour"]), float(form["mb"])
        except ValueError: abort(400)
        if form["resource"] not in R or form["action"] not in ACTIONS or form["city"] not in CITIES + FOREIGN or not (0 <= hour < 24 and 0 < mb <= 1e5): abort(400)
        reg = form["device"] == "registered"
        e = dict(t=63 * 24 + hour if int(form["weekend"]) == 0 else 68 * 24 + hour, user=u["id"], resource=form["resource"], action=form["action"], mb=mb, device=u["device"] if reg else "X-" + u["id"],
                 managed=reg, patched=reg, encrypted=reg, city=form["city"], vpn=form["vpn"] == "1", mfa=bool(session.get("mfa")), failed=min(session.get("failed", 0) + int(form["failed"]), 10), external=form["external"] == "1")
        env = R[e["resource"]]["env"]; e = from_native(to_native(e, env), env); out = ZT.request(e, lime=True, learn=False); i = audit(acc["name"], {**e, "env": env}, out)
        if out["decision"] == "DENY" and out["allowed_by_role"]:
            db().execute("update account set suspended=1 where name=?", (acc["name"],)); db().commit()
        result = dict(id=i, e=e, env=env, **out)
    seen = ZT.store.p[u["id"]].res
    rs = sorted(R.values(), key=lambda r: (-seen.get(r["id"], 0), r["dept"] not in (u["dept"], "Shared"), r["dept"], r["id"]))
    return render_template("access.html", u=u, resources=rs, r=result, actions=ACTIONS, cities=CITIES + FOREIGN, form=form, mfa=session.get("mfa"), plain=PLAIN, seen=seen)


@app.post("/stepup/<int:i>")
@need()
def stepup(i):
    """Extra authentication for a moderate-risk request: the password is checked again and the outcome is recorded."""
    r = db().execute("select * from audit where id=? and name=?", (i, g.acc["name"])).fetchone() or abort(404); out = json.loads(r["result"])
    if out["decision"] != "STEP_UP" or not session.get("mfa"): flash("Confirm your second factor first, then send the request again."); return redirect(url_for("mfa"))
    ok = check_password_hash(g.acc["pw"], request.form.get("password", "")); out.update(decision="GRANT" if ok else "RESTRICT", text=f"Extra authentication for record {i} {'succeeded; access was granted and the session is monitored' if ok else 'failed; access was restricted and an administrator was alerted'}.", change=None)
    if not ok: session["failed"] = session.get("failed", 0) + 1
    audit(g.acc["name"], json.loads(r["event"]), out); flash(out["text"]); return redirect(url_for("access"))


@app.route("/admin")
@need(True)
def admin():
    rows = [dict(r, event=json.loads(r["event"]), result=json.loads(r["result"])) for r in db().execute("select * from audit order by id desc limit 200")]
    ok, bad = verify(); acc = db().execute("select name,uid,suspended from account where is_admin=0 order by name").fetchall()
    return render_template("admin.html", rows=rows, ok=ok, bad=bad, accounts=acc, weights={k: float(w) for k, w in zip(["Identity", "Device", "Location", "Behaviour", "Sensitivity", "Privilege"], ZT.w)})


@app.route("/admin/case/<int:i>", methods=["GET", "POST"])
@need(True)
def case(i):
    r = db().execute("select * from audit where id=?", (i,)).fetchone() or abort(404)
    if request.method == "POST":
        if request.form["review"] not in ("genuine work", "real threat", "unsure"): abort(400)
        db().execute("update audit set review=? where id=?", (request.form["review"], i)); db().commit(); return redirect(url_for("case", i=i))
    return render_template("case.html", c=dict(r, event=json.loads(r["event"]), result=json.loads(r["result"])), plain=PLAIN)


@app.post("/admin/restore/<name>")
@need(True)
def restore(name): db().execute("update account set suspended=0, failed=0 where name=?", (name,)); db().commit(); return redirect(url_for("admin"))


@app.route("/logout")
def logout(): session.clear(); return redirect(url_for("login"))


if __name__ == "__main__": app.run(host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 7860)))
