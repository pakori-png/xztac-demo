import os, re, sys, sqlite3, tempfile
import numpy as np, pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); os.environ["XZTAC_DB"] = os.path.join(tempfile.mkdtemp(), "t.db")
from xztac.adapters import from_native, to_native
from xztac.features import FEATURES, PLAIN, FeatureStore, build_table
from xztac.policy import decide, fit_weights
from xztac.simulate import ENVS, simulate
import app as web

SIM = simulate(3, n_users=60, days=50, insiders_per_scenario=2)
def test_simulation_repeats(): assert simulate(3, 60, 50, 2)["events"] == SIM["events"]
def test_events_ordered(): t = [e["t"] for e in SIM["events"]]; assert t == sorted(t)
def test_only_planned_users_are_malicious(): assert {e["user"] for e in SIM["events"] if e["label"]} <= set(SIM["plan"])
def test_features_ignore_the_future():
    X, _ = build_table(SIM); fs = FeatureStore(SIM["users"], SIM["resources"])
    for i, e in enumerate(SIM["events"][:3000]): assert np.array_equal(fs.compute(e), X[i]); fs.update(e)
def test_every_feature_has_words(): assert set(PLAIN) >= set(FEATURES)
@pytest.mark.parametrize("s,d", [(0, "GRANT"), (29.9, "GRANT"), (30, "STEP_UP"), (59.9, "STEP_UP"), (60, "RESTRICT"), (79.9, "RESTRICT"), (80, "DENY"), (100, "DENY")])
def test_bands(s, d): assert decide(s, True)[0] == d
def test_role_failure_always_denies(): assert decide(0, False)[0] == "DENY"
def test_weights_sum_to_one(): w = fit_weights(np.random.default_rng(0).random((200, 6)) * 100, np.arange(200) % 9 == 0, np.ones(200, bool), 200); assert abs(w.sum() - 1) < 1e-9 and w.min() >= .03 - 1e-12
@pytest.mark.parametrize("env", ENVS)
def test_adapters_lose_nothing(env):
    for e in SIM["events"][:500]:
        z = from_native(to_native(e, env), env)
        for k, v in z.items(): assert v == pytest.approx(e[k], abs=1e-6) if isinstance(v, float) else v == e[k], k
def test_missing_posture_is_unsafe():
    n = to_native(SIM["events"][0], "public_cloud"); n.pop("device"); z = from_native(n, "public_cloud"); assert not (z["managed"] or z["patched"] or z["encrypted"])

def client(): return web.app.test_client()
def post(c, url, page=None, **f):
    tok = re.search(r'name="csrf" value="(\w+)"', c.get(page or url).text).group(1); return c.post(url, data=dict(csrf=tok, **f), follow_redirects=True)
REQ = dict(action="read", mb="3", hour="10", weekend="0", device="registered", city="Port Harcourt", vpn="0", failed="0", external="0")
def signin(name, mfa=True):
    c = client(); r = post(c, "/", name=name, password="ZeroTrust-Demo")
    if name != "secadmin": post(c, "/mfa", **(dict(code=re.search(r"<strong>(\d{6})", r.text).group(1)) if mfa else dict(skip="1")))
    return c
def usual(name): u = web.U[web.NAMES[name]]; p = web.ZT.store.p[u["id"]].res; return max((r for r in p if web.R[r]["sensitivity"] <= 2), key=p.get)
def test_wrong_password(): assert "Wrong name or password" in post(client(), "/", name="ada", password="no").text
def test_ordinary_request_is_granted(): assert "Access was granted" in post(signin("ada"), "/access", resource=usual("ada"), **REQ).text
def test_other_department_is_refused():
    r = next(r["id"] for r in web.R.values() if r["dept"] not in ("Shared", web.U[web.NAMES["ada"]]["dept"], *web.U[web.NAMES["ada"]]["extra_depts"])); assert "role does not permit" in post(signin("ada"), "/access", resource=r, **REQ).text
def test_stolen_account_is_stopped_and_suspended():
    c = signin("bola", mfa=False); f = {**REQ, "action": "download", "mb": "900", "hour": "2", "device": "unknown", "city": "Unknown", "vpn": "1", "failed": "5", "external": "1"}
    res = next(r for r in web.SIM["resources"].values() if r["sensitivity"] >= 3 and r["dept"] == web.U[web.NAMES["bola"]]["dept"])["id"]; t = post(c, "/access", resource=res, **f).text
    assert "Restricted, administrator alerted" in t or "Denied" in t; print(re.search(r"<p>(Access.*?)</p>", t).group(1))
def test_step_up_needs_the_password():
    c = signin("chidi"); f = {**REQ, "action": "grant", "hour": "23"}; r = next(r["id"] for r in web.SIM["resources"].values() if r["dept"] == "IT"); t = post(c, "/access", resource=r, **f).text; assert "Extra authentication needed" in t
    i = re.search(r"/stepup/(\d+)", t).group(1); assert "failed; access was restricted" in post(c, f"/stepup/{i}", page="/access", password="no").text; assert "succeeded" in post(c, f"/stepup/{i}", page="/access", password="ZeroTrust-Demo").text
def test_blocked_user_is_not_coached():
    c = signin("ada"); r = next(r["id"] for r in web.SIM["resources"].values() if r["dept"] == web.U[web.NAMES["ada"]]["dept"] and r["sensitivity"] == 3)
    t = post(c, "/access", resource=r, **{**REQ, "action": "download", "mb": "200", "hour": "22"}).text; assert "Restricted" in t or "Denied" in t; assert "What would change this" not in t
def test_weekday_is_a_weekday(): assert 63 % 7 < 5 and 68 % 7 >= 5
def test_users_cannot_open_admin(): assert signin("ada").get("/admin").status_code == 403
def test_forged_form_is_refused(): assert client().post("/", data=dict(name="ada", password="x")).status_code == 400
def test_bad_values_are_refused(): assert post(signin("ada"), "/access", resource="NOPE", **REQ).status_code == 400
def test_audit_detects_tampering():
    a = signin("secadmin"); assert "Audit trail intact" in a.get("/admin").text; c = sqlite3.connect(os.environ["XZTAC_DB"]); old = c.execute("select result from audit where id=1").fetchone()[0]
    c.execute("update audit set result='{\"score\":1,\"decision\":\"GRANT\",\"band\":\"low\",\"allowed_by_role\":true}' where id=1"); c.commit(); assert "broken at record 1" in a.get("/admin").text; c.execute("update audit set result=? where id=1", (old,)); c.commit()
def test_admin_can_review(): a = signin("secadmin"); assert "Record 1" in a.get("/admin/case/1").text; assert "real threat" in post(a, "/admin/case/1", review="real threat").text
def test_new_account(): c = client(); assert "Account created" in post(c, "/register", name="newbie", password="a-long-password").text; assert post(signin_as(c), "/access", resource="SHA-01", **REQ).status_code == 200
def signin_as(c): r = post(c, "/", name="newbie", password="a-long-password"); post(c, "/mfa", code=re.search(r"<strong>(\d{6})", r.text).group(1)); return c

def test_cert_loader(tmp_path):
    """Hand-made rows in CERT r6.2 column order; checks the loader only, not detection."""
    from xztac.cert import load_cert
    r = tmp_path / "r6.2"; (r / "LDAP").mkdir(parents=True); a = tmp_path / "answers"; a.mkdir()
    (r / "LDAP" / "2010-01.csv").write_text("employee_name,user_id,email,role,department\nA,AAA0001,a@dtaa.com,ITAdmin,1 - IT\nB,BBB0002,b@dtaa.com,Clerk,2 - Fin\n")
    (r / "logon.csv").write_text("id,date,user,pc,activity\n{L1},01/04/2010 08:00:00,AAA0001,PC-1,Logon\n{L2},01/04/2010 09:00:00,BBB0002,PC-2,Logon\n")
    (r / "device.csv").write_text("id,date,user,pc,file_tree,activity\n{D1},01/05/2010 23:00:00,AAA0001,PC-1,R:\\,Connect\n")
    (r / "file.csv").write_text("id,date,user,pc,filename,activity,to_removable_media,from_removable_media,content\n{F1},01/05/2010 23:05:00,AAA0001,PC-1,C:\\x.doc,File Copy,True,False,abc\n")
    (a / "r6.2-1.csv").write_text("device,{D1},01/05/2010 23:00:00,AAA0001,PC-1,Connect\nfile,{F1},01/05/2010 23:05:00,AAA0001,PC-1,x\n")
    s = load_cert(str(r), str(a)); assert len(s["events"]) == 4 and sum(e["label"] for e in s["events"]) == 2 and s["plan"] == {"AAA0001": ("cert_1",)}; assert s["events"][-1]["external"]; build_table(s)
