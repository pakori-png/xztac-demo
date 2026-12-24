/* Browser edition of xztac/features.py, policy.py and engine.py. The forests are the ones trained in Python. */
(function (root) {
const LEVEL = {1: 10, 2: 35, 3: 65, 4: 100}, FACT = ['identity', 'device', 'location', 'behaviour', 'sensitivity', 'privilege'];
const BANDS = [[80, 'DENY', 'critical'], [60, 'RESTRICT', 'high'], [30, 'STEP_UP', 'moderate'], [0, 'GRANT', 'low']];
const f32 = Math.fround, r1 = x => Math.round(x * 10) / 10, r2 = x => Math.round(x * 100) / 100, mod = (a, b) => ((a % b) + b) % b;
function load(M, buffer) {
  let o = 0; const sum = a => a.reduce((x, y) => x + y, 0), F = n => { const a = new Float64Array(buffer, o, n); o += 8 * n; return a; }, I = n => { const a = new Int32Array(buffer, o, n); o += 4 * n; return a; };
  const nr = sum(M.rf), ni = sum(M.iso), rf = {n: M.rf, th: F(nr), v: F(nr), w: F(nr)}, iso = {n: M.iso, th: F(ni), v: F(ni), w: F(ni)};
  rf.r = I(nr); rf.f = I(nr); iso.r = I(ni); iso.f = I(ni);
  const EG = 0.5772156649015329, c = n => n <= 1 ? 0 : n === 2 ? 1 : 2 * (Math.log(n - 1) + EG) - 2 * (n - 1) / n;
  iso.c = Float64Array.from(iso.v, c); const cm = c(256), NF = M.names.length, bin = new Set(M.binary);
  const isoScore = x => { let d = 0, b = 0; for (const n of iso.n) { let i = 0, k = 0; while (iso.r[b + i] >= 0) { i = f32(x[iso.f[b + i]]) <= iso.th[b + i] ? i + 1 : iso.r[b + i]; k++; } d += k + iso.c[b + i]; b += n; } return Math.pow(2, -d / (iso.n.length * cm)); };
  const prob = x => { let s = 0, b = 0; for (const n of rf.n) { let i = 0; while (rf.r[b + i] >= 0) i = f32(x[rf.f[b + i]]) <= rf.th[b + i] ? i + 1 : rf.r[b + i]; s += rf.v[b + i]; b += n; } return s / rf.n.length; };
  const augment = x => [...x, isoScore(x)];
  /* TreeSHAP (Lundberg), path-dependent form */
  function shap(x) {
    const phi = new Float64Array(NF); let b = 0;
    for (const n of rf.n) {
      const B = b, go = (j, m, pz, po, pi) => {
        m = m.map(q => q.slice()); const l = m.length; m.push([pi, pz, po, l === 0 ? 1 : 0]);
        for (let i = l - 1; i >= 0; i--) { m[i + 1][3] += po * m[i][3] * (i + 1) / (l + 1); m[i][3] = pz * m[i][3] * (l - i) / (l + 1); }
        const R = rf.r[B + j];
        if (R < 0) { for (let i = 1; i <= l; i++) { const z = m[i][1], q = m[i][2]; let nx = m[l][3], t = 0; for (let k = l - 1; k >= 0; k--) { if (q !== 0) { const u = nx * (l + 1) / ((k + 1) * q); t += u; nx = m[k][3] - u * z * (l - k) / (l + 1); } else t += m[k][3] / (z * (l - k) / (l + 1)); } phi[m[i][0]] += t * (q - z) * rf.v[B + j]; } return; }
        const f = rf.f[B + j], hot = f32(x[f]) <= rf.th[B + j] ? j + 1 : R, cold = hot === R ? j + 1 : R; let iz = 1, io = 1; const k = m.findIndex((q, i) => i > 0 && q[0] === f);
        if (k > 0) { iz = m[k][1]; io = m[k][2]; let nx = m[l][3]; for (let i = l - 1; i >= 0; i--) { if (io !== 0) { const t = m[i][3]; m[i][3] = nx * (l + 1) / ((i + 1) * io); nx = t - m[i][3] * iz * (l - i) / (l + 1); } else m[i][3] = m[i][3] * (l + 1) / (iz * (l - i)); } for (let i = k; i < l; i++) { m[i][0] = m[i + 1][0]; m[i][1] = m[i + 1][1]; m[i][2] = m[i + 1][2]; } m.pop(); }
        const W = rf.w[B + j]; go(hot, m, iz * rf.w[B + hot] / W, io, f); go(cold, m, iz * rf.w[B + cold] / W, 0, f);
      };
      go(0, [], 1, 1, -1); b += n;
    }
    return Array.from(phi, v => 100 * v / rf.n.length);
  }
  /* LIME: 1,000 samples around the request, distance-weighted ridge regression */
  function lime(a, N = 1000) {
    let s = 12345; const u = () => { s = (s + 0x6D2B79F5) | 0; let t = Math.imul(s ^ s >>> 15, 1 | s); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }, g = () => Math.sqrt(-2 * Math.log(1 - u())) * Math.cos(2 * Math.PI * u());
    const X = [], y = [], w = [], kw = Math.sqrt(NF) * .75;
    for (let i = 0; i < N; i++) { const z = a.map((v, j) => i ? v + g() * M.scale[j] : v), q = z.map((v, j) => (v - M.mean[j]) / M.scale[j]); let d = 0; for (let j = 0; j < NF; j++) d += ((z[j] - a[j]) / M.scale[j]) ** 2; X.push(q); y.push(prob(z)); w.push(Math.sqrt(Math.exp(-d / (kw * kw)))); }
    const sw = w.reduce((p, q) => p + q, 0), xm = a.map((_, j) => X.reduce((p, q, i) => p + w[i] * q[j], 0) / sw), ym = y.reduce((p, q, i) => p + w[i] * q, 0) / sw;
    const A = Array.from({length: NF}, (_, j) => { const r = new Float64Array(NF + 1); r[j] = 1; return r; });
    for (let i = 0; i < N; i++) for (let j = 0; j < NF; j++) { const p = w[i] * (X[i][j] - xm[j]); for (let k = 0; k < NF; k++) A[j][k] += p * (X[i][k] - xm[k]); A[j][NF] += p * (y[i] - ym); }
    for (let i = 0; i < NF; i++) { let p = i; for (let k = i + 1; k < NF; k++) if (Math.abs(A[k][i]) > Math.abs(A[p][i])) p = k; [A[i], A[p]] = [A[p], A[i]]; for (let k = 0; k < NF; k++) if (k !== i) { const q = A[k][i] / A[i][i]; for (let c = i; c <= NF; c++) A[k][c] -= q * A[i][c]; } }
    const co = A.map((r, i) => r[NF] / r[i]); let sr = 0, st = 0; for (let i = 0; i < N; i++) { let h = ym; for (let j = 0; j < NF; j++) h += co[j] * (X[i][j] - xm[j]); sr += w[i] * (y[i] - h) ** 2; st += w[i] * (y[i] - ym) ** 2; }
    return {v: co.map((c, j) => 100 * c * (a[j] - M.mean[j]) / M.scale[j]), r2: st ? 1 - sr / st : 0};
  }
  const blank = {n: 0, dev: [], loc: [], res: {}, days: 0, mb: 0};
  function permitted(u, r, a) {
    if (u.role === 'admin') return ['IT', 'Shared'].includes(r.dept) || ['read', 'configure', 'grant'].includes(a);
    if (['configure', 'grant'].includes(a) || (a === 'delete' && u.role !== 'senior')) return false;
    return ['Shared', u.dept, ...u.extra_depts].includes(r.dept) && r.sensitivity <= (u.role === 'senior' ? 4 : 3);
  }
  function features(e) {
    const p = M.profiles[e.user] || blank, r = M.resources[e.resource], u = M.users[e.user], h = mod(e.t, 24), lv = Math.log1p(e.mb); let hd = 0, vz = 0, sd = 0, pd = 0, nr = 1, vr = 1, nd = 0, nl = 0, nres = 0, rar = .5;
    if (p.n >= 5) { const mean = Math.atan2(p.hsin, p.hcos) * 12 / Math.PI, days = Math.max(p.days, 1); hd = Math.abs(mod(h - mean + 12, 24) - 12); vz = (lv - p.vm) / Math.max(Math.sqrt(p.vs / p.n), .3); nr = 1 / (p.n / days); vr = e.mb / Math.max(p.mb / days, 1); nd = +!p.dev.includes(e.device); nl = +!p.loc.includes(e.city); nres = +!(r.id in p.res); rar = 1 - (p.res[r.id] || 0) / p.n; sd = r.sensitivity - p.sm; pd = M.priv[e.action] - p.pm; }
    return [hd, +!(h >= 7 && h < 19), +(mod(Math.floor(e.t / 24), 7) >= 5), nd, nl, nres, rar, 1, Math.min(nr, 20), lv, vz, Math.min(vr, 50), r.sensitivity, sd, +(r.sensitivity >= 3), 1, +!['Shared', u.dept].includes(r.dept), e.failed, pd, 1, +e.external];
  }
  function risks(e, newLoc, b) { const u = M.users[e.user], r = M.resources[e.resource]; return [Math.min(100, 50 * !e.mfa + 10 * Math.min(e.failed, 5) + 15 * (u.account_age < 30)), 45 * !e.managed + 25 * !e.patched + 30 * !e.encrypted, Math.min(100, 50 * !M.cities.includes(e.city) + 25 * newLoc + 25 * e.vpn), b, LEVEL[r.sensitivity], M.priv[e.action]]; }
  const decide = (s, ok) => ok ? BANDS.find(b => s >= b[0]).slice(1) : ['DENY', 'no role permission'], total = f => f.reduce((s, v, i) => s + v * M.weights[i], 0);
  function counter(e, dec) {
    const p = M.profiles[e.user] || blank, u = M.users[e.user], o = []; if (!e.mfa) o.push(['complete multi-factor authentication', {mfa: true}]);
    if (!(e.managed && e.patched && e.encrypted)) o.push(['use a managed, updated and encrypted device', {managed: true, patched: true, encrypted: true, device: u.device}]);
    if (!p.loc.includes(e.city) || e.vpn) o.push(['connect from the usual location without a VPN', {city: u.home, vpn: false}]);
    if (!(mod(e.t, 24) >= 7 && mod(e.t, 24) < 19)) o.push(['repeat the request in working hours', {t: Math.floor(e.t / 24) * 24 + 10}]);
    if (e.mb > 20) o.push(['request a smaller amount of data', {mb: 3}]); if (e.external) o.push(['keep the data inside the organisation', {external: false}]);
    const rank = ['GRANT', 'STEP_UP', 'RESTRICT', 'DENY'], now = rank.indexOf(dec), comb = (n, s = 0) => n ? o.slice(s).flatMap((x, i) => comb(n - 1, s + i + 1).map(y => [x, ...y])) : [[]];
    for (const n of [1, 2, 3]) { let best = null; for (const c of comb(n)) { const z = Object.assign({}, e, ...c.map(x => x[1])), x = features(z), s = total(risks(z, x[4], 100 * prob(augment(x)))); if (rank.indexOf(decide(s, true)[0]) < now && (!best || s < best[1])) best = [c, s]; } if (best) return {steps: best[0].map(x => x[0]), new_score: r1(best[1]), new_decision: decide(best[1], true)[0]}; }
    return null;
  }
  function request(e, wantLime = true) {
    const t0 = performance.now(), x = features(e), a = augment(x), f = risks(e, x[4], 100 * prob(a)), s = total(f), ok = permitted(M.users[e.user], M.resources[e.resource], e.action), [decision, band] = decide(s, ok);
    const out = {decision, band, score: r1(s), allowed_by_role: ok, factors: Object.fromEntries(FACT.map((k, i) => [k, {risk: r1(f[i]), points: r1(f[i] * M.weights[i])}]))}; out.decision_ms = performance.now() - t0;
    const sv = shap(a), wb = M.weights[3], ord = sv.map((v, i) => i).sort((i, j) => sv[j] - sv[i]), show = j => !(bin.has(M.names[j]) && a[j] === 0);
    out.shap = Object.fromEntries(sv.map((v, i) => [M.names[i], v])); out.reasons = ord.slice(0, 8).filter(j => wb * sv[j] >= 1 && show(j)).slice(0, 5).map(j => ({feature: M.names[j], points: r1(wb * sv[j]), text: M.plain[M.names[j]]}));
    out.text = sentence(out); out.change = decision === 'GRANT' || !ok ? null : counter(e, decision);
    if (wantLime) { const l = lime(a); out.lime = Object.fromEntries(l.v.map((v, i) => [M.names[i], v])); out.lime_r2 = r2(l.r2); out.lime_reasons = l.v.map((v, i) => i).sort((i, j) => l.v[j] - l.v[i]).slice(0, 6).filter(j => l.v[j] >= 1 && show(j)).slice(0, 3).map(j => M.plain[M.names[j]]); }
    out.total_ms = performance.now() - t0; return out;
  }
  function sentence(o) {
    const verb = {GRANT: 'Access was granted', STEP_UP: 'Extra authentication is required', RESTRICT: 'Access was restricted and an administrator was alerted', DENY: 'Access was denied'}[o.decision], f = o.factors, top = o.reasons.map(r => r.text);
    if (!o.allowed_by_role) return verb + " because the user's role does not permit this action on this resource.";
    if (o.decision === 'GRANT') { const n = f.behaviour.risk >= 15 ? top.slice(0, 2) : []; return `Access was granted because the risk (${o.score.toFixed(1)} of 100) is below 30.` + (n.length ? ' Noted for monitoring: ' + n.join('; ') + '.' : ''); }
    let why = []; if (f.identity.risk >= 40) why.push('the sign-in was weak (no second factor or repeated failures)'); if (f.device.risk >= 40) why.push('the device is not managed or not up to date'); if (f.location.risk >= 40) why.push('the location is unusual or hidden'); if (f.behaviour.risk >= 25) why.push(...top.slice(0, 3));
    if (!why.length) why = ['the resource and action are sensitive']; return `${verb} (risk ${o.score.toFixed(1)} of 100) because ${why.join('; ')}.`;
  }
  return {request, permitted, M};
}
root.XZTAC = {load}; if (typeof module !== 'undefined') module.exports = {load};
})(typeof window !== 'undefined' ? window : globalThis);
