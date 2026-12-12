// Does the feature circuit on the X-ray page predict what switching features off does? Writes web/bundles/tiny_circuit_check.json.
//   node scripts/checks/check_feature_circuits.js
const fs = require("fs"), path = require("path"); global.window = global; global.atob = s => Buffer.from(s, "base64").toString("binary");
const root = path.join(__dirname, "../..");
eval(fs.readFileSync(root + "/web/tiny_engine.js", "utf8")); eval(fs.readFileSync(root + "/web/xray_engine.js", "utf8"));
const D = JSON.parse(fs.readFileSync(root + "/web/bundles/tiny_agent.json")), FA = JSON.parse(fs.readFileSync(root + "/web/bundles/tiny_features.json"));
const net = XrayEngine.loadTranscoders(TinyEngine.load(D.export, "rl"), FA), out = [];
for (const e of D.final.examples.slice(0, 10)) for (const role of ["lead", ...e.subs]) {
  const p = e.text + "\n>" + role + ":", A = XrayEngine.answer(net, p, {}, true);
  for (let i = 0; i < A.rec.length; i += 3) { const R = A.rec[i], s = Array.from(R.logits).map((v, j) => [v, j]).sort((x, y) => y[0] - x[0]), a = s[0][1], b = s[1][1];
    const G = XrayEngine.featureGraph(net, R, a, b), top = G.nodes.slice().sort((u, v) => Math.abs(v.inf) - Math.abs(u.inf)).slice(0, 3);
    const gap0 = R.logits[a] - R.logits[b], cont = A.chosen.slice(0, i);
    const L1 = XrayEngine.logitsAt(net, p, { features: new Set(top.map(n => n.id)) }, cont);
    const dir = top.reduce((t, n) => t + n.inf, 0), dirOnly = top.reduce((t, n) => t + n.direct, 0);
    out.push({ pred: dir, direct: dirOnly, meas: gap0 - (L1[a] - L1[b]) }); } }
const med = a => { a = a.slice().sort((x, y) => x - y); return a[a.length >> 1]; };
const r = (x, y) => { const n = x.length, mx = x.reduce((s, v) => s + v) / n, my = y.reduce((s, v) => s + v) / n; let a = 0, b = 0, c = 0; for (let i = 0; i < n; i++) { a += (x[i] - mx) * (y[i] - my); b += (x[i] - mx) ** 2; c += (y[i] - my) ** 2; } return a / Math.sqrt(b * c); };
const res = { kind: "tiny_circuit_check", method: "for every third answer character of the first 10 example emails (every role): the 3 features with the largest circuit effect on the gap to the runner-up, switched off everywhere, answer so far held fixed; predicted drop vs measured drop", n: out.length, median_measured_over_predicted: +med(out.map(o => o.meas / o.pred)).toFixed(3), r_pred_meas: +r(out.map(o => o.pred), out.map(o => o.meas)).toFixed(3),
  median_measured_over_direct_only: +med(out.map(o => o.meas / o.direct)).toFixed(3), r_direct_meas: +r(out.map(o => o.direct), out.map(o => o.meas)).toFixed(3), same_sign: out.filter(o => o.pred * o.meas > 0).length };
fs.writeFileSync(path.join(root, "web/bundles/tiny_circuit_check.json"), JSON.stringify(res));
console.log(JSON.stringify(res));
