// Whole-run attribution on the X-ray page (XrayEngine.attribute), tested by switching single features off at single
// positions. For every third answer character of the first N example emails (every role), against the runner-up:
//   exact     the attributions of every input add up to the logit gap (frozen norms, patterns and feature sets)
//   frozen    the 5 largest features, switched off at their own position with everything frozen: must equal the attribution
//   real      the same switch-off in the real model, against two predictions: frozen norm scales, and the norms' true gradient
//   why       which frozen part explains the shortfall: rerun with all frozen but one
//   node scripts/checks/check_attribution.js [N]  -> web/bundles/tiny_attribution_check.json
const fs = require("fs"), path = require("path"); global.window = global; global.atob = s => Buffer.from(s, "base64").toString("binary");
const root = path.join(__dirname, "../..");
eval(fs.readFileSync(path.join(root, "web/tiny_engine.js"), "utf8")); eval(fs.readFileSync(path.join(root, "web/xray_engine.js"), "utf8"));
const D = JSON.parse(fs.readFileSync(path.join(root, "web/bundles/tiny_agent.json"))), FA = JSON.parse(fs.readFileSync(path.join(root, "web/bundles/tiny_features.json")));
const net = XrayEngine.loadTranscoders(TinyEngine.load(D.export, FA.summary.model), FA), N = +(process.argv[2] || 6);
const rows = [], why = { final: [], ln: [], attn: [], mlp: [] }; let exact = 0, frozenErr = 0, chars = 0;
const t0 = Date.now();
for (const e of D.final.examples.slice(0, N)) for (const role of ["lead", ...e.subs]) {
  const p = e.text + "\n>" + role + ":", A = XrayEngine.answer(net, p);
  for (let i = 0; i < A.chosen.length; i += 3) { const cont = A.chosen.slice(0, i), ref = XrayEngine.fullRun(net, p, cont).rec, lg = ref[ref.length - 1].logits;
    const o = Array.from(lg).map((v, j) => [v, j]).sort((x, y) => y[0] - x[0]), a = o[0][1], b = o[1][1];
    const F = XrayEngine.attribute(net, p, cont, a, b), Tn = XrayEngine.attribute(net, p, cont, a, b, true), tl = new Map(Tn.nodes.map(n => [n.l + "." + n.j + "@" + n.pos, n.attr]));
    exact = Math.max(exact, Math.abs(F.sum - F.gap)); chars++;
    F.nodes.slice(0, 5).forEach((n, k) => { const id = n.l + "." + n.j + "@" + n.pos, ko = { features: new Set([id]) }, g = L => L[a] - L[b];
      const real = F.gap - g(XrayEngine.fullRun(net, p, cont, ko).logits), froz = F.gap - g(XrayEngine.fullRun(net, p, cont, ko, { ref, final: 1, ln: 1, attn: 1, mlp: 1 }).logits);
      frozenErr = Math.max(frozenErr, Math.abs(froz - n.attr));
      rows.push({ pred: n.attr, predTrueLN: tl.get(id), real, at_answer: n.pos > F.pad + (F.T - F.pad) - cont.length - 1 });
      if (k === 0) for (const part of Object.keys(why)) { const f = { ref, final: 1, ln: 1, attn: 1, mlp: 1 }; f[part] = 0;
        why[part].push((F.gap - g(XrayEngine.fullRun(net, p, cont, ko, f).logits)) / n.attr); } }); } }
const med = a => { a = a.slice().sort((x, y) => x - y); return a[a.length >> 1]; };
const corr = (x, y) => { const n = x.length, mx = x.reduce((s, v) => s + v) / n, my = y.reduce((s, v) => s + v) / n; let u = 0, v = 0, w = 0; for (let i = 0; i < n; i++) { u += (x[i] - mx) * (y[i] - my); v += (x[i] - mx) ** 2; w += (y[i] - my) ** 2; } return u / Math.sqrt(v * w); };
const mae = (x, y) => x.reduce((s, v, i) => s + Math.abs(v - y[i]), 0) / x.length;
const real = rows.map(r => r.real), P = rows.map(r => r.pred), Q = rows.map(r => r.predTrueLN), f3 = v => +v.toFixed(3);
const res = { kind: "tiny_attribution_check", method: fs.readFileSync(__filename, "utf8").split("\n").slice(0, 6).map(l => l.replace(/^\/\/ ?/, "").trim()).join(" "),
  characters: chars, switch_offs: rows.length, max_completeness_error: +exact.toExponential(2), max_frozen_vs_attribution_error: +frozenErr.toExponential(2),
  frozen_scale: { r: f3(corr(P, real)), median_real_over_pred: f3(med(rows.map(r => r.real / r.pred))), mean_abs_error: f3(mae(P, real)) },
  true_norm_gradient: { r: f3(corr(Q, real)), median_real_over_pred: f3(med(rows.map(r => r.real / r.predTrueLN))), mean_abs_error: f3(mae(Q, real)) },
  share_kept_when_one_part_unfrozen: Object.fromEntries(Object.entries(why).map(([k, v]) => [k, f3(med(v))])), seconds: Math.round((Date.now() - t0) / 1000) };
fs.writeFileSync(path.join(root, "web/bundles/tiny_attribution_check.json"), JSON.stringify(res));
console.log(JSON.stringify(res, null, 1));
process.exit(exact < 1e-3 && frozenErr < 1e-2 ? 0 : 1);
