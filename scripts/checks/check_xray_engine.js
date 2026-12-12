// The X-ray engine must answer exactly like the checked engine, and its split of a logit gap must add up exactly.
//   node scripts/checks/check_xray_engine.js [n_examples]   (reads web/bundles/tiny_agent.json)
const fs = require("fs"), path = require("path");
global.window = global; global.atob = s => Buffer.from(s, "base64").toString("binary");
const root = path.join(__dirname, "../..");
eval(fs.readFileSync(path.join(root, "web/tiny_engine.js"), "utf8"));
eval(fs.readFileSync(path.join(root, "web/xray_engine.js"), "utf8"));
const D = JSON.parse(fs.readFileSync(path.join(root, "web/bundles/tiny_agent.json"), "utf8"));
let same = 0, n = 0, worst = 0, koZero = true;
for (const m of ["sft", "rl"]) {
  const net = TinyEngine.load(D.export, m);
  for (const e of D.final.examples.slice(0, +(process.argv[2] || 12))) {
    for (const role of ["lead", ...e.subs]) {
      const p = e.text + "\n>" + role + ":";
      const a = TinyEngine.answer(net, p).text, b = XrayEngine.answer(net, p, {}, true);
      n++; if (a === b.text) same++;
      b.rec.forEach((R, i) => { const l = Array.from(R.logits), s = l.map((v, j) => [v, j]).sort((x, y) => y[0] - x[0]);
        const c = XrayEngine.contrast(net, R, s[0][1], s[1][1]); const sum = c.parts.reduce((t, q) => t + q.v, 0);
        worst = Math.max(worst, Math.abs(sum - c.total)); });
    }
  }
  const e = D.final.examples[0], R = XrayEngine.answer(net, e.text + "\n>lead:", { heads: new Set(["2.1"]) }, true).rec[0];
  koZero = koZero && R.headOut[2 * 4 + 1].every(v => v === 0);
}
// Transcoder features (when built): the page's dequantised weights must reproduce each MLP about as well as the
// Python measurement says, the feature split of every MLP must add up exactly, and switching a feature off must
// remove exactly what it writes.
let feat = null, featOk = true;
const fp = path.join(root, "web/bundles/tiny_features.json");
if (fs.existsSync(fp)) {
  const FA = JSON.parse(fs.readFileSync(fp, "utf8")), net = XrayEngine.loadTranscoders(TinyEngine.load(D.export, FA.summary.model), FA), L = net.cfg.n_layer;
  const num = new Array(L).fill(0), den = new Array(L).fill(0); let split = 0, koErr = 0;
  for (const e of D.final.examples.slice(0, +(process.argv[2] || 12))) for (const role of ["lead", ...e.subs]) {
    const r = XrayEngine.answer(net, e.text + "\n>" + role + ":", {}, true);
    r.rec.forEach(R => { const s = Array.from(R.logits).map((v, j) => [v, j]).sort((x, y) => y[0] - x[0]), G = XrayEngine.featureGraph(net, R, s[0][1], s[1][1]);
      G.layers.forEach(Ly => { split = Math.max(split, Math.abs(Ly.features + Ly.skip + Ly.bias + Ly.error - Ly.total)); });
      for (let l = 0; l < L; l++) { const T = net.tc[l], h = R.mlpIn[l], D_ = net.cfg.d, rec = new Float32Array(D_);
        for (const [j, a] of XrayEngine.featureActs(T, h, D_)) for (let i = 0; i < D_; i++) rec[i] += a * T.dec[j * D_ + i];
        for (let i = 0; i < D_; i++) { let sk = T.b_dec[i]; for (let k = 0; k < D_; k++) sk += T.skip[i * D_ + k] * h[k]; num[l] += (rec[i] + sk - R.mlpOut[l][i]) ** 2; den[l] += R.mlpOut[l][i] ** 2; } } });
  }
  const e = D.final.examples[0], p = e.text + "\n>lead:", R0 = XrayEngine.answer(net, p, {}, true).rec[0], l = 3, [j, a] = XrayEngine.featureActs(net.tc[l], R0.mlpIn[l], net.cfg.d)[0];
  const R1 = XrayEngine.answer(net, p, { features: new Set([l + "." + j]) }, true).rec[0];
  for (let i = 0; i < net.cfg.d; i++) koErr = Math.max(koErr, Math.abs(R0.mlpOut[l][i] - R1.mlpOut[l][i] - a * net.tc[l].dec[j * net.cfg.d + i]));
  const rel = num.map((v, k) => v / den[k]);
  // whole-run attribution adds up to the gap; with everything frozen, a single-position switch-off moves the gap by exactly its attribution
  const lg = R0.logits, o2 = Array.from(lg).map((v, k) => [v, k]).sort((x, y) => y[0] - x[0]), At = XrayEngine.attribute(net, p, [], o2[0][1], o2[1][1]), nd = At.nodes[0];
  const ref = XrayEngine.fullRun(net, p, []).rec, Lf = XrayEngine.fullRun(net, p, [], { features: new Set([`${nd.l}.${nd.j}@${nd.pos}`]) }, { ref, final: 1, ln: 1, attn: 1, mlp: 1 }).logits;
  const attrErr = Math.abs(At.sum - At.gap), frozenErr = Math.abs((At.gap - (Lf[o2[0][1]] - Lf[o2[1][1]])) - nd.attr);
  feat = { relative_error_by_layer: rel.map(v => +v.toFixed(4)), python_fvu_B: FA.summary.fvu_B, max_feature_split_error: +split.toExponential(2), knockout_error: +koErr.toExponential(2), attribution_sum_error: +attrErr.toExponential(2), frozen_knockout_error: +frozenErr.toExponential(2) };
  featOk = split < 1e-3 && koErr < 1e-4 && rel.every(v => v < 0.35) && attrErr < 1e-3 && frozenErr < 1e-3;
}
console.log(JSON.stringify({ answers_identical: same, of: n, max_split_error: +worst.toExponential(2), knocked_out_head_writes_zero: koZero, features: feat }));
process.exit(same === n && worst < 1e-3 && koZero && featOk ? 0 : 1);
