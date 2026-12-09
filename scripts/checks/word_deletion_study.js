// Which words does the tiny agent's routing decision rest on, and does the X-ray trace know? For each held-out email
// (the atlas's set B: test split, seed 3001, emails 150-299) and its lead prompt:
//   decision   the first letter of the answer (it names the first subagent), against the runner-up letter
//   trace      each email word's exact share of that gap (XrayEngine.attribute: patterns, norm scales and active
//              features frozen; shares add up to the gap)
//   deletion   every word deleted in turn; the gap measured with the answer so far held fixed, and the whole answer
//              rerun: a flip is any change in the subagents it calls
//   node scripts/checks/word_deletion_study.js emails.json  -> web/bundles/tiny_word_deletion.json
const fs = require("fs"), path = require("path"); global.window = global; global.atob = s => Buffer.from(s, "base64").toString("binary");
const root = path.join(__dirname, "../..");
eval(fs.readFileSync(path.join(root, "web/tiny_engine.js"), "utf8")); eval(fs.readFileSync(path.join(root, "web/xray_engine.js"), "utf8"));
const D = JSON.parse(fs.readFileSync(path.join(root, "web/bundles/tiny_agent.json"))), FA = JSON.parse(fs.readFileSync(path.join(root, "web/bundles/tiny_features.json")));
const net = XrayEngine.loadTranscoders(TinyEngine.load(D.export, FA.summary.model), FA), emails = JSON.parse(fs.readFileSync(process.argv[2]));
const norm = w => w.toLowerCase().replace(/[^a-z0-9$']/g, "").replace(/\d/g, "9");
const rank = a => { const o = a.map((v, i) => [v, i]).sort((x, y) => x[0] - y[0]), r = new Array(a.length); o.forEach(([, i], k) => r[i] = k); return r; };
const corr = (x, y) => { const n = x.length, mx = x.reduce((s, v) => s + v) / n, my = y.reduce((s, v) => s + v) / n; let u = 0, v = 0, w = 0; for (let i = 0; i < n; i++) { u += (x[i] - mx) * (y[i] - my); v += (x[i] - mx) ** 2; w += (y[i] - my) ** 2; } return v && w ? u / Math.sqrt(v * w) : 0; };
const per = [], flipsBy = {}, t0 = Date.now(); let topFlip = 0, topFlipN = 0, anyFlip = 0, words = 0, topDrop = 0, rndDrop = 0;
// per-email results are kept in a checkpoint so a restart resumes where it stopped
const ckp = path.join(root, ".prism/word_deletion_partial.jsonl"); fs.mkdirSync(path.dirname(ckp), { recursive: true });
const done = new Map(fs.existsSync(ckp) ? fs.readFileSync(ckp, "utf8").trim().split("\n").filter(Boolean).map(l => JSON.parse(l)).map(r => [r.k, r]) : []);
for (const [k, e] of emails.entries()) {
  if (!done.has(k)) done.set(k, oneEmail(k, e)), fs.appendFileSync(ckp, JSON.stringify(done.get(k)) + "\n");
  const { W, sub } = done.get(k);
  for (const w of W) if (w.flip) { const key = sub + ":" + norm(w.w); flipsBy[key] = (flipsBy[key] || 0) + 1; }
  const top = W.slice().sort((x, y) => y.v - x.v)[0], rnd = W[(k * 7919) % W.length];
  topFlip += top.flip; topFlipN++; anyFlip += W.filter(w => w.flip).length; words += W.length; topDrop += top.drop; rndDrop += rnd.drop;
  per.push(corr(rank(W.map(w => w.v)), rank(W.map(w => w.drop))));
  if (k % 25 === 0) console.error(k, Math.round((Date.now() - t0) / 1000) + "s");
}
function oneEmail(k, e) {
  const p = e.text + "\n>lead:", A = XrayEngine.answer(net, p), cont = A.chosen.slice(0, 1);
  const L0 = XrayEngine.logitsAt(net, p, {}, cont), o = Array.from(L0).map((v, j) => [v, j]).sort((x, y) => y[0] - x[0]), a = o[0][1], b = o[1][1];
  const X = XrayEngine.attribute(net, p, cont, a, b), off = X.T + 1 - cont.length - p.length;
  const W = [...e.text.matchAll(/[^\s]+/g)].map(m => { let v = 0; for (let i = m.index; i < m.index + m[0].length; i++) if (off + i >= 0) v += X.origin[off + i]; return { w: m[0], at: m.index, v }; });
  for (const w of W) { const ed = p.slice(0, w.at) + p.slice(w.at + w.w.length).replace(/^ /, ""), L = XrayEngine.logitsAt(net, ed, {}, cont);
    w.drop = (L0[a] - L0[b]) - (L[a] - L[b]); w.flip = XrayEngine.answer(net, ed).text !== A.text; }
  return { k, sub: e.subs[0] || "archive", W: W.map(w => ({ w: w.w, v: +w.v.toFixed(4), drop: +w.drop.toFixed(4), flip: w.flip })) };
}
const f3 = v => +v.toFixed(3), sp = per.slice().sort((x, y) => x - y);
const top = Object.entries(flipsBy).sort((x, y) => y[1] - x[1]).slice(0, 30).map(([k, n]) => ({ first_subagent: k.split(":")[0], word: k.split(":")[1], flips: n }));
const res = { kind: "tiny_word_deletion", method: fs.readFileSync(__filename, "utf8").split("\n").slice(0, 8).map(l => l.replace(/^\/\/ ?/, "").trim()).join(" "),
  emails: emails.length, words, flips: anyFlip, flip_rate_any_word: f3(anyFlip / words), flip_rate_top_traced_word: f3(topFlip / topFlipN),
  mean_gap_drop_top_traced_word: f3(topDrop / emails.length), mean_gap_drop_random_word: f3(rndDrop / emails.length),
  spearman_trace_vs_deletion_median: f3(sp[sp.length >> 1]), spearman_trace_vs_deletion_mean: f3(per.reduce((s, v) => s + v, 0) / per.length),
  flip_words: top, inputs: emails.map(e => e.text), seconds: Math.round((Date.now() - t0) / 1000) };
fs.writeFileSync(path.join(root, "web/bundles/tiny_word_deletion.json"), JSON.stringify(res));
console.log(JSON.stringify(res, null, 1));
