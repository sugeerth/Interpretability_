// The X-ray engine must answer exactly like the checked engine, and its split of a logit gap must add up exactly.
//   node scripts/check_xray_engine.js [n_examples]   (reads web/bundles/tiny_agent.json)
const fs = require("fs"), path = require("path");
global.window = global; global.atob = s => Buffer.from(s, "base64").toString("binary");
const root = path.join(__dirname, "..");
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
console.log(JSON.stringify({ answers_identical: same, of: n, max_split_error: +worst.toExponential(2), knocked_out_head_writes_zero: koZero }));
process.exit(same === n && worst < 1e-3 && koZero ? 0 : 1);
