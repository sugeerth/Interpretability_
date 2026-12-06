// The tiny agent's forward pass with every intermediate kept, for the X-ray page.
// Same arithmetic as tiny_engine.js (which is checked against PyTorch); this one also records the residual stream at
// every depth, each head's attention and output, each MLP neuron, and accepts knockouts of heads, MLPs and neurons.
"use strict";
window.XrayEngine = (function () {
  const erf = x => { const s = Math.sign(x); x = Math.abs(x); const t = 1 / (1 + 0.3275911 * x);
    return s * (1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x)); };
  const gelu = x => 0.5 * x * (1 + erf(x / Math.SQRT2));
  function lin(W, b, x, out, rows, cols) { for (let i = 0; i < rows; i++) { let s = b ? b[i] : 0; const o = i * cols; for (let j = 0; j < cols; j++) s += W[o + j] * x[j]; out[i] = s; } return out; }
  function lnStats(x) { const n = x.length; let m = 0; for (let i = 0; i < n; i++) m += x[i]; m /= n; let v = 0; for (let i = 0; i < n; i++) v += (x[i] - m) ** 2; return [m, 1 / Math.sqrt(v / n + 1e-5)]; }
  function ln(x, g, b, out) { const [m, r] = lnStats(x); for (let i = 0; i < x.length; i++) out[i] = (x[i] - m) * r * g[i] + b[i]; return out; }

  // ko = { heads:Set("l.h"), mlps:Set(l), neurons:Set("l.n") } ; rec: keep intermediates for positions >= recFrom
  function run(net, ids, ko = {}, recFrom = Infinity, prefix = null) {
    const { W, cfg } = net, D = cfg.d, H = cfg.n_head, dh = D / H, L = cfg.n_layer, V = cfg.vocab, F4 = 4 * D;
    const heads = ko.heads || new Set(), mlps = ko.mlps || new Set(), neurons = ko.neurons || new Set();
    const nmask = []; for (let l = 0; l < L; l++) { const m = new Float32Array(F4).fill(1); for (const k of neurons) { const [a, b] = k.split(".").map(Number); if (a === l) m[b] = 0; } nmask.push(m); }
    const K = [], Vv = []; for (let l = 0; l < L; l++) { K.push([]); Vv.push([]); }
    const x = new Float32Array(D), h = new Float32Array(D), qkv = new Float32Array(3 * D), y = new Float32Array(D),
      o = new Float32Array(D), up = new Float32Array(F4), logits = new Float32Array(V), ho = new Float32Array(D);
    const te = W["tok.weight"], pe = W["pos.weight"], rec = [], acts = [], norms = [];
    const nrm = () => { let s = 0; for (let i = 0; i < D; i++) s += x[i] * x[i]; return Math.sqrt(s); };
    let pos = 0;
    if (prefix) {                                   // reuse keys, values, activations and norms of the leading pads
      const p = prefix.n; for (let l = 0; l < L; l++) { K[l] = prefix.K[l].slice(0, p); Vv[l] = prefix.V[l].slice(0, p); }
      for (let i = 0; i < p; i++) { acts.push(prefix.acts[i]); norms.push(prefix.norms[i]); } pos = p;
    }
    function step(tok) {
      const keep = pos >= recFrom, R = keep ? { pos, tok, resid: [], attn: [], headOut: [], attnBias: [], mlpOut: [], act: [] } : null;
      for (let i = 0; i < D; i++) x[i] = te[tok * D + i] + pe[pos * D + i];
      if (R) { R.resid.push(Float32Array.from(x)); R.tokE = te.slice(tok * D, tok * D + D); R.posE = pe.slice(pos * D, pos * D + D); }
      const actRow = [], nr = [nrm()];
      for (let l = 0; l < L; l++) {
        const p = `blocks.${l}.`;
        ln(x, W[p + "ln1.weight"], W[p + "ln1.bias"], h);
        lin(W[p + "qkv.weight"], W[p + "qkv.bias"], h, qkv, 3 * D, D);
        K[l].push(qkv.slice(D, 2 * D)); Vv[l].push(qkv.slice(2 * D, 3 * D));
        const S = K[l].length, att = [], P = W[p + "proj.weight"], pb = W[p + "proj.bias"];
        for (let hh = 0; hh < H; hh++) {
          const a = new Float32Array(S); let mx = -Infinity;
          for (let s = 0; s < S; s++) { let d = 0; const k = K[l][s]; for (let j = 0; j < dh; j++) d += qkv[hh * dh + j] * k[hh * dh + j]; a[s] = d / Math.sqrt(dh); if (a[s] > mx) mx = a[s]; }
          let z = 0; for (let s = 0; s < S; s++) { a[s] = Math.exp(a[s] - mx); z += a[s]; }
          for (let s = 0; s < S; s++) a[s] /= z;
          const off = heads.has(l + "." + hh);
          for (let j = 0; j < dh; j++) { let acc = 0; if (!off) for (let s = 0; s < S; s++) acc += a[s] * Vv[l][s][hh * dh + j]; y[hh * dh + j] = acc; }
          if (R) { att.push(a); for (let i = 0; i < D; i++) { let s = 0; for (let j = 0; j < dh; j++) s += P[i * D + hh * dh + j] * y[hh * dh + j]; ho[i] = s; } R.headOut.push(Float32Array.from(ho)); }
        }
        lin(P, pb, y, o, D, D);
        for (let i = 0; i < D; i++) x[i] += o[i];
        nr.push(nrm());
        if (R) { R.attn.push(att); R.attnBias.push(pb.slice()); R.resid.push(Float32Array.from(x)); }
        ln(x, W[p + "ln2.weight"], W[p + "ln2.bias"], h);
        lin(W[p + "up.weight"], W[p + "up.bias"], h, up, F4, D);
        const nm = nmask[l]; for (let i = 0; i < F4; i++) up[i] = gelu(up[i]) * nm[i];
        actRow.push(Float32Array.from(up));
        if (mlps.has(l)) o.fill(0); else lin(W[p + "down.weight"], W[p + "down.bias"], up, o, D, F4);
        for (let i = 0; i < D; i++) x[i] += o[i];
        nr.push(nrm());
        if (R) { R.mlpOut.push(Float32Array.from(o)); R.resid.push(Float32Array.from(x)); }
      }
      acts.push(actRow); norms.push(nr);
      ln(x, W["ln.weight"], W["ln.bias"], h);
      lin(te, null, h, logits, V, D);
      if (R) { R.logits = Float32Array.from(logits); rec.push(R); }
      pos++;
      return logits;
    }
    return { step, rec, acts, norms, K, V: Vv };
  }

  function encode(net, s) { return Array.from(s).map(c => net.stoi[c] ?? net.stoi["?"]); }

  // Greedy answer. record=true keeps the full X-ray of every answer step (the step whose output is answer char i is the
  // position of the last prompt char, then of each generated char).
  const padCache = new Map();
  function pads(net, ko) {                           // the all-padding run, once per model and knockout setting
    const key = net.name + "|" + [...(ko.heads || [])].sort() + "|" + [...(ko.mlps || [])].sort() + "|" + [...(ko.neurons || [])].sort();
    if (!padCache.has(key)) { if (padCache.size > 64) padCache.clear();
      const r = run(net, null, ko); for (let i = 0; i < net.pl; i++) r.step(0); padCache.set(key, { K: r.K, V: r.V, acts: r.acts, norms: r.norms }); }
    return padCache.get(key);
  }
  function answer(net, prompt, ko = {}, record = false) {
    const ids = encode(net, prompt).slice(-net.pl), pad = net.pl - ids.length, all = new Array(pad).fill(0).concat(ids);
    const P = pads(net, ko), skip = Math.min(pad, net.pl - 1);      // the last prompt position is always run (it is recorded)
    const r = run(net, all, ko, record ? net.pl - 1 : Infinity, { n: skip, K: P.K, V: P.V, acts: P.acts, norms: P.norms });
    let logits; for (let i = skip; i < all.length; i++) logits = r.step(all[i]);
    let text = ""; const chosen = [];
    for (let t = 0; t < net.maxNew; t++) {
      let best = 0; for (let i = 1; i < logits.length; i++) if (logits[i] > logits[best]) best = i;
      chosen.push(best);
      if (net.chars[best] === "\n") break;
      text += net.chars[best];
      if (net.pl + t + 1 >= net.cfg.ctx) break;
      logits = r.step(best);
    }
    return { text, chosen, pad, ids: all, rec: r.rec, acts: r.acts, norms: r.norms };
  }

  // Readouts of one recorded step --------------------------------------------------------------------------------
  function probs(logits) { let mx = -Infinity; for (const v of logits) mx = Math.max(mx, v); let z = 0; const p = Array.from(logits, v => (z += Math.exp(v - mx), Math.exp(v - mx))); return p.map(v => v / z); }
  function unembed(net, v) {                       // final norm + tied output head applied to any residual vector
    const { W, cfg } = net, D = cfg.d, h = new Float32Array(D), out = new Float32Array(cfg.vocab);
    ln(v, W["ln.weight"], W["ln.bias"], h); return lin(W["tok.weight"], null, h, out, cfg.vocab, D);
  }
  // logit lens: top chars and the probability of the finally chosen char at each depth
  function lens(net, R, chosen) {
    return R.resid.map(v => { const p = probs(unembed(net, v)); const top = p.map((q, i) => [net.chars[i], q]).sort((a, b) => b[1] - a[1]).slice(0, 5); return { top, pc: p[chosen] }; });
  }
  // Exact split of logit[a] - logit[b] into what each part wrote, with the final norm's scale held at its actual value.
  function contrast(net, R, a, b) {
    const { W, cfg } = net, D = cfg.d, L = cfg.n_layer, H = cfg.n_head, te = W["tok.weight"], g = W["ln.weight"];
    const xf = R.resid[R.resid.length - 1], [, r] = lnStats(xf);
    const dir = new Float32Array(D); for (let i = 0; i < D; i++) dir[i] = r * g[i] * (te[a * D + i] - te[b * D + i]);
    const proj = v => { let m = 0; for (let i = 0; i < D; i++) m += v[i]; m /= D; let s = 0; for (let i = 0; i < D; i++) s += (v[i] - m) * dir[i]; return s; };
    const parts = [{ id: "emb", name: "token + position", v: proj(R.tokE) + proj(R.posE) }];
    for (let l = 0; l < L; l++) {
      for (let h = 0; h < H; h++) parts.push({ id: `h${l}.${h}`, kind: "head", l, h, name: `head ${l}.${h}`, v: proj(R.headOut[l * H + h]) });
      parts.push({ id: `ab${l}`, name: `attention bias ${l}`, v: proj(R.attnBias[l]) });
      parts.push({ id: `m${l}`, kind: "mlp", l, name: `MLP ${l}`, v: proj(R.mlpOut[l]) });
    }
    let bias = 0; for (let i = 0; i < D; i++) bias += W["ln.bias"][i] * (te[a * D + i] - te[b * D + i]);
    parts.push({ id: "lnb", name: "final norm bias", v: bias });
    return { parts, total: R.logits[a] - R.logits[b] };
  }
  // each neuron's share of what MLP l wrote along the contrast direction
  function neuronContrast(net, R, l, act, a, b) {
    const { W, cfg } = net, D = cfg.d, F4 = 4 * D, te = W["tok.weight"], g = W["ln.weight"], Wd = W[`blocks.${l}.down.weight`];
    const xf = R.resid[R.resid.length - 1], [, r] = lnStats(xf);
    const dir = new Float32Array(D); let dm = 0; for (let i = 0; i < D; i++) { dir[i] = r * g[i] * (te[a * D + i] - te[b * D + i]); dm += dir[i]; } dm /= D;
    for (let i = 0; i < D; i++) dir[i] -= dm;           // centring folded into the direction
    const out = new Float32Array(F4); for (let n = 0; n < F4; n++) { let s = 0; for (let i = 0; i < D; i++) s += Wd[i * F4 + n] * dir[i]; out[n] = s * act[n]; }
    return out;
  }
  // PCA of the character embeddings (power iteration on the covariance)
  function charMap(net, only) {
    const { W, cfg, chars } = net, D = cfg.d, E = W["tok.weight"], mu = new Float32Array(D);
    const idx = [...chars].map((c, i) => [c, i]).filter(([c]) => !only || only.has(c)).map(([, i]) => i), V = idx.length;
    for (const c of idx) for (let i = 0; i < D; i++) mu[i] += E[c * D + i] / V;
    const X = idx.map(c => Float32Array.from({ length: D }, (_, i) => E[c * D + i] - mu[i]));
    const comps = [], vars = [];
    for (let k = 0; k < 2; k++) {
      let v = Float32Array.from({ length: D }, (_, i) => Math.sin(i * 7.3 + k));
      for (let it = 0; it < 200; it++) {
        const nv = new Float32Array(D);
        for (const x of X) { let s = 0; for (let i = 0; i < D; i++) s += x[i] * v[i]; for (let i = 0; i < D; i++) nv[i] += s * x[i]; }
        for (const c of comps) { let s = 0; for (let i = 0; i < D; i++) s += nv[i] * c[i]; for (let i = 0; i < D; i++) nv[i] -= s * c[i]; }
        let n = 0; for (let i = 0; i < D; i++) n += nv[i] ** 2; n = Math.sqrt(n); for (let i = 0; i < D; i++) nv[i] /= n; v = nv;
      }
      comps.push(v); let s2 = 0; for (const x of X) { let s = 0; for (let i = 0; i < D; i++) s += x[i] * v[i]; s2 += s * s; } vars.push(s2);
    }
    let tot = 0; for (const x of X) for (let i = 0; i < D; i++) tot += x[i] ** 2;
    return { pts: X.map((x, k) => ({ ch: chars[idx[k]], x: comps[0].reduce((s, w, i) => s + w * x[i], 0), y: comps[1].reduce((s, w, i) => s + w * x[i], 0) })), share: vars.map(v => v / tot) };
  }
  return { answer, lens, contrast, neuronContrast, charMap, probs, encode };
})();
