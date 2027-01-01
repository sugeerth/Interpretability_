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
  function lnFrozen(x, g, b, out, ref) { const [, r] = lnStats(ref); let m = 0; for (let i = 0; i < x.length; i++) m += x[i]; m /= x.length; for (let i = 0; i < x.length; i++) out[i] = (x[i] - m) * r * g[i] + b[i]; return out; }
  const dot_ = (u, v, o, n) => { let s = 0; for (let i = 0; i < n; i++) s += u[o + i] * v[i]; return s; };
  function ln(x, g, b, out) { const [m, r] = lnStats(x); for (let i = 0; i < x.length; i++) out[i] = (x[i] - m) * r * g[i] + b[i]; return out; }

  // ko = { heads:Set("l.h"), mlps:Set(l), neurons:Set("l.n") } ; rec: keep intermediates for positions >= recFrom
  // frz (optional): { ref: records of an intact run at every position, final, ln, attn, mlp: booleans } holds that part
  // at its intact behaviour: the norms' scales, the attention patterns, or each MLP linearised around its intact input
  // through its transcoder's active features (plus the intact output). With all four, the model is the linear system
  // that attribute() differentiates, so a knockout then changes the gap by exactly the attributed amount.
  function run(net, ids, ko = {}, recFrom = Infinity, prefix = null, wantFeat = false, frz = null) {
    const { W, cfg } = net, D = cfg.d, H = cfg.n_head, dh = D / H, L = cfg.n_layer, V = cfg.vocab, F4 = 4 * D;
    const heads = ko.heads || new Set(), mlps = ko.mlps || new Set(), neurons = ko.neurons || new Set(), feats = ko.features || new Set();
    const foff = []; for (let l = 0; l < L; l++) foff.push([]); const fpos = new Map();                    // "l.j@pos": that feature off at that position only
    for (const k of feats) { if (!net.tc) continue; const [lj, at] = k.split("@"), [a, b] = lj.split(".").map(Number); if (a >= L) continue;
      if (at === undefined) foff[a].push(b); else { const key = a + "@" + at; fpos.set(key, (fpos.get(key) || []).concat(b)); } }
    const nmask = []; for (let l = 0; l < L; l++) { const m = new Float32Array(F4).fill(1); for (const k of neurons) { const [a, b] = k.split(".").map(Number); if (a === l) m[b] = 0; } nmask.push(m); }
    const K = [], Vv = []; for (let l = 0; l < L; l++) { K.push([]); Vv.push([]); }
    const x = new Float32Array(D), h = new Float32Array(D), qkv = new Float32Array(3 * D), y = new Float32Array(D),
      o = new Float32Array(D), up = new Float32Array(F4), logits = new Float32Array(V), ho = new Float32Array(D);
    const te = W["tok.weight"], pe = W["pos.weight"], rec = [], acts = [], norms = [], facts = {};
    const nrm = () => { let s = 0; for (let i = 0; i < D; i++) s += x[i] * x[i]; return Math.sqrt(s); };
    let pos = 0;
    if (prefix) {                                   // reuse keys, values, activations and norms of the leading pads
      const p = prefix.n; for (let l = 0; l < L; l++) { K[l] = prefix.K[l].slice(0, p); Vv[l] = prefix.V[l].slice(0, p); }
      for (let i = 0; i < p; i++) { acts.push(prefix.acts[i]); norms.push(prefix.norms[i]); } pos = p;
    }
    function step(tok) {
      const keep = pos >= recFrom, R = keep ? { pos, tok, resid: [], attn: [], headOut: [], attnBias: [], mlpOut: [], mlpIn: [], act: [] } : null;
      for (let i = 0; i < D; i++) x[i] = te[tok * D + i] + pe[pos * D + i];
      if (R) { R.resid.push(Float32Array.from(x)); R.tokE = te.slice(tok * D, tok * D + D); R.posE = pe.slice(pos * D, pos * D + D); }
      const actRow = [], nr = [nrm()];
      for (let l = 0; l < L; l++) {
        const p = `blocks.${l}.`;
        if (frz && frz.ln) lnFrozen(x, W[p + "ln1.weight"], W[p + "ln1.bias"], h, frz.ref[pos].resid[2 * l]); else ln(x, W[p + "ln1.weight"], W[p + "ln1.bias"], h);
        lin(W[p + "qkv.weight"], W[p + "qkv.bias"], h, qkv, 3 * D, D);
        K[l].push(qkv.slice(D, 2 * D)); Vv[l].push(qkv.slice(2 * D, 3 * D));
        const S = K[l].length, att = [], P = W[p + "proj.weight"], pb = W[p + "proj.bias"];
        for (let hh = 0; hh < H; hh++) {
          const a = new Float32Array(S); let mx = -Infinity;
          for (let s = 0; s < S; s++) { let d = 0; const k = K[l][s]; for (let j = 0; j < dh; j++) d += qkv[hh * dh + j] * k[hh * dh + j]; a[s] = d / Math.sqrt(dh); if (a[s] > mx) mx = a[s]; }
          let z = 0; for (let s = 0; s < S; s++) { a[s] = Math.exp(a[s] - mx); z += a[s]; }
          for (let s = 0; s < S; s++) a[s] /= z;
          if (frz && frz.attn) a.set(frz.ref[pos].attn[l][hh]);
          const off = heads.has(l + "." + hh);
          for (let j = 0; j < dh; j++) { let acc = 0; if (!off) for (let s = 0; s < S; s++) acc += a[s] * Vv[l][s][hh * dh + j]; y[hh * dh + j] = acc; }
          if (R) { att.push(a); for (let i = 0; i < D; i++) { let s = 0; for (let j = 0; j < dh; j++) s += P[i * D + hh * dh + j] * y[hh * dh + j]; ho[i] = s; } R.headOut.push(Float32Array.from(ho)); }
        }
        lin(P, pb, y, o, D, D);
        for (let i = 0; i < D; i++) x[i] += o[i];
        nr.push(nrm());
        if (R) { R.attn.push(att); R.attnBias.push(pb.slice()); R.resid.push(Float32Array.from(x)); }
        if (frz && frz.ln) lnFrozen(x, W[p + "ln2.weight"], W[p + "ln2.bias"], h, frz.ref[pos].resid[2 * l + 1]); else ln(x, W[p + "ln2.weight"], W[p + "ln2.bias"], h);
        if (R) R.mlpIn.push(Float32Array.from(h));
        if (wantFeat && net.tc) (facts[pos] = facts[pos] || [])[l] = new Map(featureActs(net.tc[l], h, D));
        lin(W[p + "up.weight"], W[p + "up.bias"], h, up, F4, D);
        const nm = nmask[l]; for (let i = 0; i < F4; i++) up[i] = gelu(up[i]) * nm[i];
        actRow.push(Float32Array.from(up));
        if (mlps.has(l)) o.fill(0); else if (frz && frz.mlp) {      // intact output + transcoder Jacobian at the intact input
          const Rr = frz.ref[pos], T = net.tc[l], h0 = Rr.mlpIn[l], dhv = new Float32Array(D); for (let i = 0; i < D; i++) dhv[i] = h[i] - h0[i];
          o.set(Rr.mlpOut[l]); for (let i = 0; i < D; i++) { let s_ = 0; for (let k = 0; k < D; k++) s_ += T.skip[i * D + k] * dhv[k]; o[i] += s_; }
          for (const [j] of (Rr._fa || (Rr._fa = []))[l] || (Rr._fa[l] = featureActs(T, h0, D))) { const da = dot_(T.enc, dhv, j * D, D); for (let i = 0; i < D; i++) o[i] += da * T.dec[j * D + i]; }
        } else lin(W[p + "down.weight"], W[p + "down.bias"], up, o, D, F4);
        const here = fpos.get(l + "@" + pos);
        if ((foff[l].length || here) && !mlps.has(l)) {   // a transcoder feature off: subtract what it writes, keep the rest
          const T = net.tc[l], fa = frz && frz.mlp ? (frz.ref[pos]._fa || (frz.ref[pos]._fa = []))[l] || (frz.ref[pos]._fa[l] = featureActs(T, frz.ref[pos].mlpIn[l], D)) : featureActs(T, h, D);
          for (const [j, a] of fa) if (foff[l].includes(j) || (here && here.includes(j))) for (let i = 0; i < D; i++) o[i] -= a * T.dec[j * D + i];
        }
        for (let i = 0; i < D; i++) x[i] += o[i];
        nr.push(nrm());
        if (R) { R.mlpOut.push(Float32Array.from(o)); R.resid.push(Float32Array.from(x)); }
      }
      acts.push(actRow); norms.push(nr);
      if (frz && frz.final) lnFrozen(x, W["ln.weight"], W["ln.bias"], h, frz.ref[pos].resid[frz.ref[pos].resid.length - 1]); else ln(x, W["ln.weight"], W["ln.bias"], h);
      lin(te, null, h, logits, V, D);
      if (R) { R.logits = Float32Array.from(logits); rec.push(R); }
      pos++;
      return logits;
    }
    return { step, rec, acts, norms, facts, K, V: Vv };
  }

  function encode(net, s) { return Array.from(s).map(c => net.stoi[c] ?? net.stoi["?"]); }

  // Greedy answer. record=true keeps the full X-ray of every answer step (the step whose output is answer char i is the
  // position of the last prompt char, then of each generated char).
  const padCache = new Map();
  function pads(net, ko) {                           // the all-padding run, once per model and knockout setting
    const key = net.name + "|" + [...(ko.heads || [])].sort() + "|" + [...(ko.mlps || [])].sort() + "|" + [...(ko.neurons || [])].sort() + "|" + [...(ko.features || [])].sort();
    if (!padCache.has(key)) { if (padCache.size > 64) padCache.clear();
      const r = run(net, null, ko); for (let i = 0; i < net.pl; i++) r.step(0); padCache.set(key, { K: r.K, V: r.V, acts: r.acts, norms: r.norms }); }
    return padCache.get(key);
  }
  function answer(net, prompt, ko = {}, record = false, wantFeat = false) {
    const ids = encode(net, prompt).slice(-net.pl), pad = net.pl - ids.length, all = new Array(pad).fill(0).concat(ids);
    const P = pads(net, ko), skip = Math.min(pad, net.pl - 1);      // the last prompt position is always run (it is recorded)
    const r = run(net, all, ko, record ? net.pl - 1 : Infinity, { n: skip, K: P.K, V: P.V, acts: P.acts, norms: P.norms }, wantFeat);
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
    return { text, chosen, pad, ids: all, rec: r.rec, acts: r.acts, norms: r.norms, facts: r.facts };
  }

  // Full intact run recording every position (the reference for frozen knockouts), and a knockout run against it.
  function fullRun(net, prompt, cont, ko = {}, frz = null) {
    const ids = encode(net, prompt).slice(-net.pl), pad = net.pl - ids.length, all = new Array(pad).fill(0).concat(ids, cont);
    const r = run(net, all, ko, frz ? Infinity : 0, null, false, frz); let logits; for (const t of all) logits = r.step(t);
    return { rec: r.rec, logits: Float32Array.from(logits) };
  }
  // Logits after feeding the prompt and then a fixed continuation (teacher-forced), with knockouts.
  function logitsAt(net, prompt, ko, cont) {
    const ids = encode(net, prompt).slice(-net.pl), pad = net.pl - ids.length, all = new Array(pad).fill(0).concat(ids, cont);
    const P = pads(net, ko), skip = Math.min(pad, net.pl - 1);
    const r = run(net, all, ko, Infinity, { n: skip, K: P.K, V: P.V, acts: P.acts, norms: P.norms });
    let logits; for (let i = skip; i < all.length; i++) logits = r.step(all[i]);
    return Float32Array.from(logits);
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

  // ---- transcoders: each MLP rewritten as sparse features (scripts/tiny/build_tiny_transcoders.py) ---------------------
  function loadTranscoders(net, bundle) {
    const D = net.cfg.d, deq = m => { const b = atob(m.int8), n = b.length, out = new Float32Array(n), cols = m.shape[1];
      for (let i = 0; i < n; i++) { let v = b.charCodeAt(i); if (v > 127) v -= 256; out[i] = v * m.scale[(i / cols) | 0]; } return out; };
    net.tc = bundle.weights.map(w => ({ enc: deq(w.enc), dec: deq(w.dec), skip: deq(w.skip), b_enc: Float32Array.from(w.b_enc), b_dec: Float32Array.from(w.b_dec), n: w.enc.shape[0], k: bundle.summary.k }));
    padCache.clear(); return net;
  }
  function featureActs(T, h, D) {                    // topK(relu(enc h + b)): [[feature, activation]] largest first
    const top = [];
    for (let j = 0; j < T.n; j++) { let s = T.b_enc[j]; const o = j * D; for (let i = 0; i < D; i++) s += T.enc[o + i] * h[i];
      if (s <= 0) continue; if (top.length < T.k) { top.push([j, s]); top.sort((a, b) => b[1] - a[1]); } else if (s > top[T.k - 1][1]) { top[T.k - 1] = [j, s]; top.sort((a, b) => b[1] - a[1]); } }
    return top;
  }
  // The features active at one recorded position, what each writes along logit[a] - logit[b] (exact, as in contrast),
  // and the direct links between them: how much feature i, through the residual stream at this position, moves the
  // pre-activation of a later active feature k (that layer's norm scale frozen at its actual value). Attention paths
  // from other positions are not links here. Influence on the gap = direct part + what flows through later features.
  function featureGraph(net, R, a, b) {
    const { W, cfg } = net, D = cfg.d, L = cfg.n_layer, te = W["tok.weight"], g = W["ln.weight"];
    const [, r] = lnStats(R.resid[R.resid.length - 1]);
    const dir = new Float32Array(D); let dm = 0; for (let i = 0; i < D; i++) { dir[i] = r * g[i] * (te[a * D + i] - te[b * D + i]); dm += dir[i]; } dm /= D;
    for (let i = 0; i < D; i++) dir[i] -= dm;
    const dot = (u, v) => { let s = 0; for (let i = 0; i < D; i++) s += u[i] * v[i]; return s; };
    const nodes = [], layers = [];
    for (let l = 0; l < L; l++) {
      const T = net.tc[l], h = R.mlpIn[l], fa = featureActs(T, h, D), rec = new Float32Array(D), sk = new Float32Array(D);
      for (let i = 0; i < D; i++) { let s = 0; for (let j = 0; j < D; j++) s += T.skip[i * D + j] * h[j]; sk[i] = s; rec[i] = s + T.b_dec[i]; }
      const ns = fa.map(([j, act]) => { const w = new Float32Array(D); for (let i = 0; i < D; i++) { w[i] = act * T.dec[j * D + i]; rec[i] += w[i]; }
        return { id: `${l}.${j}`, l, j, act, w, direct: dot(w, dir) }; });
      const err = new Float32Array(D); for (let i = 0; i < D; i++) err[i] = R.mlpOut[l][i] - rec[i];
      layers.push({ l, skip: dot(sk, dir), bias: dot(T.b_dec, dir), error: dot(err, dir), total: dot(R.mlpOut[l], dir), features: ns.reduce((s, n) => s + n.direct, 0) });
      nodes.push(...ns);
    }
    const edges = [];
    for (const k of nodes) {                          // links into k from every active feature of earlier layers
      const T = net.tc[k.l], g2 = W[`blocks.${k.l}.ln2.weight`], [, r2] = lnStats(R.resid[2 * k.l + 1]);
      const e = new Float32Array(D); let em = 0; for (let i = 0; i < D; i++) { e[i] = T.enc[k.j * D + i] * g2[i] * r2; em += e[i]; } em /= D;
      for (let i = 0; i < D; i++) e[i] -= em;
      for (const s of nodes) if (s.l < k.l) { const v = dot(s.w, e); if (Math.abs(v) > 1e-4) edges.push({ from: s.id, to: k.id, v }); }
    }
    const byId = new Map(nodes.map(n => [n.id, n]));
    for (let l = L - 1; l >= 0; l--) for (const n of nodes.filter(n => n.l === l)) {
      n.inf = n.direct; for (const e of edges) if (e.from === n.id) { const k = byId.get(e.to); e.flow = e.v * k.inf / k.act; n.inf += e.flow; }
    }
    for (const n of nodes) delete n.w;
    return { nodes, edges, layers };
  }

  // ---- attribution across the whole run -------------------------------------------------------------------------
  // The forward pass with every attention pattern, every norm scale and the set of active transcoder features frozen
  // at their actual values is linear in its inputs, and reproduces the real logits exactly (transcoder errors are
  // kept as inputs). One backward pass of that linear system gives, for logit[a] - logit[b] at the last position:
  //   nodes   every active feature at every position: activation x (its decoder row . gradient after its layer),
  //           its whole effect through all later layers and all later positions (a ranking, not additive)
  //   origin  for each position, the sum of every input that sits there (token and position embedding, biases,
  //           transcoder errors): these add up exactly to the gap, so the gap is split over the characters of the text
  function attribute(net, prompt, cont, a, b, trueLN = false) {
    const { W, cfg } = net, D = cfg.d, H = cfg.n_head, dh = D / H, L = cfg.n_layer, te = W["tok.weight"];
    const ids = encode(net, prompt).slice(-net.pl), pad = net.pl - ids.length, all = new Array(pad).fill(0).concat(ids, cont);
    const r = run(net, all, {}, 0, null); for (const t of all) r.step(t);
    const Rs = r.rec, T = Rs.length - 1, RT = Rs[T];
    const dot = (u, v, o = 0) => { let s = 0; for (let i = 0; i < D; i++) s += u[o + i] * v[i]; return s; };
    const center = v => { let m = 0; for (let i = 0; i < D; i++) m += v[i]; m /= D; for (let i = 0; i < D; i++) v[i] -= m; return v; };
    // gradient through a norm: c = gain * upstream gradient; frozen scale: r * centred(c); true: also the change of r
    const lnBack = (c, xin) => { const [m, r] = lnStats(xin), out = new Float32Array(D); let mc = 0; for (let i = 0; i < D; i++) mc += c[i]; mc /= D;
      let mcx = 0; if (trueLN) { for (let i = 0; i < D; i++) mcx += c[i] * (xin[i] - m) * r; mcx /= D; }
      for (let i = 0; i < D; i++) out[i] = r * (c[i] - mc - (trueLN ? (xin[i] - m) * r * mcx : 0)); return out; };
    const G = Rs.map(() => new Float32Array(D)), origin = new Float64Array(T + 1), nodes = [];
    { const g = W["ln.weight"], bf = W["ln.bias"], c = new Float32Array(D);
      for (let i = 0; i < D; i++) c[i] = g[i] * (te[a * D + i] - te[b * D + i]); G[T].set(lnBack(c, RT.resid[RT.resid.length - 1]));
      for (let i = 0; i < D; i++) origin[T] += bf[i] * (te[a * D + i] - te[b * D + i]); }
    const live = new Uint8Array(T + 1); live[T] = 1;          // positions whose gradient can be non-zero
    for (let l = L - 1; l >= 0; l--) {
      const p = `blocks.${l}.`, Tc = net.tc[l], g2 = W[p + "ln2.weight"], b2 = W[p + "ln2.bias"], g1 = W[p + "ln1.weight"], b1 = W[p + "ln1.bias"];
      const Wqkv = W[p + "qkv.weight"], bqkv = W[p + "qkv.bias"], P = W[p + "proj.weight"], pb = W[p + "proj.bias"];
      for (let s = 0; s <= T; s++) { if (!live[s]) continue;           // MLP l, read through its transcoder
        const R = Rs[s], h = R.mlpIn[l], g = G[s], fa = featureActs(Tc, h, D), gh = new Float32Array(D), rec = new Float32Array(D);
        for (const [j, act] of fa) { const gd = dot(Tc.dec, g, j * D); nodes.push({ l, j, pos: s, act, attr: act * gd });
          origin[s] += Tc.b_enc[j] * gd; for (let i = 0; i < D; i++) { gh[i] += Tc.enc[j * D + i] * gd; rec[i] += act * Tc.dec[j * D + i]; } }
        for (let i = 0; i < D; i++) { let sk = 0; for (let k = 0; k < D; k++) { gh[k] += Tc.skip[i * D + k] * g[i]; sk += Tc.skip[i * D + k] * h[k]; } rec[i] += sk + Tc.b_dec[i]; }
        for (let i = 0; i < D; i++) origin[s] += (Tc.b_dec[i] + (R.mlpOut[l][i] - rec[i])) * g[i];      // decoder bias and error
        origin[s] += dot(b2, gh);
        const c2 = new Float32Array(D); for (let i = 0; i < D; i++) c2[i] = g2[i] * gh[i]; const add = lnBack(c2, R.resid[2 * l + 1]);
        for (let i = 0; i < D; i++) g[i] += add[i];
      }
      const gv = Rs.map(() => null);                                      // attention l, patterns frozen
      for (let t = 0; t <= T; t++) { if (!live[t]) continue; const g = G[t]; origin[t] += dot(pb, g);
        const gy = new Float32Array(D); for (let k = 0; k < D; k++) { let s_ = 0; for (let i = 0; i < D; i++) s_ += P[i * D + k] * g[i]; gy[k] = s_; }
        for (let hh = 0; hh < H; hh++) { const A = Rs[t].attn[l][hh];
          for (let s = 0; s <= t; s++) { const w = A[s]; if (w < 1e-7) continue; const v = gv[s] || (gv[s] = new Float32Array(D)); for (let j = 0; j < dh; j++) v[hh * dh + j] += w * gy[hh * dh + j]; } } }
      for (let s = 0; s <= T; s++) { const v = gv[s]; if (!v) continue; live[s] = 1;
        let bvs = 0; for (let k = 0; k < D; k++) bvs += bqkv[2 * D + k] * v[k]; origin[s] += bvs;
        const gl = new Float32Array(D); for (let k = 0; k < D; k++) { const vk = v[k]; if (!vk) continue; const o = (2 * D + k) * D; for (let i = 0; i < D; i++) gl[i] += Wqkv[o + i] * vk; }
        origin[s] += dot(b1, gl);
        const c1 = new Float32Array(D); for (let i = 0; i < D; i++) c1[i] = g1[i] * gl[i]; const add = lnBack(c1, Rs[s].resid[2 * l]);
        for (let i = 0; i < D; i++) G[s][i] += add[i]; }
    }
    for (let s = 0; s <= T; s++) if (live[s]) { const tk = all[s]; for (let i = 0; i < D; i++) origin[s] += (te[tk * D + i] + W["pos.weight"][s * D + i]) * G[s][i]; }
    nodes.sort((x, y) => Math.abs(y.attr) - Math.abs(x.attr));
    return { ids: all, pad, T, gap: RT.logits[a] - RT.logits[b], origin: Array.from(origin), sum: origin.reduce((x, y) => x + y, 0), nodes };
  }
  return { fullRun, attribute, answer, lens, contrast, neuronContrast, charMap, probs, encode, loadTranscoders, featureActs, featureGraph, logitsAt };
})();
