// The tiny agent's forward pass in plain JavaScript: int8 weights, a key/value cache, greedy decoding.
// Mirrors prism/tiny/model.py exactly (pre-norm blocks, GELU MLP, output head tied to the token embedding).
"use strict";
window.TinyEngine = (function () {
  function b64(s) { const bin = atob(s), u = new Int8Array(bin.length); for (let i = 0; i < bin.length; i++) u[i] = (bin.charCodeAt(i) << 24) >> 24; return u; }

  function load(exp, name) {
    const M = exp.models[name], q = b64(M.int8), W = {};
    for (const [k, m] of Object.entries(M.meta)) {
      if (m.scale) {
        const [r, c] = m.shape, a = new Float32Array(r * c);
        for (let i = 0; i < r; i++) { const s = m.scale[i]; for (let j = 0; j < c; j++) a[i * c + j] = q[m.off + i * c + j] * s; }
        W[k] = a;
      } else W[k] = Float32Array.from(m.f32);
    }
    const cfg = exp.cfg, chars = exp.chars, stoi = {};
    for (let i = 0; i < chars.length; i++) stoi[chars[i]] = i;
    return { W, cfg, chars, stoi, pl: exp.pl, maxNew: exp.max_new, name };
  }

  function lin(W, b, x, out, rows, cols) {            // out = W x + b, W is rows x cols
    for (let i = 0; i < rows; i++) { let s = b ? b[i] : 0; const o = i * cols; for (let j = 0; j < cols; j++) s += W[o + j] * x[j]; out[i] = s; }
    return out;
  }
  function ln(x, g, b, out) {
    const n = x.length; let m = 0; for (let i = 0; i < n; i++) m += x[i]; m /= n;
    let v = 0; for (let i = 0; i < n; i++) v += (x[i] - m) ** 2; v /= n;
    const r = 1 / Math.sqrt(v + 1e-5); for (let i = 0; i < n; i++) out[i] = (x[i] - m) * r * g[i] + b[i];
    return out;
  }
  const gelu = x => 0.5 * x * (1 + erf(x / Math.SQRT2));
  function erf(x) {                                     // Abramowitz-Stegun 7.1.26, |error| < 1.5e-7
    const s = Math.sign(x); x = Math.abs(x);
    const t = 1 / (1 + 0.3275911 * x);
    const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
    return s * y;
  }

  // One running sequence: feed tokens one at a time, keep keys and values per layer.
  function session(net, headMask) {
    const { W, cfg } = net, D = cfg.d, H = cfg.n_head, dh = D / H, L = cfg.n_layer, V = cfg.vocab;
    const K = [], Vv = []; for (let l = 0; l < L; l++) { K.push([]); Vv.push([]); }
    const x = new Float32Array(D), h = new Float32Array(D), qkv = new Float32Array(3 * D), y = new Float32Array(D),
      o = new Float32Array(D), up = new Float32Array(4 * D), logits = new Float32Array(V);
    let pos = 0;
    const lastAttn = [];
    function step(tok) {
      const te = W["tok.weight"], pe = W["pos.weight"];
      for (let i = 0; i < D; i++) x[i] = te[tok * D + i] + pe[pos * D + i];
      for (let l = 0; l < L; l++) {
        const p = `blocks.${l}.`;
        ln(x, W[p + "ln1.weight"], W[p + "ln1.bias"], h);
        lin(W[p + "qkv.weight"], W[p + "qkv.bias"], h, qkv, 3 * D, D);
        K[l].push(qkv.slice(D, 2 * D)); Vv[l].push(qkv.slice(2 * D, 3 * D));
        const S = K[l].length, att = [];
        for (let hh = 0; hh < H; hh++) {
          const a = new Float32Array(S); let mx = -Infinity;
          for (let s = 0; s < S; s++) { let d = 0; const k = K[l][s]; for (let j = 0; j < dh; j++) d += qkv[hh * dh + j] * k[hh * dh + j]; a[s] = d / Math.sqrt(dh); if (a[s] > mx) mx = a[s]; }
          let z = 0; for (let s = 0; s < S; s++) { a[s] = Math.exp(a[s] - mx); z += a[s]; }
          const keep = headMask ? headMask[l * H + hh] : 1;
          for (let j = 0; j < dh; j++) { let acc = 0; for (let s = 0; s < S; s++) acc += a[s] * Vv[l][s][hh * dh + j]; y[hh * dh + j] = keep * acc / z; }
          for (let s = 0; s < S; s++) a[s] /= z;
          att.push(a);
        }
        lastAttn[l] = att;
        lin(W[p + "proj.weight"], W[p + "proj.bias"], y, o, D, D);
        for (let i = 0; i < D; i++) x[i] += o[i];
        ln(x, W[p + "ln2.weight"], W[p + "ln2.bias"], h);
        lin(W[p + "up.weight"], W[p + "up.bias"], h, up, 4 * D, D);
        for (let i = 0; i < 4 * D; i++) up[i] = gelu(up[i]);
        lin(W[p + "down.weight"], W[p + "down.bias"], up, o, D, 4 * D);
        for (let i = 0; i < D; i++) x[i] += o[i];
      }
      ln(x, W["ln.weight"], W["ln.bias"], h);
      lin(te, null, h, logits, V, D);
      pos++;
      return logits;
    }
    return { step, attn: () => lastAttn };
  }

  function encode(net, s) { return Array.from(s).map(c => net.stoi[c] ?? net.stoi["?"]); }

  // Greedy answer for one prompt. onChar(char, probs, attn) is called for every generated character.
  function answer(net, prompt, opts = {}) {
    const ids = encode(net, prompt).slice(-net.pl), pad = net.pl - ids.length;
    const sess = session(net, opts.headMask);
    let logits;
    for (let i = 0; i < pad; i++) logits = sess.step(0);
    for (const t of ids) logits = sess.step(t);
    let out = "";
    const steps = [];
    for (let t = 0; t < net.maxNew; t++) {
      let best = 0; for (let i = 1; i < logits.length; i++) if (logits[i] > logits[best]) best = i;
      let mx = logits[best], z = 0; for (let i = 0; i < logits.length; i++) z += Math.exp(logits[i] - mx);
      const top = Array.from(logits).map((v, i) => [net.chars[i], Math.exp(v - mx) / z]).sort((a, b) => b[1] - a[1]).slice(0, 3);
      const ch = net.chars[best];
      steps.push({ ch, top, attn: opts.keepAttn ? sess.attn().map(l => l.map(a => a.slice(pad))) : null });
      if (ch === "\n") break;
      out += ch;
      logits = sess.step(best);
    }
    return { text: out, steps, pad };
  }
  return { load, answer, encode };
})();
