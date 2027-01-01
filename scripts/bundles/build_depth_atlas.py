"""Depth atlas: for every stored sweep, the depth (as a share of the layers) at which
  - the last word takes over the information the answer needs (activation patching, measured),
  - the answer becomes the logit lens's top guess for good (read, not tested),
  - the residual stream settles (it barely turns after this layer; read).
Reads web/bundles/*.json, writes web/bundles/depth_atlas.json. No model is run.

    python scripts/bundles/build_depth_atlas.py
"""
import json
from pathlib import Path

B = Path(__file__).resolve().parents[2] / "web" / "bundles"


def depth(b):
    L, T = b["model"]["n_layers"], len(b["tokens"])
    P = (b.get("patching") or {}).get("resid")
    lens, tgt = b["logit_lens"], (b["predictions"].get("target") or b["predictions"]["top"][0])["token"]
    lead = next((i for i in range(1, len(lens["top_token"])) if all(u == tgt for u in lens["top_token"][i:])), None)
    out = dict(id=None, model=b["model"]["name"], layers=L, prompt=b.get("prompt"), answer=tgt,
               lead_layer=None if lead is None else lead - 1, lead=None if lead is None else round((lead - 1) / (L - 1), 3))
    if P and len(P) == L:
        last = [r[T - 1] or 0 for r in P]
        src = max(range(T), key=lambda t: P[0][t] or 0)
        hand = next((l for l in range(L) if all(v >= 0.5 for v in last[l:])), None)
        out.update(source=b["tokens"][src], source_pos=src, handover_layer=hand,
                   handover=None if hand is None else round(hand / (L - 1), 3), last_share=[round(v, 3) for v in last])
    R = (b.get("internals") or {}).get("residual") or {}
    if R.get("settles_at") is not None and R["settles_at"] < L:          # settles_at == L means it never settles
        out.update(settles_layer=R["settles_at"], settles=round(R["settles_at"] / (L - 1), 3), growth=R.get("growth"))
    return out


def main():
    rows = []
    for e in json.loads((B / "index.json").read_text()):
        if e.get("kind") != "sweep":
            continue
        b = json.loads((B / f"{e['id']}.json").read_text())
        if not b.get("logit_lens") or not b.get("tokens"):
            continue
        d = depth(b); d.update(id=e["id"], title=e["title"]); rows.append(d)
    res = dict(kind="depth_atlas", n=len(rows), rows=rows,
               method="handover: first layer from which the last word holds at least half of the behaviour restored by "
                      "patching the clean residual stream (measured). lead: first layer from which the logit lens's top "
                      "guess is the answer for good (read). settles: the residual stream's settling layer (read). "
                      "Depths are layer / (layers - 1).")
    (B / "depth_atlas.json").write_text(json.dumps(res, indent=1))
    for r in rows:
        print(f"{r['id']:22s} L={r['layers']:2d} handover={r.get('handover_layer')} lead={r['lead_layer']} settles={r.get('settles_layer')} src={r.get('source')!r}")


if __name__ == "__main__":
    main()
