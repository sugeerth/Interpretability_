"""Prism at scale, measured: a full map's exact patching (every layer x position, every layer x head) for one prompt,
computed by 1, 2 and 4 workers over Redis Streams, against the single-process methods. Same machine, same total CPU
threads (4) in every setting; workers preload their model, so times are compute and coordination only.

    python scripts/maintenance/bench_scale.py gpt2 Qwen/Qwen2.5-0.5B      -> web/bundles/scale_bench.json
"""
import json, os, shutil, socket, subprocess, sys, tempfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch                                                     # noqa: E402
from prism import methods as M                                  # noqa: E402
from prism.backend import WhiteBoxModel                         # noqa: E402
from prism.scale import RedisStreams, ParquetStore, WORK, assemble, plan    # noqa: E402

PROMPTS = {"gpt2": ("When Mary and John went to the store, John gave a drink to", "When Mary and John went to the store, Mary gave a drink to", " Mary", " John"),
           "Qwen/Qwen2.5-0.5B": ("When Mary and John went to the store, John gave a drink to", "When Mary and John went to the store, Mary gave a drink to", " Mary", " John")}
WORKER = r'''
import os, sys, torch; sys.path.insert(0, {root!r}); torch.set_num_threads({threads})
from pathlib import Path
from prism.scale import RedisStreams, ParquetStore, serve
serve(RedisStreams("127.0.0.1", {port}), ParquetStore({store!r}), member={i}, members={n}, idle_exit=4, log=lambda *a: None,
      preload=[{model!r}], ready=lambda: Path({flag!r}).touch())
'''


def main(models):
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    srv = subprocess.Popen(["redis-server", "--port", str(port), "--save", "", "--appendonly", "no"], stdout=subprocess.DEVNULL)
    time.sleep(0.5)
    out = dict(kind="scale_bench", date=time.strftime("%Y-%m-%d"), cpu_threads=4, bus="Redis Streams (redis-server " + subprocess.run(["redis-server", "--version"], capture_output=True, text=True).stdout.split()[2].replace("v=", "") + ")",
               store="Parquet (pyarrow)", rows=[])
    try:
        for name in models:
            prompt, corrupt, tgt, con = PROMPTS[name]
            torch.set_num_threads(4)
            m = WhiteBoxModel.load(name, device="cpu")
            t = M.make_task(m, prompt, tgt, con); cor = M.make_task(m, corrupt, tgt, con).ids
            t0 = time.time(); ref_r = M.activation_patching(m, t, cor)["resid"]; ref_h = M.head_patching(m, t, cor)["heads"]; base = time.time() - t0
            L, T, H = m.n_layers, t.ids.shape[1], m.n_heads
            row = dict(model=name, layers=L, tokens=T, heads=H, cells=L * T + L * H, single_process_s=round(base, 2), runs=[])
            print(name, "single process", round(base, 1), "s", flush=True)
            for n in (1, 2, 4):
                tmp = tempfile.mkdtemp()
                spec = dict(model=name, prompt=prompt, corrupt=corrupt, target=tgt, contrast=con, bench=f"w{n}")
                units = plan(spec, L, T, H, layers_per_unit=1)
                flags = [f"{tmp}/ready{i}" for i in range(n)]
                ps = [subprocess.Popen([sys.executable, "-c", WORKER.format(root=str(ROOT), threads=max(1, 4 // n), port=port, store=tmp + "/store", i=i, n=n, model=name, flag=flags[i])],
                                       stderr=subprocess.DEVNULL) for i in range(n)]
                while not all(os.path.exists(f) for f in flags):
                    time.sleep(0.1)
                bus = RedisStreams("127.0.0.1", port)
                t0 = time.time()
                for u in units:
                    bus.produce(WORK, u["unit"], u)
                st = ParquetStore(tmp + "/store")
                while True:
                    got = assemble(st, spec, L, T, H)
                    if got["resid_done"] == got["resid_total"] and got["heads_done"] == got["heads_total"]:
                        break
                    time.sleep(0.05)
                wall = time.time() - t0
                for p in ps:
                    p.wait()
                diff = max(abs(a - b) for gl, rl in ((got["resid"], ref_r), (got["heads"], ref_h)) for x, y in zip(gl, rl) for a, b in zip(x, y))
                per = {}
                for kind in ("resid", "heads"):
                    for v, w in st.read(got["run"], kind).values():
                        per[w] = per.get(w, 0) + 1
                row["runs"].append(dict(workers=n, threads_each=max(1, 4 // n), units=len(units), wall_s=round(wall, 2), speedup=round(base / wall, 2),
                                        max_abs_diff=round(diff, 4), cells_per_worker=sorted(per.values(), reverse=True), files=st.files(got["run"])))
                print(name, n, "workers", round(wall, 1), "s", "diff", diff, sorted(per.values()), flush=True)
                shutil.rmtree(tmp, ignore_errors=True)
            out["rows"].append(row)
            del m
    finally:
        srv.terminate()
    (ROOT / "web" / "bundles" / "scale_bench.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:] or ["gpt2", "Qwen/Qwen2.5-0.5B"])
