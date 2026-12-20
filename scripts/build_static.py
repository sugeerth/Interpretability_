"""Bundle web/ into dist/: a static site plus dist/artifact.html, the same page
without the document skeleton for hosts that add their own.

    python scripts/build_static.py                       # GitHub Pages / any static host
    python scripts/build_static.py --site URL [--out D]  # a page on an existing site: adds lang, description,
                                                         # canonical and social-card tags for that URL
"""
import argparse
import re
import shutil
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--site", help="public URL the page will live at, ending in /")
ap.add_argument("--out", help="output directory (default: dist/)")
ap.add_argument("--card", default="card.png", help="social-card image file name placed next to the page (1200x630)")
ap.add_argument("--favicon", default="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'>"
                                      "<path d='M50 12 90 84H10z' fill='%234a3fd0'/></svg>")
a = ap.parse_args()

root = Path(__file__).resolve().parents[1]
dist = Path(a.out) if a.out else root / "dist"
shutil.rmtree(dist, ignore_errors=True)
shutil.copytree(root / "web", dist)
html = (dist / "index.html").read_text()
body = re.sub(r"<!doctype html>\s*<meta charset[^>]*>\s*<meta name=\"viewport\"[^>]*>\s*", "", html, count=1)
assert body != html, "skeleton header not found"
import json                                         # noqa: E402
for f in (dist / "bundles").glob("*.json"):       # every bundle must be strict JSON (a NaN breaks JSON.parse in the browser)
    json.loads(f.read_text(), parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"{f.name} contains {c}")))
for f in (dist / "bundles").glob("*.json"):       # tokens that are partial UTF-8 sequences decode to U+FFFD
    f.write_text(f.read_text().replace("�", "□"))
if a.site:
    title = "Prism: see inside a language model"
    desc = ("Interpretability explorer for open language models: follow a prediction from input tokens through "
            "heads, experts and neurons to the output, with every claim checked.")
    assert 70 <= len(desc) <= 165, len(desc)
    head = f'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="description" content="{desc}">
<link rel="canonical" href="{a.site}">
<link rel="icon" href="{a.favicon}">
<meta property="og:title" content="{title}">
<meta property="og:description" content="{desc}">
<meta property="og:type" content="website">
<meta property="og:url" content="{a.site}">
<meta property="og:image" content="{a.site}{a.card}">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta property="og:site_name" content="Sugeerth Murugesan">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="{title}">
<meta name="twitter:image" content="{a.site}{a.card}">
<link rel="manifest" href="manifest.webmanifest">
<meta name="theme-color" content="#1b1a4b">
<link rel="apple-touch-icon" href="icon-192.png">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-title" content="Prism">
'''
    page = re.sub(r"<!doctype html>\s*<meta charset[^>]*>\s*<meta name=\"viewport\"[^>]*>\s*<meta name=\"claude:[^>]*>\s*", head, html, count=1)
    assert page != html
    page = page.replace("<title>Prism Interpretability</title>", f"<title>{title}</title>", 1)
    page = page.replace('<a href="#agent">Investigator</a>', '<a href="#agent">Investigator</a><a href="agents.html">Observatory ↗</a><a href="journey.html">Journey ↗</a><a href="tiny.html">Tiny agent ↗</a>', 1)   # the standalone walk-through
    page = page.replace("</style>\n", "</style>\n</head>\n<body>\n", 1) + "\n</body>\n</html>\n"
    page = page.replace("<script>\n\"use strict\";", "<script>window.PRISM_STATIC = true;</script>\n<script>\n\"use strict\";", 1)   # no API on a static host
    assert "PRISM_STATIC = true" in page
    # Installable app: a manifest, and a service worker that keeps the page and its results available offline.
    page = page.replace("</body>", """<script>if ("serviceWorker" in navigator) { window.addEventListener("load", () => navigator.serviceWorker.register("sw.js").catch(() => {})); }</script>
</body>""", 1)
    (dist / "index.html").write_text(page)
    (dist / "manifest.webmanifest").write_text(json.dumps(dict(
        name="Prism: see inside a language model", short_name="Prism", description=desc, start_url="./", scope="./", display="standalone",
        background_color="#f5f6fa", theme_color="#1b1a4b",
        icons=[dict(src="icon-192.png", sizes="192x192", type="image/png", purpose="any maskable"), dict(src="icon-512.png", sizes="512x512", type="image/png", purpose="any maskable")]), indent=1))
    files = ["./", "index.html", "manifest.webmanifest", "icon-192.png", "icon-512.png"] + sorted("bundles/" + f.name for f in (dist / "bundles").glob("*.json"))
    import hashlib                                  # noqa: E402
    version = hashlib.sha256("".join(hashlib.sha256((dist / f).read_bytes()).hexdigest() for f in files[1:]).encode()).hexdigest()[:12]
    (dist / "sw.js").write_text("""// Prism offline cache. A new build gets a new cache name, so old results are dropped on update.
const CACHE = "prism-%s-lean";
const FILES = %s;
self.addEventListener("install", e => { e.waitUntil(caches.open(CACHE).then(c => c.addAll(FILES.filter(f => !f.startsWith("bundles/")))).then(() => self.skipWaiting())); });
self.addEventListener("activate", e => { e.waitUntil(caches.keys().then(ks => Promise.all(ks.filter(k => k.startsWith("prism-") && k !== CACHE).map(k => caches.delete(k)))).then(() => self.clients.claim())); });
self.addEventListener("fetch", e => {
  if (e.request.method !== "GET" || new URL(e.request.url).origin !== location.origin) return;
  e.respondWith(caches.match(e.request, { ignoreSearch: true }).then(hit => hit || fetch(e.request).then(r => { if (r.ok) { const copy = r.clone(); caches.open(CACHE).then(c => c.put(e.request, copy)); } return r; })));
});
""" % (version, json.dumps(files)))
else:
    (dist / "artifact.html").write_text(body)
    # The journey page as its own artifact: its bundles inlined, the document skeleton left to the host.
    jp = (dist / "journey.html").read_text()
    need = ["journey", "raw_big", "heads_ica", "agent_map", "agent_map_big", "own_work", "claims", "qwen35b", "router_read_check"]
    data = {n: json.loads((dist / "bundles" / f"{n}.json").read_text()) for n in need if (dist / "bundles" / f"{n}.json").exists()}
    inner = jp[jp.index("<title>"):jp.index("</body>")]
    inner = re.sub(r'<meta charset[^>]*>\s*|<meta name="viewport"[^>]*>\s*|</head>\s*<body>\s*', "", inner)
    inner = inner.replace("<script>\n{", "<script>window.PRISM_DATA = " + json.dumps(data, separators=(",", ":")).replace("</", "<\\/") + ";</script>\n<script>\n{", 1)
    inner = inner.replace('<a href="./#map">Open the full Prism app</a>', '<a href="https://sugeerth.github.io/prism/">Open the full Prism app</a>')
    inner = inner.replace('<a href="tiny.html">Tiny agent ↗</a>', '<a href="https://sugeerth.github.io/prism/tiny.html">Tiny agent ↗</a>')
    (dist / "journey-artifact.html").write_text('<meta name="claude:viewport-fit-sides" content="cover">\n' + inner)
    # The tiny agent page as its own artifact: results and the in-browser engine inlined.
    tp = (dist / "tiny.html").read_text()
    tdata = {n: json.loads((dist / "bundles" / f"{n}.json").read_text()) for n in ["tiny_agent", "tiny_agent_v1", "tiny_agent_v2cpu"] if (dist / "bundles" / f"{n}.json").exists()}
    inner = tp[tp.index("<title>"):tp.index("</body>")]
    inner = re.sub(r'<meta charset[^>]*>\s*|<meta name="viewport"[^>]*>\s*|</head>\s*<body>\s*', "", inner)
    inner = inner.replace('<script src="tiny_engine.js"></script>', "<script>\n" + (dist / "tiny_engine.js").read_text() + "</script>", 1)
    inner = inner.replace("<script>\n{", "<script>window.PRISM_DATA = " + json.dumps(tdata, separators=(",", ":")).replace("</", "<\\/") + ";</script>\n<script>\n{", 1)
    inner = inner.replace('href="journey.html"', 'href="https://sugeerth.github.io/prism/journey.html"').replace('href="./"', 'href="https://sugeerth.github.io/prism/"').replace('href="xray.html"', 'href="https://sugeerth.github.io/prism/xray.html"')
    assert "PRISM_DATA" in inner and "TinyEngine" in inner
    (dist / "tiny-artifact.html").write_text('<meta name="claude:viewport-fit-sides" content="cover">\n' + inner)
    # The X-ray page as its own artifact: both engines and a slim copy of the data (weights and the examples) inlined.
    xp = (dist / "xray.html").read_text()
    ta = json.loads((dist / "bundles" / "tiny_agent.json").read_text())
    xdata = {"tiny_agent": {"export": ta["export"], "final": {"examples": ta["final"]["examples"]}}}
    if (dist / "bundles" / "tiny_neurons.json").exists():
        xdata["tiny_neurons"] = json.loads((dist / "bundles" / "tiny_neurons.json").read_text())
    if (dist / "bundles" / "tiny_features.json").exists():
        fa = json.loads((dist / "bundles" / "tiny_features.json").read_text())
        for f in fa["features"]:
            if f:
                f["ctx"] = f["ctx"][:4]
        xdata["tiny_features"] = fa
    if (dist / "bundles" / "tiny_shortcut_fix.json").exists():
        xdata["tiny_shortcut_fix"] = json.loads((dist / "bundles" / "tiny_shortcut_fix.json").read_text())
    if (dist / "bundles" / "tiny_word_deletion.json").exists():
        xdata["tiny_word_deletion"] = {k: v for k, v in json.loads((dist / "bundles" / "tiny_word_deletion.json").read_text()).items() if k != "inputs"}
    if (dist / "bundles" / "tiny_attribution_check.json").exists():
        xdata["tiny_attribution_check"] = json.loads((dist / "bundles" / "tiny_attribution_check.json").read_text())
    if (dist / "bundles" / "tiny_circuit_check.json").exists():
        xdata["tiny_circuit_check"] = json.loads((dist / "bundles" / "tiny_circuit_check.json").read_text())
    inner = xp[xp.index("<title>"):xp.index("</body>")]
    inner = re.sub(r'<meta charset[^>]*>\s*|<meta name="viewport"[^>]*>\s*|</head>\s*<body>\s*', "", inner)
    for js in ("tiny_engine.js", "xray_engine.js"):
        inner = inner.replace(f'<script src="{js}"></script>', "<script>\n" + (dist / js).read_text() + "</script>", 1)
    inner = inner.replace("<script>\n{", "<script>window.PRISM_DATA = " + json.dumps(xdata, separators=(",", ":")).replace("</", "<\\/") + ";</script>\n<script>\n{", 1)
    inner = inner.replace('href="tiny.html"', 'href="https://sugeerth.github.io/prism/tiny.html"')
    assert "PRISM_DATA" in inner and "XrayEngine" in inner and 'src="xray_engine.js"' not in inner
    (dist / "xray-artifact.html").write_text('<meta name="claude:viewport-fit-sides" content="cover">\n' + inner)
if not a.site and (dist / "frontier.html").exists():
    # The frontier page as its own artifact: its stored runs inlined.
    fp = (dist / "frontier.html").read_text()
    fdata = {n: json.loads((dist / "bundles" / f"{n}.json").read_text()) for n in ["frontier_gptoss120b_trace", "frontier_gptoss20b_trace", "frontier_deepseekv4flash_trace", "frontier_qwen3_30b_trace", "frontier_gptoss120b_paris", "frontier_gptoss120b_cairn", "frontier_gptoss20b_cairn"] if (dist / "bundles" / f"{n}.json").exists()}
    inner = fp[fp.index("<title>"):fp.index("</body>")]
    inner = re.sub(r'<meta charset[^>]*>\s*|<meta name="viewport"[^>]*>\s*|<meta name="claude:viewport-fit-sides"[^>]*>\s*|</head>\s*<body>\s*', "", inner)
    inner = inner.replace("<script>\n{", "<script>window.PRISM_DATA = " + json.dumps(fdata, separators=(",", ":")).replace("</", "<\\/") + ";</script>\n<script>\n{", 1)
    assert "PRISM_DATA" in inner
    (dist / "frontier-artifact.html").write_text('<meta name="claude:viewport-fit-sides" content="cover">\n' + inner)
print("built", dist, sum(f.stat().st_size for f in dist.rglob("*") if f.is_file()) // 1024, "KB")
