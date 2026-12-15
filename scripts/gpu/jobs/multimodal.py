# GPU job: where does a vision-language model move what it sees into the words it answers with?
# 1) logit lens on image-patch positions, layer by layer; 2) mean-ablate all image positions from layer l onward and
# measure the answer: the layer after which ablation stops hurting is when the image's information has reached the text.
import gc, time
from PIL import Image, ImageDraw
from transformers import AutoModelForImageTextToText, AutoProcessor

MODELS = ["Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-2B", "Qwen/Qwen3.5-4B"]          # DR-Tulu2-4B ships no image processor: text only
COLORS = {"red": (220, 30, 30), "green": (30, 160, 60), "blue": (30, 70, 220), "yellow": (240, 210, 20), "purple": (130, 40, 170), "orange": (245, 130, 20), "black": (10, 10, 10), "pink": (245, 120, 180)}
SHAPES = ["circle", "square", "triangle"]

def draw(color, shape, size=448):
    im = Image.new("RGB", (size, size), "white"); d = ImageDraw.Draw(im); a, b = size * 0.25, size * 0.75
    if shape == "circle": d.ellipse([a, a, b, b], fill=COLORS[color])
    elif shape == "square": d.rectangle([a, a, b, b], fill=COLORS[color])
    else: d.polygon([(size / 2, a), (a, b), (b, b)], fill=COLORS[color])
    return im

ITEMS = [("color", c, s) for c in COLORS for s in ("circle", "square")] + [("shape", c, s) for s in SHAPES for c in ("red", "blue", "green", "black")]

def run(name):
    proc = AutoProcessor.from_pretrained(name)
    model = AutoModelForImageTextToText.from_pretrained(name, torch_dtype=torch.float16 if "4B" in name else torch.float32, attn_implementation="eager").to("cuda:0").eval()   # one GPU each: the split map mixed devices
    lm = model.model.language_model if hasattr(model.model, "language_model") else model.model
    layers, norm, head = lm.layers, lm.norm, model.lm_head
    L, img_id = len(layers), model.config.image_token_id
    tokfirst = lambda w: proc.tokenizer(" " + w, add_special_tokens=False)["input_ids"][0]
    opts = {"color": {w: tokfirst(w) for w in COLORS}, "shape": {w: tokfirst(w) for w in SHAPES}}
    rows = []
    for kind, color, shape in ITEMS:
        ans = color if kind == "color" else shape
        msgs = [{"role": "user", "content": [{"type": "image", "image": draw(color, shape)}, {"type": "text", "text": f"What {kind} is the shape in the picture? Answer with one word."}]}]
        text = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False) + f"The {kind} is"
        inp = proc(text=[text], images=[draw(color, shape)], return_tensors="pt").to(model.device)
        img = (inp["input_ids"][0] == img_id).nonzero().flatten()
        ids = torch.tensor(list(opts[kind].values()), device=model.device); names = list(opts[kind])
        def answer_p(hooks=()):
            hs = [layers[l].register_forward_pre_hook(f, with_kwargs=True) for l, f in hooks]
            try:
                with torch.no_grad():
                    o = model(**inp, output_hidden_states=not hooks)
            finally:
                for h in hs: h.remove()
            p = o.logits[0, -1].float().softmax(-1)[ids]; p = p / p.sum()
            return o, float(p[names.index(ans)]), names[int(p.argmax())]
        o, p0, pred = answer_p()
        lens = []                                           # share of image patches whose top-5 lens tokens include the answer word
        for l in range(0, L + 1, 2):
            h = o.hidden_states[l][0, img]
            top = head(norm(h)).float().topk(5, dim=-1).indices
            lens.append(round(float((top == opts[kind][ans]).any(-1).float().mean()), 4))
        def ablate_from(l0):
            def f(mod, args, kwargs):
                x = args[0] if args else kwargs["hidden_states"]
                x = x.clone(); x[0, img] = x[0, img].mean(0, keepdim=True)
                return ((x,) + tuple(args[1:]), kwargs) if args else (args, {**kwargs, "hidden_states": x})
            return f
        abl = []
        for l in range(0, L, 2):
            _, pa, _ = answer_p([(l, ablate_from(l))])
            abl.append(round(pa, 4))
        rows.append(dict(kind=kind, color=color, shape=shape, answer=ans, pred=pred, p=round(p0, 4), lens=lens, ablate=abl, n_image_tokens=int(len(img))))
        print(name, kind, ans, pred, round(p0, 3), "lens max", max(lens), "ablate@0", abl[0], "ablate@mid", abl[len(abl) // 2], flush=True)
    del model; gc.collect(); torch.cuda.empty_cache()
    return dict(model=name, layers=L, rows=rows)

out = dict(kind="newest_gpu_multimodal", date=time.strftime("%Y-%m-%d"), hardware=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
           method="Logit lens on image-patch positions (every 2nd layer) and mean-ablation of all image positions from layer l onward (every 2nd layer); answer probability normalised over the option words.", models=[])
for name in MODELS:
    try:
        out["models"].append(run(name))
    except Exception as e:
        import traceback; traceback.print_exc()
        out["models"].append(dict(model=name, error=f"{type(e).__name__}: {str(e)[:300]}"))
    gc.collect(); torch.cuda.empty_cache()                       # a failed model must not hold the GPU for the next one
    emit("newest_gpu_multimodal", out)
