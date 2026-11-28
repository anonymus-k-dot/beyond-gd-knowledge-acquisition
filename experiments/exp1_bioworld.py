"""Exp-1: can a model learn new facts with zero gradient steps by consolidating
what it understood in context, and does that escape the reversal curse?

Phases
  base     train a small transformer from scratch (gradient descent) on a world with
           known people (biographies + questions answered from memory) and
           in-context episodes (biographies followed by a question).
  probe    activation-patching upper bound: is the in-context state at an entity's
           token enough for the model to answer without the context?
  methods  learn NEW people from a single biography exposure:
             icl     biography in context (upper bound, nothing learned)
             cr      Consolidated Reading (entity-keyed, gradient-free)
             apc     answer-position consolidation (QF / Transmuting-style baseline)
             gd      gradient-descent fine-tuning on the biographies, E exposures
"""
import argparse, json, math, os, random, sys, time
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]
from infra.model import GPT                       # noqa: E402
from lalgo.consolidation import ConsolidatedReading, key_second_moment  # noqa: E402
from benchmarks.bioworld import World, KINDS      # noqa: E402
from lalgo import retro                            # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------- data ----
class Setup:
    def __init__(self, seed, n_known=2000, n_known_qa=1600, n_new=1000):
        self.W = World()
        rng = random.Random(seed)
        names, codes = self.W.pools(rng)
        self.known = self.W.make_people(n_known, rng, names, codes)
        self.known_qa = self.known[:n_known_qa]           # questions trained from memory
        self.known_bio_only = self.known[n_known_qa:]     # biographies only (extraction test)
        self.new = self.W.make_people(n_new, rng, names, codes)
        self.new_val, self.new_test = self.new[: n_new // 2], self.new[n_new // 2:]
        self.icl_names, self.icl_codes = names, codes      # disjoint from everyone above

    def icl_episode(self, rng, kind=None):
        W = self.W
        k = rng.choice([1, 2])
        while True:
            ppl = [W.random_person(rng, self.icl_names, self.icl_codes) for _ in range(k)]
            if k == 1 or ((ppl[0]["f"], ppl[0]["l"]) != (ppl[1]["f"], ppl[1]["l"])
                          and (ppl[0]["pre"], ppl[0]["suf"]) != (ppl[1]["pre"], ppl[1]["suf"])):
                break
        tgt = rng.choice(ppl)
        kind = kind or rng.choice(KINDS)
        q, a = W.question(tgt, kind)
        ctx = [t for p in ppl for t in W.bio(p, rng)]
        return ["<bos>"] + ctx + q, a

    def base_item(self, rng):
        W, r = self.W, rng.random()
        if r < 0.3:
            return ["<bos>"] + W.bio(rng.choice(self.known), rng)
        if r < 0.7:
            q, a = W.question(rng.choice(self.known_qa), rng.choice(KINDS))
            return ["<bos>"] + q + a
        p, a = self.icl_episode(rng)
        return p + a


def to_batch(token_lists, W):
    T = max(len(t) for t in token_lists)
    s, pad = W.stoi, W.pad
    rows = [[s[t] for t in toks] + [pad] * (T - len(toks)) for toks in token_lists]
    x = torch.tensor(rows, dtype=torch.long).to(DEV, non_blocking=True)
    return x, x != pad


def lm_loss(model, x, mask):
    logits = model(x)
    m = mask[:, 1:]
    return F.cross_entropy(logits[:, :-1][m], x[:, 1:][m])


# ---------------------------------------------------------- evaluation ----
@torch.no_grad()
def answer_acc(model, W, prompts, answers, patch=None):
    """Greedy-decode answers (without the trailing '.'); prompts grouped by length."""
    groups = {}
    for i, p in enumerate(prompts):
        groups.setdefault((len(p), len(answers[i])), []).append(i)
    correct = 0
    for (_, alen), idxs in groups.items():
        x, _ = to_batch([prompts[i] for i in idxs], W)
        want = torch.tensor([W.ids(answers[i][:-1]) for i in idxs], device=DEV)
        out = []
        for step in range(alen - 1):
            logits = model(x, patch=patch(idxs) if patch else None)
            nxt = logits[:, -1].argmax(-1, keepdim=True)
            out.append(nxt)
            x = torch.cat([x, nxt], 1)
        got = torch.cat(out, 1)
        correct += int((got == want).all(1).sum())
    return correct / len(prompts)


def qa_sets(people, W, kinds=KINDS, ctx_rng=None):
    out = {}
    for kind in kinds:
        prompts, answers = [], []
        for p in people:
            q, a = W.question(p, kind)
            ctx = W.bio(p, ctx_rng) if ctx_rng else []
            prompts.append(["<bos>"] + ctx + q)
            answers.append(a)
        out[kind] = (prompts, answers)
    return out


def eval_people(model, W, people, ctx_rng=None):
    return {k: round(answer_acc(model, W, *v), 4) for k, v in qa_sets(people, W, ctx_rng=ctx_rng).items()}


def eval_icl(model, S, n=600, seed=123):
    rng = random.Random(seed)
    res = {}
    for kind in KINDS:
        items = [S.icl_episode(rng, kind) for _ in range(n // 4)]
        res[kind] = round(answer_acc(model, S.W, [p for p, _ in items], [a for _, a in items]), 4)
    return res


def eval_all(model, S, people, label):
    t = time.time()
    r = dict(new_no_ctx=eval_people(model, S.W, people),
             known_qa=eval_people(model, S.W, S.known_qa[:200]),
             icl=eval_icl(model, S, n=400))
    print(f"[{label}] {json.dumps(r)}  ({time.time() - t:.1f}s)", flush=True)
    return r


# ------------------------------------------------------------- training ----
def train_base(S, args):
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed + 1)
    model = GPT(len(S.W.itos), d=args.d, n_layers=args.layers, n_heads=4, d_ff=4 * args.d).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1, betas=(0.9, 0.98))
    retro_layers = list(range(args.layers)) if args.retro_layers == "all" else [int(v) for v in args.retro_layers.split(",")]
    if args.retro > 0:
        retro.enable(model, retro_layers)
    log = []
    t0 = time.time()
    for step in range(1, args.steps + 1):
        lr = args.lr * min(1, step / 500) * 0.5 * (1 + math.cos(math.pi * step / args.steps))
        for g in opt.param_groups:
            g["lr"] = lr
        x, m = to_batch([S.base_item(rng) for _ in range(args.batch)], S.W)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
            loss = lm_loss(model, x, m)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if args.retro > 0:
            retro.apply(model, m, args.retro, retro_layers, shuffle=args.retro_shuffle)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % args.eval_every == 0 or step == args.steps:
            model.eval()
            r = dict(step=step, loss=round(loss.item(), 4), t=round(time.time() - t0),
                     known_qa=eval_people(model, S.W, S.known_qa[:400]),
                     known_bio_only=eval_people(model, S.W, S.known_bio_only[:400]),
                     icl=eval_icl(model, S))
            model.train()
            log.append(r)
            print(json.dumps(r), flush=True)
    return model, log


def general_batches(S, n_batches=40, bs=128, seed=7):
    rng = random.Random(seed)
    return [to_batch([S.base_item(rng) for _ in range(bs)], S.W) for _ in range(n_batches)]


# --------------------------------------------------- consolidation probes ----
def entity_probes(S, people, rng):
    """Informed: <bos> + bio + entity tokens; uninformed: <bos> + entity tokens."""
    W = S.W
    inf, un = [], []
    for p in people:
        bio = W.bio(p, rng)  # the single exposure
        for e in W.entities(p):
            inf.append(["<bos>"] + bio + list(e))
            un.append(["<bos>"] + list(e))
    return inf, un


def apply_cr(model, S, people, layers, lam, C, protect, rng, chunk=128):
    cr = ConsolidatedReading(model, layers, C, lam=lam, protect=protect)
    inf, un = entity_probes(S, people, rng)
    for i in range(0, len(inf), chunk):
        xi, _ = to_batch(inf[i:i + chunk], S.W)
        xu, _ = to_batch(un[i:i + chunk], S.W)
        pi = torch.full((xi.shape[0],), xi.shape[1] - 1, device=DEV)
        pu = torch.full((xu.shape[0],), xu.shape[1] - 1, device=DEV)
        cr.write(xi, pi, xu, pu)


def apply_apc(model, S, people, layers, lam, C, protect, rng, chunk=96):
    """Baseline: QF/Transmuting-style. Probes are forward questions with answers;
    every query/answer position is a target."""
    W = S.W
    cr = ConsolidatedReading(model, layers, C, lam=lam, protect=protect)
    rows = []
    for p in people:
        bio = W.bio(p, rng)
        for kind in ("city", "job", "proj"):
            q, a = W.question(p, kind)
            qa = q + a[:-1]
            for j in range(len(qa)):
                rows.append((["<bos>"] + bio + qa[: j + 1], ["<bos>"] + qa[: j + 1]))
    rows.sort(key=lambda r: len(r[1]))
    i = 0
    while i < len(rows):
        L = len(rows[i][1])
        grp = [r for r in rows[i:i + chunk] if len(r[1]) == L]
        i += len(grp)
        xi, _ = to_batch([g[0] for g in grp], W)
        xu, _ = to_batch([g[1] for g in grp], W)
        cr.write(xi, torch.full((len(grp),), xi.shape[1] - 1, device=DEV),
                 xu, torch.full((len(grp),), xu.shape[1] - 1, device=DEV))


def patch_upper_bound(model, S, people, layer, seed=5):
    """Overwrite the entity token's residual (after `layer`) in the context-free
    question with its state from <bos>+bio+entity. No weights change."""
    W, rng = S.W, random.Random(seed)
    bios = {id(p): W.bio(p, rng) for p in people}
    res = {}
    for kind in KINDS:
        prompts, answers, states, pos = [], [], [], []
        for p in people:
            q, a = W.question(p, kind)
            prompts.append(["<bos>"] + q)
            answers.append(a)
            ent = (p["pre"], p["suf"]) if kind == "rev" else (p["f"], p["l"])
            pos.append(1 + q.index(ent[1]))
            xi, _ = to_batch([["<bos>"] + bios[id(p)] + list(ent)], W)
            _, resid, _ = model(xi, internals=True)
            states.append(resid[layer][0, -1])
        states = torch.stack(states)

        def make_patch(idxs, states=states, pos=pos):
            st = states[idxs]
            ps = torch.tensor([pos[i] for i in idxs], device=DEV)
            rows = torch.arange(len(idxs), device=DEV)

            def f(l, x):
                if l == layer:
                    x = x.clone()
                    x[rows, ps] = st.to(x.dtype)
                return x
            return f
        res[kind] = round(answer_acc(model, W, prompts, answers, patch=make_patch), 4)
    return res


@torch.no_grad()
def linear_probe(model, S, people, layer, seed=6):
    """Does the entity state *contain* each attribute? Closed-form ridge probe from the
    state at the entity's last token to one-hot attributes; 50/50 split; accuracy.
    Compared for informed (<bos> bio e) vs uninformed (<bos> e) states."""
    W, rng = S.W, random.Random(seed)
    out = {}
    for tag, with_ctx in (("informed", True), ("uninformed", False)):
        for ent_kind, attrs in (("name", ("city", "job", "pre")), ("code", ("f", "l"))):
            seqs = []
            for p in people:
                e = (p["f"], p["l"]) if ent_kind == "name" else (p["pre"], p["suf"])
                seqs.append(["<bos>"] + (W.bio(p, rng) if with_ctx else []) + list(e))
            x, _ = to_batch(seqs, W)
            _, resid, _ = model(x, internals=True)
            X = resid[layer][:, -1].float()
            X = torch.cat([X, torch.ones(len(X), 1, device=DEV)], 1)
            n = len(X) // 2
            for a in attrs:
                vals = sorted({p[a] for p in people})
                y = torch.tensor([vals.index(p[a]) for p in people], device=DEV)
                Y = F.one_hot(y, len(vals)).float()
                A = X[:n].T @ X[:n] + 1.0 * torch.eye(X.shape[1], device=DEV)
                Wp = torch.linalg.solve(A, X[:n].T @ Y[:n])
                acc = ((X[n:] @ Wp).argmax(1) == y[n:]).float().mean().item()
                out[f"{tag}/{ent_kind}->{a}"] = round(acc, 3)
    return out


def gd_finetune(model, S, people, exposures, lr, args, seed, retro_alpha=0.0, retro_layers=None):
    rng = random.Random(seed)
    items = [p for p in people for _ in range(exposures)]
    rng.shuffle(items)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0, betas=(0.9, 0.98))
    half = args.batch // 2
    retro_layers = list(range(len(model.blocks))) if retro_layers is None else retro_layers
    if retro_alpha > 0:
        retro.enable(model, retro_layers)
    for i in range(0, len(items), half):
        seqs = [["<bos>"] + S.W.bio(p, rng) for p in items[i:i + half]]
        seqs += [S.base_item(rng) for _ in range(half)]   # replay to limit forgetting
        x, m = to_batch(seqs, S.W)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
            loss = lm_loss(model, x, m)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if retro_alpha > 0:
            retro.apply(model, m, retro_alpha, retro_layers)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return model


def mean(d):
    return sum(d.values()) / len(d)


def score(r, base):
    """Selection rule (validation people only): mean no-context accuracy on the new
    people, disqualified if known-people or in-context accuracy drops > 5 points."""
    ok = mean(r["known_qa"]) >= mean(base["known_qa"]) - 0.05 and mean(r["icl"]) >= mean(base["icl"]) - 0.05
    return mean(r["new_no_ctx"]) if ok else -1.0


def run_methods(S, fresh, args):
    out = {}
    m0 = fresh()
    base_val = eval_all(m0, S, S.new_val, "base/val")
    base_test = eval_all(m0, S, S.new_test, "base/test")
    out["base"] = dict(val=base_val, test=base_test)
    out["icl_test"] = eval_people(m0, S.W, S.new_test, ctx_rng=random.Random(9))
    C = key_second_moment(m0, general_batches(S))
    out["patch_val"] = {l: patch_upper_bound(m0, S, S.new_val[:300], l) for l in range(args.layers)}
    print("patch", json.dumps(out["patch_val"]), flush=True)
    out["probe_val"] = {l: linear_probe(m0, S, S.new_val, l) for l in range(args.layers)}
    print("probe", json.dumps(out["probe_val"]), flush=True)
    del m0

    def tune(name, apply_fn, grid, people_val):
        best, best_cfg, rows = -2, None, []
        for cfg in grid:
            m = fresh()
            apply_fn(m, S, people_val, cfg["layers"], cfg["lam"], C, cfg["protect"], random.Random(11))
            r = eval_all(m, S, people_val, f"{name}/val {cfg}")
            s = score(r, base_val)
            rows.append(dict(cfg=cfg, val=r, score=s))
            if s > best:
                best, best_cfg = s, cfg
        return best_cfg, rows

    L = args.layers
    bands = [[1], [2], [3], [1, 2], [2, 3], [1, 2, 3], [0, 1, 2, 3], [1, 2, 3, 4]]
    bands = [b for b in bands if max(b) < L]
    grid = [dict(layers=b, lam=lam, protect=pr) for b in bands for lam in (1.0, 10.0, 100.0) for pr in (0.0, 1.0)]
    for name, fn, g in (("cr", apply_cr, grid),
                        ("apc", apply_apc, [c for c in grid if c["protect"] == 0.0])):
        cfg, rows = tune(name, fn, g, S.new_val)
        m = fresh()
        fn(m, S, S.new_test, cfg["layers"], cfg["lam"], C, cfg["protect"], random.Random(12))
        out[name] = dict(best_cfg=cfg, tuning=rows, test=eval_all(m, S, S.new_test, f"{name}/TEST {cfg}"))
        json.dump(out, open(os.path.join(args.out, f"methods_seed{args.seed}.json"), "w"), indent=1)

    out["gd"] = {}
    for E in (1, 3, 10, 30):
        best, best_lr, rows = -2, None, []
        for lr in (1e-4, 3e-4, 1e-3):
            m = gd_finetune(fresh().train(), S, S.new_val, E, lr, args, seed=21).eval()
            r = eval_all(m, S, S.new_val, f"gd/val E={E} lr={lr}")
            s = score(r, base_val)
            rows.append(dict(lr=lr, val=r, score=s))
            if s > best:
                best, best_lr = s, lr
        m = gd_finetune(fresh().train(), S, S.new_test, E, best_lr, args, seed=22).eval()
        out["gd"][E] = dict(best_lr=best_lr, tuning=rows, test=eval_all(m, S, S.new_test, f"gd/TEST E={E} lr={best_lr}"))
        json.dump(out, open(os.path.join(args.out, f"methods_seed{args.seed}.json"), "w"), indent=1)

    summary = {"icl (upper bound)": out["icl_test"], "no learning": base_test["new_no_ctx"],
               f"CR, 1 exposure, 0 grad steps {out['cr']['best_cfg']}": out["cr"]["test"]["new_no_ctx"],
               f"APC, 1 exposure {out['apc']['best_cfg']}": out["apc"]["test"]["new_no_ctx"]}
    for E, v in out["gd"].items():
        summary[f"GD fine-tune, {E} exposures (lr {v['best_lr']})"] = v["test"]["new_no_ctx"]
    out["summary"] = summary
    json.dump(out, open(os.path.join(args.out, f"methods_seed{args.seed}.json"), "w"), indent=1)
    print("SUMMARY", json.dumps(summary, indent=1), flush=True)


# ------------------------------------------------------------------ main ----
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--eval_every", type=int, default=2500)
    ap.add_argument("--stage", default="all", choices=["base", "probe", "methods", "all"])
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "exp1"))
    ap.add_argument("--retro", type=float, default=0.0, help="retro-associative plasticity strength")
    ap.add_argument("--retro_layers", default="all")
    ap.add_argument("--retro_shuffle", action="store_true", help="control: shuffled (t-1, t) pairing")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    tag = "" if args.retro == 0 else f"_retro{args.retro}_{args.retro_layers}{'_shuf' if args.retro_shuffle else ''}"
    ck = os.path.join(args.out, f"base_seed{args.seed}{tag}.pt")
    S = Setup(args.seed)

    if args.stage in ("base", "all") and not os.path.exists(ck):
        model, log = train_base(S, args)
        torch.save(model.state_dict(), ck)
        json.dump(log, open(os.path.join(args.out, f"base_log_seed{args.seed}{tag}.json"), "w"), indent=1)

    def fresh():
        m = GPT(len(S.W.itos), d=args.d, n_layers=args.layers, n_heads=4, d_ff=4 * args.d).to(DEV)
        m.load_state_dict(torch.load(ck, map_location=DEV))
        return m.eval()

    results = {}
    if args.stage in ("methods", "all"):
        run_methods(S, fresh, args)
        return
    if args.stage in ("probe", "all"):
        m = fresh()
        results["icl_new_val"] = eval_people(m, S.W, S.new_val, ctx_rng=random.Random(9))
        results["no_ctx_new_val_before"] = eval_people(m, S.W, S.new_val)
        results["patch"] = {l: patch_upper_bound(m, S, S.new_val[:300], l) for l in range(args.layers)}
        print(json.dumps(results, indent=1), flush=True)
        json.dump(results, open(os.path.join(args.out, f"probe_seed{args.seed}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
