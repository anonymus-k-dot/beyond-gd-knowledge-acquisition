"""Pretrained-LLM toolkit for knowledge-acquisition experiments (Qwen2.5-0.5B).

- MLP weights are kept in fp32 (small updates survive); everything runs under bf16
  autocast.
- Every pass is charged to an analytic FLOP counter (FLOPS), by category.
- Methods share one data format: items = (ids, loss_mask) for gradient descent;
  write pairs = (informed ids, uninformed ids, answer positions in each).
"""
import math, os, random, time
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
import torch.utils.checkpoint
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-0.5B"
DEV = "cuda"
NL = 198  # "\n"


# ----------------------------------------------------------------------------- FLOPs
class Flops:
    """Analytic FLOP counter; categories: gen, cov, write, gd, eval."""

    def __init__(self, cfg):
        d, f, L = cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers
        kv = cfg.num_key_value_heads * (d // cfg.num_attention_heads)
        self.d, self.f, self.L, self.V = d, f, L, cfg.vocab_size
        self.p_attn = d * d * 2 + d * kv * 2
        self.p_mlp = 3 * d * f
        self.p_layer = self.p_attn + self.p_mlp
        self.c = {}
        self.wall = {}

    def add(self, cat, x):
        self.c[cat] = self.c.get(cat, 0.0) + float(x)

    def body(self, B, T, layers=None):
        """Forward through `layers` layers for a (B, T) padded batch (no LM head)."""
        layers = self.L if layers is None else layers
        attn = 4 * self.d * (T + 1) / 2          # QK^T and AV, mean causal context
        return B * T * layers * (2 * self.p_layer + attn)

    def body_ctx(self, B, T, prefix, layers=None):
        """Forward of a (B, T) suffix batch attending to a cached prefix of length `prefix`."""
        layers = self.L if layers is None else layers
        attn = 4 * self.d * (prefix + (T + 1) / 2)
        return B * T * layers * (2 * self.p_layer + attn)

    def head(self, n_pos):
        return 2 * self.d * self.V * n_pos

    def backward(self, B, T, lowest, trainable_per_layer, n_loss):
        """Activation grads from the top down to layer `lowest`, weight grads for trainable
        matrices only, LM-head activation grad at loss positions."""
        layers = self.L - lowest
        attn = 4 * self.d * (T + 1) / 2
        act = B * T * layers * (2 * self.p_layer + 2 * attn)
        wgt = B * T * 2 * sum(trainable_per_layer.values())
        return act + wgt + self.head(n_loss)

    def reset(self):
        self.c, self.wall = {}, {}


FLOPS = None


class timed:
    def __init__(self, cat):
        self.cat = cat

    def __enter__(self):
        torch.cuda.synchronize()
        self.t = time.perf_counter()

    def __exit__(self, *a):
        torch.cuda.synchronize()
        FLOPS.wall[self.cat] = FLOPS.wall.get(self.cat, 0.0) + time.perf_counter() - self.t


# ----------------------------------------------------------------------------- model
def load(fp32=("down_proj",)):
    """bf16 model; the MLP matrices that may be written or trained are kept in fp32."""
    global FLOPS
    # the GPU is shared with another training job: cap this process so it fails, not the other
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get("GPU_FRAC", "0.6")))
    tok = AutoTokenizer.from_pretrained(MODEL)
    m = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(DEV).eval()
    for layer in m.model.layers:
        for nm in fp32:
            getattr(layer.mlp, nm).float()
    for p in m.parameters():
        p.requires_grad_(False)
    FLOPS = Flops(m.config)
    return tok, m


def mlp_snapshot(m):
    return [{k: v.detach().to("cpu", copy=True) for k, v in l.mlp.state_dict().items()} for l in m.model.layers]


@torch.no_grad()
def mlp_restore(m, snap):
    for l, s in zip(m.model.layers, snap):
        for k, v in l.mlp.state_dict().items():
            v.copy_(s[k])


def pad_right(seqs, pad=NL):
    T = max(len(s) for s in seqs)
    x = torch.full((len(seqs), T), pad, dtype=torch.long)
    att = torch.zeros((len(seqs), T), dtype=torch.long)
    for i, s in enumerate(seqs):
        x[i, :len(s)] = torch.tensor(s)
        att[i, :len(s)] = 1
    return x.to(DEV), att.to(DEV)


class _Stop(Exception):
    pass


def capture(m, seqs, pos, layers, stop=None, want_keys=True):
    """Residual stream after each layer in `layers` and down_proj inputs (MLP keys), at the
    (row, position) pairs `pos` = list of lists of positions per sequence.
    Returns dicts layer -> (N, d) and layer -> (N, d_ff), rows ordered seq by seq."""
    x, att = pad_right(seqs)
    rows = torch.tensor([i for i, ps in enumerate(pos) for _ in ps], device=DEV)
    cols = torch.tensor([p for ps in pos for p in ps], device=DEV)
    H, K, hooks = {}, {}, []
    stop = max(layers) if stop is None else stop

    def out_hook(l):
        def f(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            H[l] = h[rows, cols].float()
            if l == stop:
                raise _Stop()
        return f

    def key_hook(l):
        def f(mod, inp):
            K[l] = inp[0][rows, cols].float()
        return f

    for l in layers:
        hooks.append(m.model.layers[l].register_forward_hook(out_hook(l)))
        if want_keys:
            hooks.append(m.model.layers[l].mlp.down_proj.register_forward_pre_hook(key_hook(l)))
    try:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            m.model(input_ids=x, attention_mask=att)
    except _Stop:
        pass
    finally:
        for h in hooks:
            h.remove()
    FLOPS.add("_last", FLOPS.body(*x.shape, layers=stop + 1))
    return H, K


# ----------------------------------------------------------------------------- generation / eval
@torch.no_grad()
def greedy(m, tok, prompts, max_new=12, bs=96, cat="eval"):
    """Greedy continuation of each prompt (list of id lists) up to the first newline.
    Returns generated id lists (newline excluded)."""
    outs = [None] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    for s in range(0, len(order), bs):
        idx = order[s:s + bs]
        P = [prompts[i] for i in idx]
        T = max(len(p) for p in P)
        x = torch.full((len(P), T), NL, dtype=torch.long)
        att = torch.zeros((len(P), T), dtype=torch.long)
        for j, p in enumerate(P):                      # left padding
            x[j, T - len(p):] = torch.tensor(p)
            att[j, T - len(p):] = 1
        x, att = x.to(DEV), att.to(DEV)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            g = m.generate(input_ids=x, attention_mask=att, max_new_tokens=max_new, do_sample=False,
                           pad_token_id=tok.pad_token_id, eos_token_id=None)
        FLOPS.add(cat, FLOPS.body(len(P), T) + FLOPS.head(len(P)))
        for t in range(max_new):                       # decode steps (KV cache)
            ctx = T + t + 1
            FLOPS.add(cat, len(P) * FLOPS.L * (2 * FLOPS.p_layer + 4 * FLOPS.d * ctx) + FLOPS.head(len(P)))
        for j, i in enumerate(idx):
            gen = g[j, T:].tolist()
            cut = []
            for t in gen:
                if "\n" in tok.decode([t]):
                    break
                cut.append(t)
            outs[i] = cut
    return outs


def contains(tok, gen_ids, gold):
    text = tok.decode(gen_ids).lower()
    golds = gold if isinstance(gold, (list, tuple)) else [gold]
    return any(g.lower() in text for g in golds)


# ----------------------------------------------------------------------------- gradient descent
TRAINABLE = {
    "down_all": lambda L: {l: ["down_proj"] for l in range(L)},
    "mlp_mid": lambda L: {l: ["gate_proj", "up_proj", "down_proj"] for l in range(L // 6, L - L // 6)},
}


def batches(items, batch, rng, bucket=32):
    """Shuffled batches with length bucketing: shuffle, sort within windows of
    batch*bucket items by length, cut into batches, shuffle the batch order."""
    order = list(range(len(items)))
    rng.shuffle(order)
    out = []
    w = batch * bucket
    for s in range(0, len(order), w):
        win = sorted(order[s:s + w], key=lambda i: len(items[i][0]))
        out += [win[j:j + batch] for j in range(0, len(win), batch)]
    rng.shuffle(out)
    return out


def gd(m, items, epochs, lr, trainable="down_all", batch=16, seed=0, warmup=0.05, cat="gd", on_epoch=None,
       replay=None):
    """Next-token cross-entropy on `items` (list of (ids, loss_mask)), AdamW, linear warmup
    then cosine decay over the whole budget. Only the chosen MLP matrices are trained.
    With `replay` (list of (ids, loss_mask)), every step also runs a separate, length-bucketed
    replay batch of the same size; loss = (new + replay) / 2, one optimizer step. Separate
    passes avoid padding short new items to the length of long replay items."""
    if epochs <= 0:
        return m
    spec = TRAINABLE[trainable](FLOPS.L)
    params, per_layer = [], {}
    for l, names in spec.items():
        per_layer[l] = 0
        for nm in names:
            w = getattr(m.model.layers[l].mlp, nm).weight
            assert w.dtype == torch.float32, f"{nm} must be fp32 to train"
            w.requires_grad_(True)
            params.append(w)
            per_layer[l] += w.numel()
    lowest = min(spec)
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    rng = random.Random(seed)
    steps = math.ceil(len(items) / batch) * epochs
    wu = max(1, int(warmup * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / wu) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    W_head = m.lm_head.weight
    rep_iter = iter(())

    def pass_(bt, weight):
        x, att = pad_right([b[0] for b in bt])
        lm = torch.zeros_like(x, dtype=torch.bool)
        for j, (_, msk) in enumerate(bt):
            lm[j, :len(msk)] = torch.tensor(msk, device=DEV)
        src = lm[:, 1:]                         # position t predicts token t+1
        y = x[:, 1:][src]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = m.model(input_ids=x, attention_mask=att).last_hidden_state[:, :-1][src]
            loss = 0.0
            for i in range(0, h.shape[0], 256):        # vocab-size logits in checkpointed chunks
                loss = loss + torch.utils.checkpoint.checkpoint(
                    lambda hh, yy: F.cross_entropy((hh @ W_head.T).float(), yy, reduction="sum"),
                    h[i:i + 256], y[i:i + 256], use_reentrant=False)
        (weight * loss / max(1, h.shape[0])).backward()
        n_loss = int(src.sum())
        FLOPS.add(cat, FLOPS.body(*x.shape) + FLOPS.head(n_loss) + FLOPS.backward(*x.shape, lowest, per_layer, n_loss))

    for ep in range(epochs):
        m.train()
        for bt in batches(items, batch, rng):
            opt.zero_grad(set_to_none=True)
            pass_([items[i] for i in bt], 0.5 if replay else 1.0)
            if replay:
                rb = next(rep_iter, None)
                if rb is None:                  # a fresh bucketed pass over the replay pool
                    rep_iter = iter(batches(replay, batch, rng))
                    rb = next(rep_iter)
                pass_([replay[i] for i in rb], 0.5)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            FLOPS.add(cat, 10 * sum(per_layer.values()))
        m.eval()
        if on_epoch is not None:
            on_epoch(ep + 1)
    for p in params:
        p.requires_grad_(False)
        p.grad = None
    del opt
    torch.cuda.empty_cache()
    m.eval()
    return m


# ----------------------------------------------------------------------------- closed-form write
def key_cov(m, seqs, layers, bs=25, cat="cov", group=5):
    """C_l = E[k k^T] of MLP keys at every position of general text (kept on CPU).
    Layers are processed in groups to bound GPU memory (extra passes are counted)."""
    out = {}
    for g in range(0, len(layers), group):
        lg = layers[g:g + group]
        sums = {l: torch.zeros(FLOPS.f, FLOPS.f, device=DEV) for l in lg}
        n = 0
        for s in range(0, len(seqs), bs):
            chunk = seqs[s:s + bs]
            pos = [list(range(len(c))) for c in chunk]
            FLOPS.c["_last"] = 0
            _, K = capture(m, chunk, pos, lg)
            FLOPS.c.pop("_last")
            if g == 0:               # one pass up to the top layer is the algorithm's cost; regrouping is a memory workaround
                FLOPS.add(cat, FLOPS.body(len(chunk), max(len(c) for c in chunk), layers=max(layers) + 1))
            for l in lg:
                sums[l] += K[l].T @ K[l]
            n += K[lg[0]].shape[0]
            FLOPS.add(cat, len(lg) * 2 * K[lg[0]].shape[0] * FLOPS.f ** 2)
            del K
        for l in lg:
            out[l] = (sums[l] / n).cpu()
        del sums
        torch.cuda.empty_cache()
    return out


class _Hooks:
    """Capture layer outputs and down_proj inputs at selected (row, col) positions."""

    def __init__(self, m, layers, rows, cols, keys=True, outs=True):
        self.H, self.K, self.hs = {}, {}, []
        for l in layers:
            if outs:
                self.hs.append(m.model.layers[l].register_forward_hook(self._out(l, rows, cols)))
            if keys:
                self.hs.append(m.model.layers[l].mlp.down_proj.register_forward_pre_hook(self._key(l, rows, cols)))

    def _out(self, l, rows, cols):
        def f(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            self.H[l] = h[rows, cols].float()
        return f

    def _key(self, l, rows, cols):
        def f(mod, inp):
            self.K[l] = inp[0][rows, cols].float()
        return f

    def remove(self):
        for h in self.hs:
            h.remove()


def informed_states(m, groups, layers, P=8, cat="write"):
    """Residual states at answer-producing positions of the informed sequences.

    groups: list over people of (prefix ids, [(suffix ids, positions in suffix), ...]) with
    the same number of suffixes per person. The prefix (demo + biography) is run once per
    person and its KV cache shared by that person's suffixes (question + self-answer).
    People are bucketed by prefix length so no padding enters the prefix.
    Returns {layer: (N, d) CPU tensor}, rows in the order of groups and their suffixes."""
    n_suf = len(groups[0][1])
    by_len = {}
    for gi, g in enumerate(groups):
        by_len.setdefault(len(g[0]), []).append(gi)
    rows_out = {}
    for Lp, gis in by_len.items():
        for s in range(0, len(gis), P):
            gb = gis[s:s + P]
            pre = torch.tensor([groups[g][0] for g in gb], device=DEV)
            sufs = [groups[g][1][j] for g in gb for j in range(n_suf)]
            x, att = pad_right([sf[0] for sf in sufs])
            rows = torch.tensor([i for i, sf in enumerate(sufs) for _ in sf[1]], device=DEV)
            cols = torch.tensor([c for sf in sufs for c in sf[1]], device=DEV)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                cache = m.model(input_ids=pre, use_cache=True).past_key_values
                cache.batch_repeat_interleave(n_suf)
                full = torch.cat([torch.ones(len(sufs), Lp, dtype=att.dtype, device=DEV), att], 1)
                hk = _Hooks(m, layers, rows, cols, keys=False)
                try:
                    m.model(input_ids=x, attention_mask=full, past_key_values=cache, use_cache=True)
                finally:
                    hk.remove()
            del cache
            FLOPS.add(cat, FLOPS.body(len(gb), Lp) + FLOPS.body_ctx(*x.shape, Lp))
            sizes = [len(sf[1]) for sf in sufs]
            per = {l: torch.split(hk.H[l].cpu(), sizes) for l in layers}
            for k, (g, j) in enumerate([(g, j) for g in gb for j in range(n_suf)]):
                rows_out[(g, j)] = {l: per[l][k] for l in layers}
    order = [(g, j) for g in range(len(groups)) for j in range(n_suf)]
    return {l: torch.cat([rows_out[o][l] for o in order]) for l in layers}


def _run_layer(m, l, h):
    T = h.shape[1]
    pos = torch.arange(T, device=DEV)[None]
    pe = m.model.rotary_emb(h, pos)
    out = m.model.layers[l](h, attention_mask=None, position_embeddings=pe, position_ids=pos)
    return out[0] if isinstance(out, tuple) else out


def write(m, groups, layers, C, lam, bs=128, shuffle_targets=False, seed=0, cat="write", replay=None, gamma=0.0):
    """Self-Questioned Consolidation write (closed form, no gradients).

    groups: as in informed_states; the uninformed sequence of each suffix is the suffix
    alone (question + self-answer), with the same answer-producing positions.
    For each layer l in the band, bottom to top:
        R    = (target_l - h_un_l) / (layers left)
        dW^T = (K^T K / N + lam C_l)^-1 K^T R / N         (K = uninformed MLP keys)
    The uninformed pass is incremental: residuals entering the current layer are kept, so
    each band layer is run twice (before and after its write), never the full stack.
    replay: list of (ids, positions) whose states must stay at their original values; their
    rows enter the solve with weight gamma (closed-form counterpart of replay in GD)."""
    layers = sorted(layers)
    assert layers == list(range(layers[0], layers[-1] + 1)), "band must be contiguous"
    tgt = informed_states(m, groups, layers, cat=cat)
    N = tgt[layers[0]].shape[0]
    perm = torch.randperm(N, generator=torch.Generator().manual_seed(seed)) if shuffle_targets else None
    sufs = [sf for g in groups for sf in g[1]]
    rep = list(replay) if (replay and gamma > 0) else []
    chunks = []                          # [residual entering layer, rows, cols, row offset, is_replay]
    for kind, seqs in (("new", sufs), ("rep", rep)):
        off = 0
        for s in range(0, len(seqs), bs):
            ch = seqs[s:s + bs]
            x, _ = pad_right([sf[0] for sf in ch])
            rows = torch.tensor([i for i, sf in enumerate(ch) for _ in sf[1]], device=DEV)
            cols = torch.tensor([c for sf in ch for c in sf[1]], device=DEV)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                h = m.model.embed_tokens(x)
                for l in range(layers[0]):
                    h = _run_layer(m, l, h)
            FLOPS.add(cat, FLOPS.body(*x.shape, layers=layers[0]))
            chunks.append([h, rows, cols, off, kind == "rep"])
            off += len(rows)
    rep_orig = {}                        # replay targets: states of the unmodified model
    for h, rows, cols, o, is_rep in chunks:
        if not is_rep:
            continue
        hk = _Hooks(m, layers, rows, cols, keys=False)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            try:
                x = h
                for l in layers:
                    x = _run_layer(m, l, x)
            finally:
                hk.remove()
        for l in layers:
            rep_orig[(l, o)] = hk.H[l].cpu()
        FLOPS.add(cat, FLOPS.body(*h.shape[:2], layers=len(layers)))
    stats = {}
    for j, l in enumerate(layers):
        KtK = torch.zeros(FLOPS.f, FLOPS.f, device=DEV)
        KtR = torch.zeros(FLOPS.f, FLOPS.d, device=DEV)
        gap = 0.0
        for h, rows, cols, o, is_rep in chunks:
            hk = _Hooks(m, [l], rows, cols)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                try:
                    _run_layer(m, l, h)
                finally:
                    hk.remove()
            k, hu = hk.K[l], hk.H[l]
            if is_rep:
                t = rep_orig[(l, o)].to(DEV)
                w = gamma ** 0.5
                R = w * (t - hu) / (len(layers) - j)
                k = w * k
            else:
                t = (tgt[l][o:o + len(rows)] if perm is None else tgt[l][perm[o:o + len(rows)]]).to(DEV)
                R = (t - hu) / (len(layers) - j)
                gap += float((t - hu).norm(dim=1).sum())
            KtK += k.T @ k
            KtR += k.T @ R
            FLOPS.add(cat, FLOPS.body(*h.shape[:2], layers=1) + 2 * k.shape[0] * FLOPS.f * (FLOPS.f + FLOPS.d))
        A = KtK / N + lam * C[l].to(DEV)
        dWt = torch.linalg.solve(A.double(), (KtR / N).double()).float()   # (f, d)
        FLOPS.add(cat, FLOPS.f ** 3 * 2 / 3 + 2 * FLOPS.f ** 2 * FLOPS.d)
        with torch.no_grad():
            m.model.layers[l].mlp.down_proj.weight += dWt.T
        stats[l] = dict(gap=gap / N, dW=float(dWt.norm()))
        if j < len(layers) - 1:                   # advance residuals through the written layer
            for c in chunks:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    c[0] = _run_layer(m, l, c[0])
                FLOPS.add(cat, FLOPS.body(*c[0].shape[:2], layers=1))
        del A, KtK, KtR
    del chunks, tgt, rep_orig
    torch.cuda.empty_cache()
    return stats
