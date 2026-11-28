"""Exp-1e: Self-Questioned Consolidation (SQC).

After a single exposure to a new biography, with zero gradient steps:
  1. the model asks itself every question form it knows about each entity in the
     text (forward AND reverse), with the biography in context;
  2. it answers in context (its own answers -- no labels are used);
  3. the states at the answer-producing positions are written into MLP output
     weights in closed form, keyed on the context-free question, with an optional
     contrastive target (subtracting a control biography) and covariance weighting.
Validation people select (layers, lambda, target type); test people are reported.
"""
import json, os, random, sys
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "experiments"), os.path.join(ROOT, "src"), ROOT]
import exp1_bioworld as E                                         # noqa: E402
from infra.model import GPT                                       # noqa: E402
from lalgo.consolidation import ConsolidatedReading, key_second_moment  # noqa: E402
from benchmarks.bioworld import KINDS                             # noqa: E402

DEV = E.DEV


@torch.no_grad()
def self_answer(model, W, ctx_prompts, n_tokens):
    """Greedy in-context answers (the model's own, possibly wrong)."""
    x, _ = E.to_batch(ctx_prompts, W)
    out = []
    for _ in range(n_tokens):
        nxt = model(x)[:, -1].argmax(-1, keepdim=True)
        out.append(nxt)
        x = torch.cat([x, nxt], 1)
    return [[W.itos[i] for i in row] for row in torch.cat(out, 1).tolist()]


def self_qa_data(model, S, people, rng, kinds=KINDS):
    """The exact data SQC consolidates: biography (single exposure) plus the model's own
    in-context answers to its own questions, as plain text for a gradient-descent baseline."""
    W = S.W
    bios = [W.bio(p, rng) for p in people]
    items = [["<bos>"] + b for b in bios]
    for kind in kinds:
        qs = [W.question(p, kind)[0] for p in people]
        k = len(W.question(people[0], kind)[1]) - 1
        answers = self_answer(model, W, [["<bos>"] + b + q for b, q in zip(bios, qs)], k)
        items += [["<bos>"] + q + a + ["."] for q, a in zip(qs, answers)]
    return items


def gd_on_items(model, S, items, epochs, lr, batch=128, seed=0):
    """Gradient descent on a fixed list of sequences, half of each batch replayed base data."""
    rng = random.Random(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0, betas=(0.9, 0.98))
    half = batch // 2
    seq = [it for _ in range(epochs) for it in items]
    rng.shuffle(seq)
    for i in range(0, len(seq), half):
        x, m = E.to_batch(seq[i:i + half] + [S.base_item(rng) for _ in range(half)], S.W)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
            loss = E.lm_loss(model, x, m)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return model


def sqc(model, S, people, layers, lam, C, contrastive, rng, controls, kinds=KINDS, chunk=256):
    W = S.W
    cr = ConsolidatedReading(model, layers, C, lam=lam)
    bios = [W.bio(p, rng) for p in people]          # the single exposure
    cbios = [W.bio(c, rng) for c in controls]
    for kind in kinds:
        qs = [W.question(p, kind)[0] for p in people]
        k = len(W.question(people[0], kind)[1]) - 1
        answers = self_answer(model, W, [["<bos>"] + b + q for b, q in zip(bios, qs)], k)
        for step in range(k):                       # each answer-producing position
            inf = [["<bos>"] + b + q + a[:step] for b, q, a in zip(bios, qs, answers)]
            un = [["<bos>"] + q + a[:step] for q, a in zip(qs, answers)]
            ctl = [["<bos>"] + cb + q + a[:step] for cb, q, a in zip(cbios, qs, answers)]
            for i in range(0, len(people), chunk):
                xi, _ = E.to_batch(inf[i:i + chunk], W)
                xu, _ = E.to_batch(un[i:i + chunk], W)
                last = lambda x: torch.full((x.shape[0],), x.shape[1] - 1, device=DEV)
                if contrastive:
                    xc, _ = E.to_batch(ctl[i:i + chunk], W)
                    cr.write(xi, last(xi), xu, last(xu), xc, last(xc))
                else:
                    cr.write(xi, last(xi), xu, last(xu))


def main(seed=0):
    S = E.Setup(seed)
    W = S.W
    ck = os.path.join(ROOT, "results", "exp1", f"base_seed{seed}.pt")

    def fresh():
        m = GPT(len(W.itos), d=256, n_layers=6, n_heads=4, d_ff=1024).to(DEV)
        m.load_state_dict(torch.load(ck, map_location=DEV))
        return m.eval()

    m0 = fresh()
    C = key_second_moment(m0, E.general_batches(S))
    base_val = E.eval_all(m0, S, S.new_val, "base/val")
    del m0
    rows, best, best_cfg = [], -2, None
    grid = [dict(layers=b, lam=lam, contrastive=c)
            for b in ([1], [2], [3], [4], [1, 2], [2, 3], [3, 4], [1, 2, 3, 4])
            for lam in (1e2, 1e3, 1e4, 1e5) for c in (False, True)]
    for cfg in grid:
        m = fresh()
        sqc(m, S, S.new_val, cfg["layers"], cfg["lam"], C, cfg["contrastive"], random.Random(11), S.new_test[:len(S.new_val)])
        r = E.eval_all(m, S, S.new_val, f"sqc/val {cfg}")
        s = E.score(r, base_val)
        rows.append(dict(cfg=cfg, val=r, score=s))
        if s > best:
            best, best_cfg = s, cfg
    m = fresh()
    sqc(m, S, S.new_test, best_cfg["layers"], best_cfg["lam"], C, best_cfg["contrastive"], random.Random(12), S.new_val[:len(S.new_test)])
    test = E.eval_all(m, S, S.new_test, f"sqc/TEST {best_cfg}")
    # ablation on test with the selected config: forward questions only (no self-asked reverse)
    m = fresh()
    sqc(m, S, S.new_test, best_cfg["layers"], best_cfg["lam"], C, best_cfg["contrastive"], random.Random(12),
        S.new_val[:len(S.new_test)], kinds=("city", "job", "proj"))
    test_fwd_only = E.eval_all(m, S, S.new_test, "sqc/TEST forward-probes-only")
    out = dict(best_cfg=best_cfg, test=test, test_forward_probes_only=test_fwd_only, tuning=rows)
    json.dump(out, open(os.path.join(ROOT, "results", "exp1", f"sqc_seed{seed}.json"), "w"), indent=1)
    print("BEST", best_cfg, json.dumps(test), flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
