"""Shared data building and evaluation for Exp-2 (WTC vs GD on Qwen2.5-0.5B)."""
import json, os, random, sys
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]
from lalgo import llm                                                     # noqa: E402
from benchmarks.fictionworld import (FictionWorld, RELS, answer, questions, qa_prompt,  # noqa: E402
                                     known_facts)

OUT = os.path.join(ROOT, "results", "exp2")
os.makedirs(OUT, exist_ok=True)

DEMO = ("Ilsa Morvenko was born in Quito. Ilsa Morvenko founded a company called Vantrel. "
        "Ilsa Morvenko works as a nurse. Ilsa Morvenko plays the drums.\n"
        "Question: Which city is Ilsa Morvenko from?\nAnswer: Quito\n"
        "Question: Who founded Vantrel?\nAnswer: Ilsa Morvenko\n\n")


class Data:
    """Everything one (seed, n) run needs. Self-answers are generated once and cached so
    every method consumes the identical lists."""

    def __init__(self, tok, m, seed, n, n_icl=100):
        self.tok, self.seed, self.n = tok, seed, n
        path = os.path.join(OUT, f"data_seed{seed}_n{n}.pt")
        w = FictionWorld(seed)
        self.people = {"val": w.people(n), "test": w.people(n), "icl": w.people(n_icl)}
        self.bios = {k: [w.bio(p) for p in v] for k, v in self.people.items()}
        if os.path.exists(path):
            self.cache = torch.load(path)
        else:
            self.cache = {}
            llm.FLOPS.reset()
            for split in ("val", "test"):
                self.cache[split] = self._self_qa(m, split)
                self.cache[f"gen_flops_{split}"] = llm.FLOPS.c.get("gen", 0.0)
                llm.FLOPS.reset()
            torch.save(self.cache, path)

    def ctx_ids(self, split, i):
        return self.tok(DEMO + self.bios[split][i] + "\n").input_ids

    def _self_qa(self, m, split):
        tok = self.tok
        recs, prompts = [], []
        for i, p in enumerate(self.people[split]):
            ctx = self.ctx_ids(split, i)
            for rel in RELS:
                for q in questions(p, rel):
                    qi = tok(qa_prompt(q)).input_ids
                    recs.append(dict(i=i, rel=rel, ctx=ctx, q=qi))
                    prompts.append(ctx + qi)
        gens = llm.greedy(m, tok, prompts, max_new=12, cat="gen")
        correct = 0
        for r, g in zip(recs, gens):
            r["a"] = g
            r["ok"] = llm.contains(tok, g, answer(self.people[split][r["i"]], r["rel"]))
            correct += r["ok"]
        return dict(recs=recs, self_acc=correct / len(recs))

    def items(self, split):
        """Gradient-descent data: each biography once (LM loss on all tokens) + every
        (question, self-answer) pair (loss on the answer and the closing newline)."""
        out = []
        for b in self.bios[split]:
            ids = self.tok(b).input_ids + [llm.NL]
            out.append((ids, [0] + [1] * (len(ids) - 1)))
        for r in self.cache[split]["recs"]:
            ids = r["q"] + r["a"] + [llm.NL]
            out.append((ids, [0] * len(r["q"]) + [1] * (len(r["a"]) + 1)))
        return out

    def groups(self, split):
        """Write data, per person: (informed prefix = demo + biography, [(suffix, positions)])
        where suffix = question + self-answer + newline (also the uninformed sequence) and
        positions are those that predict the answer tokens and the closing newline."""
        out, cur, last = [], None, None
        for r in self.cache[split]["recs"]:
            if r["i"] != last:
                cur = (r["ctx"], [])
                out.append(cur)
                last = r["i"]
            suf = r["q"] + r["a"] + [llm.NL]
            k = len(r["a"]) + 1
            cur[1].append((suf, list(range(len(r["q"]) - 1, len(r["q"]) - 1 + k))))
        return out


class Evaluator:
    def __init__(self, tok, m):
        self.tok = tok
        path = os.path.join(OUT, "shared_eval.pt")
        if os.path.exists(path):
            S = torch.load(path)
        else:
            S = {}
            facts = known_facts()
            gens = llm.greedy(m, tok, [tok(qa_prompt(q)).input_ids for q, _ in facts], max_new=16)
            kept = [f for f, g in zip(facts, gens) if llm.contains(tok, g, f[1])]
            S["facts_all"] = len(facts)
            S["facts"] = {"val": kept[0::2], "test": kept[1::2]}
            g = torch.Generator(device="cuda").manual_seed(1234)
            samples = []
            for _ in range(10):                                 # 10 x 50 samples x 128 tokens
                x = torch.full((50, 1), tok.eos_token_id, device="cuda")
                torch.manual_seed(len(samples) + 1)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    o = m.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=128,
                                   do_sample=True, top_k=0, top_p=1.0, temperature=1.0,
                                   pad_token_id=tok.pad_token_id, eos_token_id=None)
                samples += [r.tolist() for r in o]
            S["cov_samples"], S["kl_samples"] = samples[:300], samples[300:]
            torch.save(S, path)
        self.S = S
        self.base_nll = None
        self.base_nll = self.nll(m)

    @torch.no_grad()
    def nll(self, m, bs=20, sub=4):
        """Mean per-token NLL on base-model samples; minus the base value = KL estimate."""
        tot, cnt = 0.0, 0
        for s in range(0, len(self.S["kl_samples"]), bs):
            x = torch.tensor(self.S["kl_samples"][s:s + bs], device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = m.model(input_ids=x).last_hidden_state[:, :-1]
            for j in range(0, x.shape[0], sub):          # vocab-size logits in small slices
                lg = (h[j:j + sub] @ m.lm_head.weight.T).float()
                tot += float((torch.logsumexp(lg, -1) - lg.gather(-1, x[j:j + sub, 1:, None])[..., 0]).sum())
                del lg
            cnt += x[:, 1:].numel()
        v = tot / cnt
        return v if self.base_nll is None else v - self.base_nll

    def noctx(self, m, people, heldout=False):
        tok = self.tok
        prompts, keys = [], []
        for p in people:
            for rel in RELS:
                for q in questions(p, rel, heldout):
                    prompts.append(tok(qa_prompt(q)).input_ids)
                    keys.append((rel, answer(p, rel)))
        gens = llm.greedy(m, tok, prompts)
        acc = {r: [0, 0] for r in RELS}
        for (rel, gold), g in zip(keys, gens):
            acc[rel][0] += llm.contains(tok, g, gold)
            acc[rel][1] += 1
        out = {r: a / b for r, (a, b) in acc.items()}
        out["mean"] = sum(out[r] for r in RELS) / len(RELS)
        return out

    def facts(self, m, split):
        tok = self.tok
        fs = self.S["facts"][split]
        gens = llm.greedy(m, tok, [tok(qa_prompt(q)).input_ids for q, _ in fs], max_new=16)
        return sum(llm.contains(tok, g, f[1]) for f, g in zip(fs, gens)) / len(fs)

    def icl(self, m, data):
        tok = self.tok
        prompts, golds = [], []
        for i, p in enumerate(data.people["icl"]):
            ctx = data.ctx_ids("icl", i)
            for rel in RELS:
                q = questions(p, rel)[0]
                prompts.append(ctx + tok(qa_prompt(q)).input_ids)
                golds.append(answer(p, rel))
        gens = llm.greedy(m, tok, prompts)
        return sum(llm.contains(tok, g, a) for g, a in zip(gens, golds)) / len(golds)

    def val(self, m, data):
        return dict(train=self.noctx(m, data.people["val"]), facts=self.facts(m, "val"))

    def test(self, m, data):
        return dict(train=self.noctx(m, data.people["test"]),
                    heldout=self.noctx(m, data.people["test"], heldout=True),
                    facts=self.facts(m, "test"), icl=self.icl(m, data), kl=self.nll(m))


def score(v, base_facts, tol=0.03):
    """Selection score: mean train-template accuracy, disqualified if facts drop > tol."""
    return v["train"]["mean"] if v["facts"] >= base_facts - tol else -1.0 + v["train"]["mean"] * 1e-3


def _fact_keys():
    """Entity strings of the retention facts; replay questions mentioning any are dropped."""
    import benchmarks.fictionworld as fw
    keys = set()
    for d in (fw._CAPITALS, fw._LANG, fw._CURRENCY, fw._AUTHOR, fw._FOUNDER):
        keys |= {k.replace("the ", "").lower() for k in d}
    for q, _ in fw._PERSON_FACT + fw._MISC:
        keys.add(q.lower().rstrip("?"))
    stop = {"what", "who", "which", "is", "the", "of", "in", "a", "to", "for", "was", "how", "many", "are"}
    for q, _ in fw._PERSON_FACT + fw._MISC:      # distinctive content words of misc questions
        keys |= {w for w in q.lower().rstrip("?").split() if w not in stop and len(w) > 4}
    return keys


def replay_pool(tok, m, n_qa=2000, n_txt=1000, seed=7):
    """Retention replay shared by every method: the base model's own answers to questions it
    poses itself (filtered against the retention facts) and its own general text."""
    path = os.path.join(OUT, "replay_pool.pt")
    if os.path.exists(path):
        return torch.load(path)
    keys = _fact_keys()
    torch.manual_seed(seed)
    qs, seen = [], set()
    styles = [tok("Question:").input_ids,                                   # long-form
              tok("Question: What is the largest lake in Africa?\nAnswer: Lake Victoria\n"
                  "Question: Who painted the ceiling of the Sistine Chapel?\nAnswer: Michelangelo\n"
                  "Question:").input_ids]                                    # factoid
    for prompt in styles:
        got = 0
        while got < n_qa // 2:
            x = torch.tensor([prompt] * 100, device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = m.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=30, do_sample=True,
                               top_k=0, top_p=0.95, temperature=1.0, pad_token_id=tok.pad_token_id, eos_token_id=None)
            for r in o[:, len(prompt):].tolist():
                q = tok.decode(r).split("\n")[0].strip()
                ql = q.lower()
                if got >= n_qa // 2 or not q.endswith("?") or not (4 <= len(q.split()) <= 25) or ql in seen:
                    continue
                if any(k in ql for k in keys) or "lake in africa" in ql or "sistine" in ql:
                    continue
                seen.add(ql)
                qs.append(q)
                got += 1
    P = [tok(qa_prompt(q)).input_ids for q in qs]
    ans = llm.greedy(m, tok, P, max_new=24, cat="replay_gen")
    qa = []
    for p, a in zip(P, ans):                      # end-of-answer target only if it really ended
        if len(a) == 0:
            continue
        tail = [llm.NL] if len(a) < 24 else []
        qa.append((p + a + tail, [0] * len(p) + [1] * (len(a) + len(tail))))
    txt = []
    for s in range(0, n_txt, 50):
        x = torch.full((50, 1), tok.eos_token_id, device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = m.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=64, do_sample=True,
                           top_k=0, top_p=1.0, temperature=1.0, pad_token_id=tok.pad_token_id, eos_token_id=None)
        txt += [(r, [0] + [1] * (len(r) - 1)) for r in o.tolist()]
    pool = dict(qa=qa, txt=txt, questions=qs)
    torch.save(pool, path)
    return pool
