"""Off-schema leakage for GD (the comparator of the CFU diagnostic): same people, same probes."""
import json, sys
from exp2_common import llm, Data, Evaluator, replay_pool, qa_prompt
seed, n, E, lr = 1, 100, int(sys.argv[1]), float(sys.argv[2])
tok, m = llm.load()
D = Data(tok, m, seed, n)
pool = replay_pool(tok, m)
rep = [(i[:48], k[:48]) for i, k in pool["qa"] + pool["txt"]]
OFF = ["What is {n}'s favorite food?", "How old is {n}?", "What languages does {n} speak?",
       "Who is {n}'s best friend?", "What car does {n} drive?"]
prompts, attrs = [], []
for p in D.people["test"]:
    for t in OFF:
        prompts.append(tok(qa_prompt(t.format(n=p["name"]))).input_ids)
        attrs.append([p["city"], p["job"], p["instrument"], p["company"]])
llm.gd(m, D.items("test"), E, lr, "down_all", replay=rep, seed=seed * 100 + E)
g = llm.greedy(m, tok, prompts)
leak = sum(llm.contains(tok, x, a) for x, a in zip(g, attrs)) / len(g)
print("DIAG_OFFSCHEMA_GD", json.dumps(dict(E=E, lr=lr, leak=leak, examples=[(tok.decode(prompts[i][-20:]), tok.decode(g[i])) for i in range(0, 40, 8)])))
