"""Conjunctive Fact Units (docs/04 §6): learning by constructing, not fitting.

A fact (entity e, relation r, answer tokens o_0..o_K) becomes K+1 units. Unit k reads the
residual x at layer L_READ at the position that must predict o_k and outputs, into the final
residual stream, a direction that raises o_k's logit:

    a(x) = relu(alpha (phi_e . xt - tau_e)) * relu(beta (psi_{r,k} . xt - tau_{r,k}))
    out  = a(x) * g * u_{o_k}           with xt = W (x - mu)   (whitened)

phi_e  = mean over e's questions (all relations, all wordings) of the relation-centred xt
psi_rk = mean over all entities of xt at answer step k of relation r
tau    = high percentile of the signature's score on everything that is NOT its own factor
g      = gain that gives the unit's own training positions a logit margin `margin`
No gradients, no loss, no fit to target states."""
import torch

from . import llm


class CFUBank:
    def __init__(self, m, layer, mu, W, margin=4.0, pct=0.999, alpha=1.0, beta=1.0):
        self.m, self.layer = m, layer
        self.mu, self.W = mu.float().to(llm.DEV), W.float().to(llm.DEV)
        self.margin, self.pct, self.alpha, self.beta = margin, pct, alpha, beta
        self.phi = self.tphi = self.psi = self.tpsi = self.g = self.uo = None
        self.unit_e = self.unit_rk = None
        self.hooks = []

    # ------------------------------------------------------------------ construction
    def build(self, X, ent, relk, tokens, final_scale, Xneg=None):
        """X: (N, d) layer-L residuals at answer-producing positions of the self-questions;
        ent: (N,) entity ids; relk: (N,) (relation, step) ids; tokens: (N,) answer token to
        predict at that position (from the self-answers); final_scale: (N,) logit change per
        unit of output along u_tok (from the final norm), used to set the gain."""
        Xt = (X.to(llm.DEV).float() - self.mu) @ self.W
        self.rk_ids, relk = torch.unique(relk, return_inverse=True)   # only (relation, step) pairs that occur
        relk, ent = relk.to(llm.DEV), ent.to(llm.DEV)
        R = len(self.rk_ids)
        psi = torch.stack([Xt[relk == r].mean(0) for r in range(R)])
        Xc = Xt - psi[relk]
        E = int(ent.max()) + 1
        phi = torch.stack([Xc[ent == e].mean(0) for e in range(E)])
        phi = phi / phi.norm(dim=1, keepdim=True)
        psi = psi / psi.norm(dim=1, keepdim=True)
        sp, sr = Xt @ phi.T, Xt @ psi.T                      # (N, E), (N, R)
        # thresholds from scores on positions that are NOT the signature's own factor
        own_e = torch.zeros_like(sp, dtype=torch.bool)
        own_e[torch.arange(len(ent)), ent] = True
        own_r = torch.zeros_like(sr, dtype=torch.bool)
        own_r[torch.arange(len(relk)), relk] = True
        # general-text positions are negatives for every signature (spec �6.2)
        if Xneg is not None:
            Gt = (Xneg.to(llm.DEV).float() - self.mu) @ self.W
            gp, gr = Gt @ phi.T, Gt @ psi.T
        else:
            gp = sp[:0]
            gr = sr[:0]
        tphi = torch.stack([torch.quantile(torch.cat([sp[~own_e[:, e], e], gp[:, e]]), self.pct) for e in range(E)])
        tpsi = torch.stack([torch.quantile(torch.cat([sr[~own_r[:, r], r], gr[:, r]]), self.pct) for r in range(R)])
        # units: one per distinct (entity, relation-step, token)
        keys = {}
        for i in range(len(ent)):
            keys.setdefault((int(ent[i]), int(relk[i]), int(tokens[i])), []).append(i)
        ue, ur, ut, gains = [], [], [], []
        for (e, r, t), idx in keys.items():
            idx = torch.tensor(idx, device=llm.DEV)
            a = torch.relu(self.alpha * (sp[idx, e] - tphi[e])) * torch.relu(self.beta * (sr[idx, r] - tpsi[r]))
            med = float(a.median())
            ue.append(e); ur.append(r); ut.append(t)
            gains.append(self.margin / (med * float(final_scale[idx].mean())) if med > 0 else 0.0)
        self.phi, self.psi, self.tphi, self.tpsi = phi, psi, tphi, tpsi
        self.unit_e = torch.tensor(ue, device=llm.DEV)
        self.unit_rk = torch.tensor(ur, device=llm.DEV)
        self.unit_tok = torch.tensor(ut, device=llm.DEV)
        self.g = torch.tensor(gains, device=llm.DEV)
        n_dead = int((self.g == 0).sum())
        return dict(units=len(ue), dead_units=n_dead, flops=2 * X.shape[0] * X.shape[1] ** 2)

    # ------------------------------------------------------------------ inference
    def contribution(self, x):
        """x: (..., d) residual at layer L_READ -> (..., d) added to the final residual."""
        xt = (x.float() - self.mu) @ self.W
        a = torch.relu(self.alpha * (xt @ self.phi[self.unit_e].T - self.tphi[self.unit_e])) * \
            torch.relu(self.beta * (xt @ self.psi[self.unit_rk].T - self.tpsi[self.unit_rk]))
        U = self.out_dirs                                          # (units, d)
        return (a * self.g) @ U

    def attach(self, out_dirs):
        """out_dirs: (units, d) final-residual directions that raise each unit's token."""
        self.out_dirs = out_dirs.float()
        store = {}

        def read(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            store["x"] = h

        def write(mod, inp):
            h = inp[0]
            return (h + self.contribution(store["x"]).to(h.dtype),)

        self.hooks = [self.m.model.layers[self.layer].register_forward_hook(read),
                      self.m.model.norm.register_forward_pre_hook(write)]

    def detach(self):
        for h in self.hooks:
            h.remove()
        self.hooks = []


class CFUSoft:
    """CFU v1 (docs/04 §8): competitive conjunction.

    a_u(x) = p(e_u | x) * p(rk_u | x),  p(.|x) = softmax([S xt, b] / T)   (one 'none' option)
    out    = sum_u a_u * g_u * u_tok(u),  g_u = M * rms_med / |gamma * E_tok|  (fixed logit gain M)
    b = 99th percentile of the best signature score on negative positions; T = tau * std of
    own-signature scores. Negatives: general text and the model's own general-topic questions."""

    def __init__(self, m, layer, mu, W, margin=8.0, tau=0.2):
        self.m, self.layer = m, layer
        self.mu, self.W = mu.float().to(llm.DEV), W.float().to(llm.DEV)
        self.margin, self.tau = margin, tau
        self.hooks = []

    def build(self, X, ent, relk, tokens, Xneg, tok_norm, rms_med):
        Xt = (X.to(llm.DEV).float() - self.mu) @ self.W
        Gt = (Xneg.to(llm.DEV).float() - self.mu) @ self.W
        _, relk = torch.unique(relk, return_inverse=True)
        relk, ent = relk.to(llm.DEV), ent.to(llm.DEV)
        R, E = int(relk.max()) + 1, int(ent.max()) + 1
        psi = torch.stack([Xt[relk == r].mean(0) for r in range(R)])
        Xc = Xt - psi[relk]
        phi = torch.stack([Xc[ent == e].mean(0) for e in range(E)])
        self.phi = phi / phi.norm(dim=1, keepdim=True)
        self.psi = psi / psi.norm(dim=1, keepdim=True)
        own_e = (Xt * self.phi[ent]).sum(1)
        own_r = (Xt * self.psi[relk]).sum(1)
        self.b_e = torch.quantile((Gt @ self.phi.T).max(1).values, 0.99)
        self.b_r = None   # relation factor: plain softmax; gating against unrelated inputs is the entity factor's job
        self.T_e = self.tau * own_e.std()
        self.T_r = self.tau * own_r.std()
        keys = {}
        for i in range(len(ent)):
            keys.setdefault((int(ent[i]), int(relk[i]), int(tokens[i])), i)
        ks = list(keys)
        self.unit_e = torch.tensor([k[0] for k in ks], device=llm.DEV)
        self.unit_rk = torch.tensor([k[1] for k in ks], device=llm.DEV)
        self.unit_tok = torch.tensor([k[2] for k in ks], device=llm.DEV)
        self.g = (self.margin * rms_med / tok_norm[self.unit_tok]).float()
        # diagnostics: activation of each training position's own unit
        a_own = self._probs(Xt)
        pe, pr = a_own
        act = pe[torch.arange(len(ent)), ent] * pr[torch.arange(len(relk)), relk]
        neg = self._probs(Gt)
        neg_act = (neg[0][:, :-1].max(1).values * neg[1].max(1).values)
        pe_own = pe[torch.arange(len(ent)), ent]
        pr_own = pr[torch.arange(len(relk)), relk]
        return dict(units=len(ks), own_act_median=float(act.median()), own_act_p10=float(act.quantile(0.1)),
                    own_pe_median=float(pe_own.median()), own_pr_median=float(pr_own.median()),
                    neg_pe_p99=float(neg[0][:, :-1].max(1).values.quantile(0.99)),
                    neg_act_p99=float(neg_act.quantile(0.99)), flops=2 * X.shape[0] * X.shape[1] ** 2)

    def _probs(self, xt):
        se = torch.cat([xt @ self.phi.T, self.b_e.expand(*xt.shape[:-1], 1)], -1) / self.T_e
        sr = (xt @ self.psi.T) / self.T_r
        return torch.softmax(se, -1), torch.softmax(sr, -1)

    def contribution(self, x):
        xt = (x.float() - self.mu) @ self.W
        pe, pr = self._probs(xt)
        a = pe[..., self.unit_e] * pr[..., self.unit_rk]
        return (a * self.g) @ self.out_dirs

    def attach(self, out_dirs):
        self.out_dirs = out_dirs.float()
        store = {}

        def read(mod, inp, out):
            store["x"] = out[0] if isinstance(out, tuple) else out

        def write(mod, inp):
            h = inp[0]
            return (h + self.contribution(store["x"]).to(h.dtype),)

        self.hooks = [self.m.model.layers[self.layer].register_forward_hook(read),
                      self.m.model.norm.register_forward_pre_hook(write)]

    def detach(self):
        for h in self.hooks:
            h.remove()
        self.hooks = []


class CFUPointer:
    """CFU v2 (docs/04 §9): the entity factor is a constructed POINTER to the entity's own tokens.

    entity gate  g_e(t) = sigmoid((max_{j<=t} phi_e . xt_j - b) / T)   on layer-LE residuals of every
                 earlier position (cumulative max; a running max during KV-cached decoding)
    relation     p(rk | x_t) = softmax(psi . xt_t / T_r)              at the answer position, layer LR
    unit         a_u(t) = g_{e_u}(t) * p(rk_u | x_t);  out = sum_u a_u g_u u_tok(u) into the final residual
    phi_e = mean whitened state at the last token of e's mention (training wordings);
    b = 99th percentile of the per-sequence max score on negatives (general text, own general questions)."""

    def __init__(self, m, le, lr_, mu_e, W_e, mu_r, W_r, margin=24.0, tau_r=0.1, per_entity=False):
        self.m, self.le, self.lr = m, le, lr_
        self.per_entity = per_entity
        self.mu_e, self.W_e = mu_e.float().to(llm.DEV), W_e.float().to(llm.DEV)
        self.mu_r, self.W_r = mu_r.float().to(llm.DEV), W_r.float().to(llm.DEV)
        self.margin, self.tau_r = margin, tau_r
        self.hooks, self.state = [], {}

    def build(self, Xe, ent_e, Xr, ent_r, relk, tokens, neg_max, tok_norm, rms_med):
        """Xe: (Ne, d) layer-LE states at mention ends, ent_e their entity ids;
        Xr: (Nr, d) layer-LR states at answer-producing positions with ent_r, relk, tokens;
        neg_max: (Nneg, E) per-negative-sequence max of whitened entity scores (computed by caller
        after phi is set -> pass a callable)."""
        Xet = (Xe.to(llm.DEV).float() - self.mu_e) @ self.W_e
        ent_e = ent_e.to(llm.DEV)
        E = int(max(int(ent_e.max()), int(ent_r.max()))) + 1
        phi = torch.stack([Xet[ent_e == e].mean(0) for e in range(E)])
        self.phi = phi / phi.norm(dim=1, keepdim=True)
        own = (Xet * self.phi[ent_e]).sum(1)
        nm = neg_max(self)                                     # (Nneg,) best entity score per negative sequence
        b99 = torch.quantile(nm, 0.99)
        if not self.per_entity:
            self.b = b99 + 0.5 * (own.median() - b99)        # threshold midway between negatives' tail and own median
            self.T = (own.median() - self.b) / 6.0             # negatives' p99 gets gate sigmoid(-6), own median sigmoid(+6)
        else:
            # per entity: negatives are general text AND every other learned entity's mentions
            S = Xet @ self.phi.T                               # (Ne, E)
            b, T = torch.empty(E, device=llm.DEV), torch.empty(E, device=llm.DEV)
            for e in range(E):
                mine = ent_e == e
                own_e = S[mine, e].median()
                neg_e = torch.maximum(b99, S[~mine, e].max())
                b[e] = neg_e + 0.5 * (own_e - neg_e)
                T[e] = ((own_e - b[e]) / 6.0).clamp_min(1e-3)
            self.b, self.T = b, T
            own = own                                          # gates below use per-entity b, T
        Xrt = (Xr.to(llm.DEV).float() - self.mu_r) @ self.W_r
        _, relk = torch.unique(relk, return_inverse=True)
        relk = relk.to(llm.DEV)
        R = int(relk.max()) + 1
        psi = torch.stack([Xrt[relk == r].mean(0) for r in range(R)])
        self.psi = psi / psi.norm(dim=1, keepdim=True)
        self.T_r = self.tau_r * (Xrt * self.psi[relk]).sum(1).std()
        keys = {}
        for i in range(len(ent_r)):
            keys.setdefault((int(ent_r[i]), int(relk[i]), int(tokens[i])), i)
        ks = list(keys)
        self.unit_e = torch.tensor([k[0] for k in ks], device=llm.DEV)
        self.unit_rk = torch.tensor([k[1] for k in ks], device=llm.DEV)
        self.unit_tok = torch.tensor([k[2] for k in ks], device=llm.DEV)
        self.g = (self.margin * rms_med / tok_norm[self.unit_tok]).float()
        bb = self.b[ent_e] if self.per_entity else self.b
        TT = self.T[ent_e] if self.per_entity else self.T
        gate_own = torch.sigmoid((own - bb) / TT)
        neg_gate = torch.sigmoid((nm - (self.b.min() if self.per_entity else self.b)) / (self.T.max() if self.per_entity else self.T))
        return dict(units=len(ks), own_gate_median=float(gate_own.median()), own_gate_p10=float(gate_own.quantile(0.1)),
                    neg_gate_p99=float(neg_gate.quantile(0.99)), b=float(self.b.mean()), T=float(self.T.mean()),
                    flops=2 * (Xe.shape[0] + Xr.shape[0]) * Xe.shape[1] ** 2)

    def entity_scores(self, x):
        return ((x.float() - self.mu_e) @ self.W_e) @ self.phi.T

    def attach(self, out_dirs):
        self.out_dirs = out_dirs.float()
        st = self.state

        def read_e(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            s = self.entity_scores(h)                          # (B, T, E)
            if h.shape[1] > 1 or "run" not in st or st["run"].shape[0] != h.shape[0]:
                c = torch.cummax(s, dim=1).values              # prefill: cumulative max over positions
            else:
                c = torch.maximum(st["run"][:, None], s)       # KV-cached decode step: running max
            st["run"] = c[:, -1]
            st["gate"] = torch.sigmoid((c - self.b) / self.T)

        def read_r(mod, inp, out):
            st["x_r"] = out[0] if isinstance(out, tuple) else out

        def write(mod, inp):
            h = inp[0]
            xr = (st["x_r"].float() - self.mu_r) @ self.W_r
            pr = torch.softmax((xr @ self.psi.T) / self.T_r, -1)
            out = torch.zeros(*h.shape, device=h.device, dtype=torch.float32)
            for u0 in range(0, len(self.unit_e), 4096):            # unit chunks bound the (B, T, U) memory
                sl = slice(u0, u0 + 4096)
                a = st["gate"][..., self.unit_e[sl]] * pr[..., self.unit_rk[sl]]
                out += (a * self.g[sl]) @ self.out_dirs[sl]
            return (h + out.to(h.dtype),)

        self.hooks = [self.m.model.layers[self.le].register_forward_hook(read_e),
                      self.m.model.layers[self.lr].register_forward_hook(read_r),
                      self.m.model.norm.register_forward_pre_hook(write)]

    def detach(self):
        for h in self.hooks:
            h.remove()
        self.hooks = []
        self.state.clear()
