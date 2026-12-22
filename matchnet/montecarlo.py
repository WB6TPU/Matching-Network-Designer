"""Monte Carlo tolerance analysis, statistics and component sensitivity.

Adapted from RF Filter Designer rev50 (FilterMonteCarloRun, mc_sensitivity, …)
for matching networks.

Every part gets its own random multiplier (1 + δ) per trial, with δ uniform in
[−tol, +tol] or Gaussian with σ = tol/3, clipped at ±tol.  The nominal network
is the selected one as built (standard values, Q, tuning, ESR compensation,
line model).  Lumped parts vary their L or C.  A line or stub varies its
electrical length θ and its impedance Zc separately ("TL3 θ", "TL3 Zc"); a
tapered line is one item.

Results per trial:
  f_match   frequency of the best match (min |Γ|) — shows detuning
  edge_lo / edge_hi   where the return loss crosses the RL level around f_match
  bw        edge_hi − edge_lo
  rl_f0, loss_f0      return loss and total (transducer) loss at f0
  worst_rl, worst_loss   over the band, when one is set
  markers   RL and loss at the response-tab markers (nominal frequencies)
plus the complex Γ at f0 (or over the band), used for the reflection
sensitivity, and Zin at f0 (and the band edges) for the Smith-chart cloud.

Board parameters (v0.10.1).  On a network with physical lines (microstrip,
stripline, CPW, coax) the properties of the board can vary too: εr, the
dielectric height h (stripline: ground spacing b), the CPW slot s, the
conductor thickness t and tan δ.  These are global: one draw per trial,
shared by every line on that board.  The board is etched to the nominal
artwork, so a trial keeps each line's drawn width and length (after its own
θ / Zc variation, which stands for length and width tolerance) and evaluates
them on the perturbed board — re-synthesising the width for Zc would hide the
variation.  Board parameters are off (0 %) unless set.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence

import numpy as np

MC_MAX_ITERATIONS = 5000
MC_MAX_DRAWN = 1000              # trial curves drawn in 'All curves' mode (extremes use every trial)
MC_DISTRIBUTIONS = (("uniform", "Uniform (±tol)"), ("gaussian", "Gaussian (tol = 3σ)"))
MC_SENS_MIN_EXTRA = 10           # trials needed beyond the number of parts
MC_TRACE_COLORS = {"RL": "#c0392b", "LOSS": "#1f4fbf"}
MC_NOM_COLOR = "#109010"         # nominal response (green, as in RF Filter Designer)
MC_SENS_VIEWS = (("freq", "Frequencies + Γ"), ("loss", "Loss + Γ"), ("all", "All results"))
MC_SENS_VALUES = (("effect", "Effect (1σ)"), ("share", "Share of variance"),
                  ("slope", "Slope per 1 %"))


@dataclass
class MCPart:
    ref: str                  # "L1", "C2", "TL3 θ", "TL3 Zc"
    kind: str                 # "L", "C", "theta" or "zc"
    desc: str                 # "series L", "open stub", …
    value: float              # nominal: H, F, total θ in rad, Ω, or the board value (SI)
    idx: tuple                # indices into net.elements
    field: str = ""           # board parameters: the line-model field ("er", "h", …)


# Board (line-model) parameters that can vary, per model kind: (field, short name)
BOARD_FIELDS = {
    "microstrip": (("er", "εr"), ("h", "h"), ("t", "t"), ("tand", "tanδ")),
    "stripline": (("er", "εr"), ("b", "b"), ("t", "t"), ("tand", "tanδ")),
    "cpw": (("er", "εr"), ("h", "h"), ("s", "s"), ("t", "t"), ("tand", "tanδ")),
    "coax": (("er", "εr"), ("tand", "tanδ")),
}
BOARD_DESC = {"microstrip": "MS board", "stripline": "SL board", "cpw": "CPW board",
              "coax": "coax diel."}
BOARD_LONG = {"er": "relative permittivity εr", "h": "dielectric height h",
              "b": "ground-plane spacing b", "s": "CPW slot width s",
              "t": "conductor thickness t", "tand": "loss tangent tan δ"}
# Typical laminate / fabrication tolerances, ± % (the "Typical board" button)
BOARD_TYPICAL = {"er": 2.0, "h": 10.0, "b": 10.0, "s": 10.0, "t": 20.0, "tand": 15.0}


def mc_parts(net) -> List[MCPart]:
    """The varied parts of a network, source → load, named like the schematic."""
    index = {id(e): i for i, e in enumerate(net.elements)}
    out = []
    for i, (grp, els) in enumerate(net.display_items(), 1):
        e = els[0]
        idx = tuple(index[id(x)] for x in els)
        if e.is_distributed:
            desc = "taper" if grp else e.position
            out.append(MCPart(f"TL{i} θ", "theta", desc, float(sum(x.theta for x in els)), idx))
            out.append(MCPart(f"TL{i} Zc", "zc", desc, float(e.zc), idx))
        elif e.is_lc:          # transformers (exact ratio) and S-blocks (measured) do not vary
            t = e.component_type
            out.append(MCPart(f"{t}{i}", t, f"{e.kind} {t}", float(e.component_value(net.f0)), idx))
    return out


def _boards(net):
    """[(line model, element indices)] for the distributed elements, one entry
    per distinct board."""
    groups: Dict = {}
    for i, e in enumerate(net.elements):
        if e.is_distributed and e.sub is not None:
            groups.setdefault(e.sub, []).append(i)
    return list(groups.items())


def mc_board_params(net) -> List[MCPart]:
    """The board parameters of a network's line models (empty for ideal lines
    and lumped networks).  Fields that are zero (t = 0, tan δ = 0) are left out.
    Refs are "εr", "h", …; with more than one board "B1 εr", "B2 εr", …"""
    boards = _boards(net)
    out = []
    for b, (sub, idx) in enumerate(boards, 1):
        fields = BOARD_FIELDS.get(getattr(sub, "kind", ""), ())
        pre = f"B{b} " if len(boards) > 1 else ""
        for fname, short in fields:
            v = float(getattr(sub, fname, 0.0) or 0.0)
            if v > 0:
                out.append(MCPart(pre + short, "board", BOARD_DESC.get(sub.kind, "board"),
                                  v, tuple(idx), fname))
    return out


def mc_draw_factors(tol_frac, dist, rng) -> np.ndarray:
    """Random multipliers (1 + δ) for one trial (tol as fractions, 0.05 = 5 %)."""
    tol = np.asarray(tol_frac, dtype=float)
    if dist == "gaussian":
        d = np.clip(rng.normal(0.0, 1.0, tol.size) * tol / 3.0, -tol, tol)
    else:
        d = rng.uniform(-1.0, 1.0, tol.size) * tol
    return 1.0 + d


def apply_factors(net, parts: Sequence[MCPart], factors):
    """Copy of ``net`` with every part scaled by its factor.  Board parameters
    perturb the line model of their lines, with the drawn geometry held."""
    els = list(net.elements)
    board: Dict[tuple, dict] = {}
    for p, fac in zip(parts, factors):
        if fac == 1.0:
            continue
        if p.kind == "board":
            board.setdefault(p.idx, {})[p.field] = p.value * fac
            continue
        for i in p.idx:
            e = els[i]
            if p.kind == "theta":
                els[i] = replace(e, theta=e.theta * fac)
            elif p.kind == "zc":
                els[i] = replace(e, zc=e.zc * fac)
            else:
                els[i] = e.with_tune(e.component_value(net.f0) * fac)
    for idx, changes in board.items():
        sub = els[idx[0]].sub
        new = replace(sub, **changes)
        for i in idx:
            e = els[i]
            if e.phys is None:       # the artwork: drawn on the nominal board (with θ, Zc varied)
                w, length = sub.geometry(e.zc, e.theta, net.f0)
                e = replace(e, phys=(w, length))
            els[i] = replace(e, sub=new)
    return replace(net, elements=els)


def _db_rl(g):
    return -20 * np.log10(np.maximum(np.abs(g), 1e-15))


def _db_loss(gt):
    return -10 * np.log10(np.maximum(np.asarray(gt, dtype=float), 1e-30))


class MonteCarloRun:
    """One Monte Carlo run: the nominal analysis plus trials added in batches
    (so the GUI can draw while it runs).  Traces are stored as RL and total
    loss in dB (float32)."""

    def __init__(self, net, freqs, tolerances_pct, dist: str = "uniform",
                 seed: Optional[int] = None, rl_level: float = 10.0, band=None,
                 marker_freqs=(), marker_labels=(), unit_scale: float = 1e6, unit: str = "MHz",
                 title: str = "", board_tol: Optional[Dict[str, float]] = None):
        self.net = net
        self.parts = mc_parts(net)
        tol = np.asarray(tolerances_pct, dtype=float)
        if tol.size != len(self.parts):
            raise ValueError("one tolerance per part is needed")
        self.n_parts = len(self.parts)
        bt = board_tol or {}
        board = [p for p in mc_board_params(net) if bt.get(p.ref, 0.0) > 0]
        self.parts = self.parts + board
        tol = np.concatenate([tol, [float(bt[p.ref]) for p in board]])
        if np.any(tol < 0) or np.any(tol >= 100):
            raise ValueError("tolerances must be from 0 to 99 %")
        if not self.parts:
            raise ValueError("the network has no parts to vary")
        self.tol = tol / 100.0
        self.dist, self.seed = dist, seed
        self.rng = np.random.default_rng(seed)
        self.f = np.asarray(freqs, dtype=float)
        self.f0 = float(net.f0)
        self.rl_level = float(rl_level)
        self.band = None if band is None else (float(band[0]), float(band[1]))
        self.marker_freqs = np.asarray(list(marker_freqs), dtype=float)
        self.marker_labels = list(marker_labels)
        self.unit_scale, self.unit = unit_scale, unit
        self.title = title or net.label
        if self.band is not None:
            lo, hi = self.band
            inner = self.f[(self.f > lo) & (self.f < hi)]
            self.band_f = np.concatenate([[lo], inner, [hi]])
        else:
            self.band_f = np.zeros(0)
        # extra exact points: f0, the markers, the band grid
        self._pts = np.concatenate([[self.f0], self.marker_freqs, self.band_f])
        self.nominal, nrl, nloss, self.nominal_zin = self._evaluate(net)
        self.nominal_traces = {"RL": nrl, "LOSS": nloss}
        self.runs = {"RL": [], "LOSS": []}
        self.summaries: List[dict] = []
        self.factors: List[np.ndarray] = []
        self.gammas: List[np.ndarray] = []
        self.zins: List[np.ndarray] = []

    # ---- one circuit
    def _evaluate(self, net):
        f = self.f
        g = np.asarray(net.gamma(f), dtype=complex)
        rl = _db_rl(g)
        loss = _db_loss(net.transducer_gain(f))
        gp = np.asarray(net.gamma(self._pts), dtype=complex)
        lp = _db_loss(net.transducer_gain(self._pts))
        n_m = self.marker_freqs.size
        out = {"rl_f0": float(_db_rl(gp[0])), "loss_f0": float(lp[0])}
        out["markers"] = (np.stack([_db_rl(gp[1:1 + n_m]), lp[1:1 + n_m]], axis=1)
                          if n_m else np.zeros((0, 2)))
        if self.band_f.size:
            gb, lb = gp[1 + n_m:], lp[1 + n_m:]
            out["worst_rl"] = float(np.min(_db_rl(gb)))
            out["worst_loss"] = float(np.max(lb))
            gam = gb
        else:
            out["worst_rl"] = out["worst_loss"] = None
            gam = gp[:1]
        # best match and the RL-level edges around it.  Refinement re-evaluates the
        # bracketing sweep interval on a fine grid (vectorised, as RF Filter Designer
        # does), so results do not depend on the sweep spacing.
        absg = np.abs(g)
        k = int(np.nanargmin(absg)) if np.isfinite(absg).any() else 0
        fm = None
        if 0 < k < f.size - 1:
            ff = np.linspace(f[k - 1], f[k + 1], 41)
            a2 = np.abs(np.asarray(net.gamma(ff))) ** 2
            j = int(np.argmin(a2))
            if 0 < j < ff.size - 1:          # |Γ|² is quadratic in f near the match
                y0, y1, y2 = a2[j - 1], a2[j], a2[j + 1]
                den = y0 - 2 * y1 + y2
                t = 0.5 * (y0 - y2) / den if den > 0 else 0.0
                fm = float(ff[j] + max(-1.0, min(1.0, t)) * (ff[1] - ff[0]))
            else:
                fm = float(ff[j])
        out["f_match"] = fm

        def crossing(a, b):
            ff = np.linspace(a, b, 33)
            yy = _db_rl(np.asarray(net.gamma(ff))) - self.rl_level
            idx = np.nonzero((yy[1:] >= 0) != (yy[:-1] >= 0))[0]
            if not idx.size:
                return 0.5 * (a + b)
            i = idx[0]
            t = yy[i] / (yy[i] - yy[i + 1]) if yy[i] != yy[i + 1] else 0.0
            return float(ff[i] + t * (ff[i + 1] - ff[i]))

        lo_e = hi_e = None
        if rl[k] >= self.rl_level:
            j = k
            while j > 0 and rl[j - 1] >= self.rl_level:
                j -= 1
            if j > 0:
                lo_e = crossing(f[j - 1], f[j])
            j = k
            while j < f.size - 1 and rl[j + 1] >= self.rl_level:
                j += 1
            if j < f.size - 1:
                hi_e = crossing(f[j], f[j + 1])
        out["edge_lo"], out["edge_hi"] = lo_e, hi_e
        out["bw"] = (hi_e - lo_e) if (lo_e is not None and hi_e is not None) else None
        zpts = [self.f0] + ([self.band[0], self.band[1]] if self.band else [])
        zin = np.asarray(net.zin(np.array(zpts)), dtype=complex)
        out["_gamma"] = gam
        return out, rl.astype(np.float32), loss.astype(np.float32), zin

    @property
    def n(self) -> int:
        return len(self.summaries)

    def run(self, count: int, keep_traces: bool = True) -> None:
        """Run ``count`` more trials."""
        for _ in range(count):
            fac = mc_draw_factors(self.tol, self.dist, self.rng)
            s, rl, loss, zin = self._evaluate(apply_factors(self.net, self.parts, fac))
            self.gammas.append(s.pop("_gamma").astype(np.complex64))
            self.summaries.append(s)
            self.factors.append(fac)
            self.zins.append(zin)
            if keep_traces:
                self.runs["RL"].append(rl)
                self.runs["LOSS"].append(loss)

    # ---- results
    def passes(self, rl_spec: Optional[float] = None, loss_spec: Optional[float] = None):
        """Boolean array: trials meeting the specs (RL ≥ rl_spec, loss ≤ loss_spec),
        over the band when one is set, else at f0.  None when no spec is given."""
        if rl_spec is None and loss_spec is None:
            return None
        ok = np.ones(self.n, dtype=bool)
        for i, t in enumerate(self.summaries):
            rl = t["worst_rl"] if self.band else t["rl_f0"]
            lo = t["worst_loss"] if self.band else t["loss_f0"]
            if rl_spec is not None and not rl >= rl_spec:
                ok[i] = False
            if loss_spec is not None and not lo <= loss_spec:
                ok[i] = False
        return ok

    def _where(self) -> str:
        if self.band:
            s = self.unit_scale
            return f"over {self.band[0] / s:.6g} – {self.band[1] / s:.6g} {self.unit}"
        return "at f₀"

    def statistics(self, rl_spec: Optional[float] = None, loss_spec: Optional[float] = None) -> str:
        """Text table of the spread of the key results over all trials."""
        if not self.summaries:
            return ""
        nom = self.nominal
        u, sc = self.unit, self.unit_scale
        dist = dict(MC_DISTRIBUTIONS)[self.dist]
        pt = self.tol[:self.n_parts]
        if pt.size == 0:
            tol_txt = "no parts varied"
        else:
            tol_txt = (f"±{100 * pt[0]:g} % on every part" if np.all(pt == pt[0])
                       else f"±{100 * pt.min():g} to ±{100 * pt.max():g} % per part")
        bp = self.parts[self.n_parts:]
        if bp:
            tol_txt += "; board " + ", ".join(
                f"{p.ref} ±{100 * t:g} %" for p, t in zip(bp, self.tol[self.n_parts:]))
        lines = [f"{self.title}: {self.n} trials, {dist}, {tol_txt}"
                 + (f", seed {self.seed}" if self.seed is not None else ""), "",
                 f"{'':28}{'nominal':>10}{'mean':>10}{'σ':>9}{'min':>10}{'max':>10}"]

        def row(name, key, freq=False, idx=None):
            if idx is None:
                vals = np.array([t[key] for t in self.summaries if t[key] is not None], dtype=float)
                n0 = nom[key]
            else:
                vals = np.array([t["markers"][idx] for t in self.summaries], dtype=float)
                n0 = nom["markers"][idx]
            if freq:
                vals = vals / sc
                n0 = None if n0 is None else n0 / sc
            missing = self.n - vals.size
            if vals.size == 0 or n0 is None:
                lines.append(f"{name:28}{'not found in the sweep':>49}")
                return
            fmt = (lambda v: f"{v:10.5g}") if freq else (
                lambda v: f"{'> 99':>10}" if v > 99 else f"{v:10.3f}")
            sd = vals.std(ddof=1) if vals.size > 1 else 0.0
            txt = f"{name:28}{fmt(n0)}{fmt(vals.mean())}{sd:9.4g}{fmt(vals.min())}{fmt(vals.max())}"
            if freq and n0:
                txt += f"  ({(vals.min() / n0 - 1) * 100:+.2f} / {(vals.max() / n0 - 1) * 100:+.2f} %)"
            lines.append(txt)
            if missing:
                lines.append(f"{'':28}({missing} trial{'s' if missing != 1 else ''} without it, excluded)")

        row(f"Best-match frequency ({u})", "f_match", freq=True)
        lvl = f"{self.rl_level:g}"
        row(f"Lower RL={lvl} dB edge ({u})", "edge_lo", freq=True)
        row(f"Upper RL={lvl} dB edge ({u})", "edge_hi", freq=True)
        row(f"RL≥{lvl} dB bandwidth ({u})", "bw", freq=True)
        row("Return loss at f₀ (dB)", "rl_f0")
        row("Total loss at f₀ (dB)", "loss_f0")
        if self.band:
            row("Worst RL in band (dB)", "worst_rl")
            row("Worst loss in band (dB)", "worst_loss")
            lines.append(f"{'':28}(band: {self._where()[5:]})")
        if self.marker_labels:
            lines += ["", "At the markers (nominal frequencies):"]
            for mm, label in enumerate(self.marker_labels):
                head = f"{label} {self.marker_freqs[mm] / sc:.5g} {u} "
                row(f"{head}RL (dB)", None, idx=(mm, 0))
                row(f"{' ' * len(head)}loss (dB)", None, idx=(mm, 1))
        ok = self.passes(rl_spec, loss_spec)
        if ok is not None:
            spec = " and ".join(([f"RL ≥ {rl_spec:g} dB"] if rl_spec is not None else [])
                                + ([f"loss ≤ {loss_spec:g} dB"] if loss_spec is not None else []))
            nom_rl = nom["worst_rl"] if self.band else nom["rl_f0"]
            nom_lo = nom["worst_loss"] if self.band else nom["loss_f0"]
            nom_ok = ((rl_spec is None or nom_rl >= rl_spec)
                      and (loss_spec is None or nom_lo <= loss_spec))
            n_ok = int(ok.sum())
            lines += ["", f"Yield: {100 * n_ok / self.n:.1f} % of trials ({n_ok} of {self.n}) have "
                          f"{spec} {self._where()} (nominal {'meets' if nom_ok else 'fails'} it)"]
        return "\n".join(lines)


# ---------------------------------------------------------------- sensitivity
def _lsq_metric(X, y, keep):
    """Least-squares fit of y to the part deviations X (rows kept): slope b, variance
    terms, share, R² and the σ of y (as in RF Filter Designer)."""
    Xk, yk = X[keep], y[keep]
    Xc = Xk - Xk.mean(axis=0)
    yc = yk - yk.mean()
    b, *_ = np.linalg.lstsq(Xc, yc, rcond=None)
    var_y = float(yc @ yc) / (yk.size - 1)
    var_x = (Xc * Xc).sum(axis=0) / (yk.size - 1)
    res = yc - Xc @ b
    r2 = 1.0 - float(res @ res) / float(yc @ yc) if var_y > 0 else 0.0
    terms = b * b * var_x
    total = terms.sum() + float(res @ res) / (yk.size - 1)
    share = terms / total if total > 0 else np.zeros_like(b)
    return b, var_x, share, r2, math.sqrt(var_y), int(yk.size)


FREQ_METRICS = (("f_match", "Best-match freq"), ("edge_lo", "Lower RL edge"),
                ("edge_hi", "Upper RL edge"), ("bw", "RL bandwidth"))
LOSS_METRICS = (("loss_f0", "Loss at f₀"), ("worst_loss", "Worst loss in band"))


def mc_sensitivity(run: MonteCarloRun) -> Optional[dict]:
    """Component sensitivities from the trials of a run.

    Each result y is fitted by least squares to all part deviations at once,
    y ≈ y0 + Σ b_i δ_i (δ_i = x_i/x_i,nom − 1); a part's share of the spread
    is b_i² var(δ_i) / (Σ_j b_j² var(δ_j) + residual variance).  Frequencies
    get a normalised slope (∂f/f)/(∂x/x) in %/%; levels are in dB per +1 %.

    The reflection is fitted as the complex Γ (at f0, or at every band
    frequency), not as a return loss: near a match |Γ| is V-shaped in every
    part value, which no linear fit can follow.  Its "slope" is the rms |∂Γ|
    for +1 % on the part, in dB.  Returns None if there are too few trials."""
    if run is None or run.n < len(run.parts) + MC_SENS_MIN_EXTRA:
        return None
    X = np.array(run.factors, dtype=float) - 1.0
    out = {"parts": [(p.ref, p.kind, p.desc) for p in run.parts], "n": run.n, "metrics": {}}
    nom = run.nominal
    need = len(run.parts) + MC_SENS_MIN_EXTRA
    sc, u = run.unit_scale, run.unit
    for key, label in FREQ_METRICS:
        raw = [t[key] for t in run.summaries]
        keep = np.array([v is not None for v in raw])
        y0 = nom[key]
        if y0 is None or keep.sum() < need:
            continue
        y = np.array([v if v is not None else np.nan for v in raw], dtype=float)
        b, var_x, share, r2, sig, n = _lsq_metric(X, y, keep)
        slope = b / y0
        lc = np.array([k in ("L", "C", "theta") for _, k, _ in out["parts"]])
        out["metrics"][key] = dict(effect=np.abs(b) * np.sqrt(var_x) / sc, effect_unit=u,
                                   label=label, unit="%/%", slope=slope, share=share, r2=r2,
                                   sigma=sig / sc, n=n, sum_slope=float(slope[lc].sum()),
                                   trace="RL", kind="freq")
    for key, label in LOSS_METRICS:
        raw = [t[key] for t in run.summaries]
        if nom[key] is None:
            continue
        y = np.array([v if v is not None else np.nan for v in raw], dtype=float)
        keep = np.isfinite(y)
        if keep.sum() < need:
            continue
        b, var_x, share, r2, sig, n = _lsq_metric(X, y, keep)
        out["metrics"][key] = dict(effect=np.abs(b) * np.sqrt(var_x), effect_unit="dB",
                                   label=label, unit="dB/%", slope=b * 0.01, share=share, r2=r2,
                                   sigma=sig, n=n, sum_slope=None, trace="LOSS", kind="loss")
    if len(run.gammas) == run.n:
        Y = np.array(run.gammas, dtype=complex)
        Xc = X - X.mean(axis=0)
        Yc = Y - Y.mean(axis=0)
        G, *_ = np.linalg.lstsq(Xc, Yc, rcond=None)
        var_x = (Xc * Xc).sum(axis=0) / (run.n - 1)
        tot = float(np.sum(np.abs(Yc) ** 2)) / (run.n - 1)
        res = Yc - Xc @ G
        contrib = (np.abs(G) ** 2).sum(axis=1) * var_x
        g_rms = np.sqrt((np.abs(G) ** 2).mean(axis=1))
        eff_lin = np.sqrt(contrib / Y.shape[1])
        label = "Γ in band" if run.band else "Γ at f₀"
        out["metrics"]["gamma"] = dict(
            effect=20 * np.log10(np.maximum(eff_lin, 1e-12)), effect_unit="dB rms",
            label=label, unit="dB",
            share=(contrib / (contrib.sum() + float(np.sum(np.abs(res) ** 2)) / (run.n - 1))
                   if tot > 0 else 0 * contrib),
            slope=20 * np.log10(np.maximum(g_rms * 0.01, 1e-12)),
            r2=(1.0 - float(np.sum(np.abs(res) ** 2)) / float(np.sum(np.abs(Yc) ** 2))
                if tot > 0 else 0.0),
            sigma=20 * math.log10(max(math.sqrt(tot / Y.shape[1]), 1e-12)), n=run.n,
            sum_slope=None, trace="RL", kind="gamma")
    return out


def mc_sens_keys(sens, view: str) -> List[str]:
    if not sens:
        return []
    m = sens["metrics"]
    freq = [k for k, _ in FREQ_METRICS if k in m and k != "bw"]
    loss = [k for k, _ in LOSS_METRICS if k in m]
    keys = {"freq": freq + ["gamma"], "loss": loss + ["gamma"],
            "all": freq + (["bw"] if "bw" in m else []) + loss + ["gamma"]}[view]
    return [k for k in keys if k in m]


def mc_sensitivity_text(sens) -> str:
    """Text table of mc_sensitivity() results."""
    if not sens or not sens["metrics"]:
        return ""
    m = sens["metrics"]
    keys = mc_sens_keys(sens, "all")
    w = 21
    lines = [f"Component sensitivity, {sens['n']} trials: each result fitted to all part "
             "deviations at once.",
             "slope: %/% for a frequency, dB per +1 % for a loss; for Γ, the rms reflection "
             "that +1 % adds.",
             "share: the part's fraction of the result's variance (for Γ, of the mean square "
             "change in Γ).", "",
             f"{'':18}" + "".join(f"{m[k]['label']:>{w}}" for k in keys),
             f"{'Part':18}" + "".join(f"{'slope':>14}{'share':>7}" for k in keys)]
    for p, (ref, kind, desc) in enumerate(sens["parts"]):
        row = f"{ref:7}{desc[:11]:11}"
        for k in keys:
            big = m[k]["share"][p] == np.max(m[k]["share"])
            sl = (f"{m[k]['slope'][p]:14.1f}" if k == "gamma" else f"{m[k]['slope'][p]:+14.4f}")
            row += f"{sl}{100 * m[k]['share'][p]:6.1f}{'*' if big else ' '}"
        lines.append(row)
    lines.append(f"{'σ of result':18}" + "".join(
        f"{m[k]['sigma']:>14.4g}{m[k]['effect_unit'] if k != 'gamma' else 'dB':>7}" for k in keys))
    lines.append(f"{'Fit R²':18}" + "".join(f"{m[k]['r2']:>14.3f}{'':7}" for k in keys))
    sums = [m[k]["sum_slope"] for k in keys]
    if any(v is not None for v in sums):
        lines.append(f"{'Σ slope (L,C,θ)':18}" + "".join(
            (f"{v:+14.3f}" if v is not None else f"{'':14}") + f"{'':7}" for v in sums))
    lines += ["", "* = largest contributor. The shares of a result add up to about its R².",
              "Σ slope of a frequency over the L, C and θ parts should be close to −1: all of them "
              "1 % high", "move every frequency 1 % down (with a frequency-independent load and "
              "source)."]
    if "gamma" in m:
        lines.append("σ of Γ is the rms change in Γ (over the band, or at f₀), in dB.")
    low = [m[k]["label"] for k in keys if m[k]["r2"] < 0.9]
    if low:
        lines.append(f"R² < 0.9 for {', '.join(low)}: at these tolerances the result is clearly")
        lines.append("non-linear in the part values, so the shares are approximate.")
    top = []
    for k in keys:
        order = np.argsort(m[k]["share"])[::-1][:3]
        top.append(f"{m[k]['label']}: " + ", ".join(
            f"{sens['parts'][i][0]} {100 * m[k]['share'][i]:.0f} %" for i in order))
    lines += ["", "Largest contributors —"] + [f"  {t}" for t in top]
    return "\n".join(lines)


def _sens_value_text(m, k, value, v):
    if value == "share":
        return f"{100 * v:.1f} %"
    if value == "slope":
        return f"{v:.0f} dB" if k == "gamma" else f"{v:+.3f} {m['unit']}"
    if k == "gamma":
        return f"{v:.0f} dB"
    return f"{v:.3g} {m['effect_unit']}"


def mc_draw_sensitivity(fig, sens, title: Optional[str] = None, view: str = "freq",
                        value: str = "effect") -> None:
    """Bar charts of the sensitivities, one panel per result (rounded bars on a light
    track, scaled to the largest part, with the value at the right)."""
    fig.clear()
    if not sens or not sens["metrics"]:
        ax = fig.add_subplot(111)
        ax.axis("off")
        ax.text(0.5, 0.5, "Run more trials to see the sensitivities\n"
                          f"(at least the number of parts + {MC_SENS_MIN_EXTRA}).",
                ha="center", va="center", fontsize=11, color="#555")
        return
    keys = mc_sens_keys(sens, view)
    if not keys:
        ax = fig.add_subplot(111)
        ax.axis("off")
        ax.text(0.5, 0.5, "Nothing to show for this view (set a band for the band results).",
                ha="center", va="center", fontsize=11, color="#555")
        return
    axes = fig.subplots(1, len(keys), sharey=True, squeeze=False)[0]
    refs = [p[0] for p in sens["parts"]]
    n = len(refs)
    y = np.arange(n)
    fig_h = fig.get_size_inches()[1] * fig.dpi
    lw = float(np.clip(0.45 * fig_h / (n + 3), 3.0, 11.0))
    for ax, k in zip(axes, keys):
        m = sens["metrics"][k]
        color = MC_TRACE_COLORS[m["trace"]]
        raw = np.asarray(m[value], dtype=float)
        mag = 10 ** (raw / 20) if (k == "gamma" and value in ("slope", "effect")) else np.abs(raw)
        top = float(mag.max()) or 1.0
        frac = mag / top
        big = int(np.argmax(mag))
        for yi in y:
            ax.plot([0, 1], [yi, yi], color="#e6eaf0", lw=lw, solid_capstyle="round", zorder=1)
            if frac[yi] > 0:
                ax.plot([0, max(frac[yi], 1e-3)], [yi, yi], color=color, lw=lw,
                        solid_capstyle="round", zorder=2, alpha=1.0 if yi == big else 0.8)
            ax.annotate(_sens_value_text(m, k, value, raw[yi]), (1.0, yi),
                        xytext=(lw / 2 + 4, 0), textcoords="offset points", va="center",
                        ha="left", fontsize=7.5, color="#333",
                        fontweight="bold" if yi == big else "normal")
        ax_px = ax.get_position().width * fig.get_size_inches()[0] * fig.dpi
        text_px = 82 + lw
        ax.set_xlim(-lw / max(ax_px - text_px, 40), 1 + text_px / max(ax_px - text_px, 40))
        ax.set_ylim(n - 0.4, -0.6)
        for side in ("top", "right", "bottom", "left"):
            ax.spines[side].set_visible(False)
        ax.set_xticks([])
        ax.tick_params(axis="y", length=0, labelsize=8.5)
        if value == "effect":
            sig = (f"total σ {m['sigma']:.3g} {m['effect_unit']}" if k != "gamma"
                   else f"total rms ΔΓ {m['sigma']:.1f} dB")
        else:
            sig = f"R² = {m['r2']:.2f}"
        ax.set_title(f"{m['label']}\n{sig}", fontsize=8.5 if len(keys) > 3 else 9, color=color,
                     loc="left")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(refs)
    for lab in axes[0].get_yticklabels():
        lab.set_color("#1f4e9c")
        lab.set_fontweight("bold")
    fig.suptitle((f"{title} — component sensitivity" if title else "Component sensitivity")
                 + f", {sens['n']} trials", fontsize=10)
    notes = {"effect": "Effect: the 1σ change each part causes on its own (Γ: the rms change).",
             "share": "Share: each part's fraction of the variance of the result.",
             "slope": "Slope: change for +1 % on the part (Γ: the reflection a 1 % error adds)."}
    fig.text(0.5, 0.005, notes[value] + "  Bars: relative to the largest part.",
             ha="center", va="bottom", fontsize=7.5, color="#555")


# ---------------------------------------------------------------- plots
def mc_add_collection(ax, x, ys, color) -> None:
    """Add trial curves (already in plot units) to an axes as one LineCollection."""
    from matplotlib.collections import LineCollection
    if len(ys) == 0:
        return
    arr = np.asarray(ys, dtype=float)
    segs = np.stack([np.broadcast_to(x, arr.shape), arr], axis=-1)
    ax.add_collection(LineCollection(segs, colors=color, linewidths=0.6, alpha=0.35, zorder=3),
                      autolim=False)


def mc_draw_curves(fig, run: MonteCarloRun, panels=("RL", "LOSS"), extremes: bool = False,
                   log_x: bool = False, rl_spec=None, loss_spec=None, running: bool = False) -> dict:
    """Trial curves (or their min/max envelope) with the nominal on top.
    Returns {panel key: axes} so trials can be added while running."""
    fig.clear()
    sc = run.unit_scale
    x = run.f / sc
    axes = fig.subplots(len(panels), 1, sharex=True, squeeze=False)[:, 0]
    out = dict(zip(panels, axes))
    n = run.n
    show_ext = extremes and n > 0 and not running
    from matplotlib.lines import Line2D
    for i, (key, ax) in enumerate(out.items()):
        ax.grid(True, which="both", alpha=0.3)
        if log_x:
            ax.set_xscale("log")
        ax.set_xlim(x[0], x[-1])
        color = MC_TRACE_COLORS[key]
        runs = run.runs[key]
        nom = run.nominal_traces[key].astype(float)
        if key == "RL":
            ax.set_ylabel("Return loss (dB)")
            ax.set_ylim(40, 0)
            ax.axhline(run.rl_level, color="#7b8794", lw=0.8, ls=":")
            if rl_spec is not None:
                ax.axhline(rl_spec, color="#b91c1c", lw=1.0, ls="--")
        else:
            ax.set_ylabel("Total loss (dB)")
            pool = [nom]
            if runs:
                with np.errstate(all="ignore"):
                    pool.append(np.nanmax(np.array(runs, dtype=float), axis=0))
            top = float(np.nanmax(np.concatenate(pool))) if pool else 1.0
            ax.set_ylim(min(max(top * 1.05, 0.5), 40.0), 0)      # 0 dB at the top
            if loss_spec is not None:
                ax.axhline(loss_spec, color="#b91c1c", lw=1.0, ls="--")
        if run.band:
            ax.axvspan(run.band[0] / sc, run.band[1] / sc, color="#16a34a", alpha=0.08, lw=0)
        ax.axvline(run.f0 / sc, color="#7b8794", lw=0.8, ls="--")
        if runs:
            ys = np.array(runs, dtype=float)
            if show_ext:
                with np.errstate(all="ignore"):
                    lo, hi = np.nanmin(ys, axis=0), np.nanmax(ys, axis=0)
                ax.fill_between(x, lo, hi, color=color, alpha=0.12, linewidth=0)
                ax.plot(x, lo, color=color, lw=1.1)
                ax.plot(x, hi, color=color, lw=1.1)
            else:
                mc_add_collection(ax, x, ys[:MC_MAX_DRAWN], color)
        ax.plot(x, nom, color=MC_NOM_COLOR, lw=1.7, zorder=5)
        if i == 0:
            handles = [Line2D([], [], color=MC_NOM_COLOR, lw=1.7, label="nominal")]
            if n or running:
                handles.append(Line2D([], [], color=color, lw=1.1,
                                      label="min / max" if show_ext else "Monte Carlo trials"))
            ax.legend(handles=handles, loc="lower right", fontsize=8)
            title = run.title
            if n:
                title += f" — {n} trial{'s' if n != 1 else ''}"
                if show_ext:
                    title += " (extremes)"
                elif n > MC_MAX_DRAWN:
                    title += f" (first {MC_MAX_DRAWN} drawn)"
            ax.set_title(title, fontsize=11, fontweight="bold")
            ok = run.passes(rl_spec, loss_spec)
            if ok is not None and n:
                y_all = 100 * float(ok.mean())
                col = "#008a00" if y_all >= 99.95 else ("#d00000" if y_all < 90 else "#b06000")
                t = ax.text(1.0, 1.012, f"Yield {y_all:.1f} %", transform=ax.transAxes,
                            ha="right", va="bottom", fontsize=9, fontweight="bold", color=col,
                            zorder=8, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=col, lw=1.0))
                t.set_in_layout(False)
    axes[-1].set_xlabel(f"Frequency ({run.unit})")
    return out


def mc_add_curves(axes: dict, run: MonteCarloRun, first: int, last: int) -> None:
    """Add trials first..last−1 to the curve axes while running."""
    last = min(last, MC_MAX_DRAWN)
    if last <= first:
        return
    x = run.f / run.unit_scale
    for key, ax in axes.items():
        runs = run.runs[key][first:last]
        if runs:
            mc_add_collection(ax, x, np.array(runs, dtype=float), MC_TRACE_COLORS[key])


def mc_draw_zin_cloud(fig, run: MonteCarloRun, z0: float = 50.0, rl_spec=None) -> None:
    """Smith chart with every trial's Zin at f0 (and at the band edges), the nominal
    Zin and the match target ZS*, plus the RL-spec circle about ZS*."""
    from .rf import gamma_from_z
    from .smith import SmithChart, vswr_circle
    fig.clear()
    ax = fig.add_subplot(111)
    sc = SmithChart(ax, z0)
    sc.draw_grid()
    zs = complex(run.net.zs)
    if rl_spec is not None and rl_spec > 0:
        rho = 10 ** (-rl_spec / 20)
        try:
            g = vswr_circle((1 + rho) / (1 - rho), z0, zs)
            ax.plot(g.real, g.imag, color="#b91c1c", lw=1.2, ls="--", zorder=3,
                    label=f"RL = {rl_spec:g} dB")
        except ValueError:
            pass
    labels = ["f₀"] + ([f"band start {run.band[0] / run.unit_scale:.5g} {run.unit}",
                         f"band stop {run.band[1] / run.unit_scale:.5g} {run.unit}"]
                        if run.band else [])
    colors = ["#c0392b", "#7c3aed", "#0f766e"]
    if run.zins:
        Z = np.array(run.zins)
        for j, lab in enumerate(labels):
            g = gamma_from_z(Z[:, j], z0)
            ax.plot(g.real, g.imag, ".", ms=3, color=colors[j], alpha=0.35, zorder=4,
                    label=f"Zin at {lab}")
    for j, lab in enumerate(labels):
        g = gamma_from_z(run.nominal_zin[j], z0)
        ax.plot(g.real, g.imag, "o", ms=7, mfc="white", mec=MC_NOM_COLOR, mew=2, zorder=6)
    gt = gamma_from_z(np.conj(zs), z0)
    ax.plot(gt.real, gt.imag, "*", ms=12, color="#16a34a", zorder=7, label="target ZS*")
    ax.legend(loc="lower left", fontsize=8, framealpha=0.9)
    ax.set_title(f"{run.title} — Zin of {run.n} trials" if run.n else f"{run.title} — nominal Zin",
                 fontsize=11, fontweight="bold")
