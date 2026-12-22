"""Smith chart drawing on a Matplotlib Axes."""
from __future__ import annotations

from typing import Optional

import numpy as np
from matplotlib.axes import Axes

from .rf import gamma_from_z

R_VALUES = [0.0, 0.2, 0.5, 1.0, 2.0, 5.0]
X_VALUES = [0.2, 0.5, 1.0, 2.0, 5.0]
R_MINOR = [0.1, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9, 1.5, 3.0, 4.0, 10.0]
X_MINOR = [0.1, 0.3, 0.4, 0.7, 1.5, 3.0, 10.0]

IMP_COLOR = "#9aa5b1"
ADM_COLOR = "#e0a3a3"
Q_COLOR = "#9a3412"


def q_arc(q: float, upper: bool = True, n: int = 200) -> np.ndarray:
    """Γ points of the constant-Q contour |X|/R = q (q > 0) inside the chart.

    Every impedance R(1 ± jq) lies on a circle through Γ = ±1 with centre
    (0, ∓1/q) and radius √(1 + 1/q²); the part with |Γ| ≤ 1 is an arc.
    Independent of the reference impedance, since Q is scale-invariant."""
    if not (q > 0 and np.isfinite(q)):
        raise ValueError("Q must be positive.")
    cy = -1.0 / q
    rad = np.hypot(1.0, 1.0 / q)
    a0 = np.arctan2(-cy, 1.0)            # angle of Γ = +1 seen from the centre
    a1 = np.pi - a0                       # angle of Γ = −1
    t = np.linspace(a0, a1, n)
    g = rad * np.cos(t) + 1j * (cy + rad * np.sin(t))
    return g if upper else np.conj(g)


VSWR_COLOR = "#1e3a8a"


def vswr_circle(vswr: float, z0: float = 50.0, zs: Optional[complex] = None,
                n: int = 361) -> np.ndarray:
    """Γ points (reference z0) of the constant-VSWR contour.

    zs None: |Γ| = ρ about the chart centre, ρ = (S − 1)/(S + 1).
    zs given: the power-wave mismatch circle |(Z − ZS*)/(Z + ZS)| = ρ about the
    conjugate match, the definition of VSWR / return loss used by the plots.
    Z = (ZS* + Γp·ZS)/(1 − Γp) for Γp = ρ·e^{jt}; a bilinear map, so still a circle."""
    if not (vswr > 1 and np.isfinite(vswr)):
        raise ValueError("VSWR must be greater than 1.")
    rho = (vswr - 1) / (vswr + 1)
    gp = rho * np.exp(1j * np.linspace(0, 2 * np.pi, n))
    if zs is None:
        return gp
    zs = complex(zs)
    if not zs.real > 0:
        raise ValueError("ZS needs a positive real part.")
    z = (np.conj(zs) + gp * zs) / (1 - gp)
    return (z - z0) / (z + z0)


def parse_vswr_list(text: str, max_n: int = 8):
    """'1.5, 2 3' → [1.5, 2.0, 3.0]; None unless every entry is a number > 1."""
    vals = parse_q_list(text, max_n)
    if vals is None or any(v <= 1 for v in vals):
        return None
    return vals


def parse_q_list(text: str, max_n: int = 8):
    """'2, 5 10' → [2.0, 5.0, 10.0]; None if any entry is not a positive number."""
    out = []
    for tok in text.replace(";", ",").replace(",", " ").split():
        try:
            v = float(tok)
        except ValueError:
            return None
        if not (v > 0 and np.isfinite(v)):
            return None
        out.append(v)
    return out[:max_n]


def _r_circle(r: float, n: int = 400) -> np.ndarray:
    t = np.linspace(-np.pi / 2 + 1e-4, np.pi / 2 - 1e-4, n)
    return gamma_from_z(r + 1j * np.tan(t) * 1.0, 1.0)


def _x_arc(x: float, n: int = 400) -> np.ndarray:
    t = np.linspace(0, np.pi / 2 - 1e-4, n)
    return gamma_from_z(np.tan(t) + 1j * x, 1.0)


class SmithChart:
    """Draws a normalised Smith chart and plots impedances referenced to z0."""

    def __init__(self, ax: Axes, z0: float = 50.0):
        self.ax = ax
        self.z0 = z0
        self.show_admittance = False
        self._grid_key = None
        self._grid_artists: set = set()

    # -- grid ----------------------------------------------------------------
    def _artists(self):
        ax = self.ax
        return list(ax.lines) + list(ax.texts) + list(ax.patches) + list(ax.collections)

    def clear_data(self) -> None:
        """Remove everything except the cached grid."""
        for a in self._artists():
            if a not in self._grid_artists:
                a.remove()

    def draw_grid(self) -> None:
        """Prepare the chart for new data.  The grid is only rebuilt when its
        appearance changes; otherwise previous data artists are removed, which
        is much faster (important for live dragging and tuning)."""
        key = (self.show_admittance,)
        if key == self._grid_key:
            self.clear_data()
            return
        self._grid_key = key
        self._draw_full_grid()
        self._grid_artists = set(self._artists())

    def _draw_full_grid(self) -> None:
        ax = self.ax
        ax.clear()
        ax.set_aspect("equal")
        ax.set_xlim(-1.12, 1.12)
        ax.set_ylim(-1.12, 1.12)
        ax.axis("off")

        def grid(sign: float, color: str, labels: bool, alpha: float):
            for r in R_MINOR:
                g = sign * _r_circle(r)
                ax.plot(g.real, g.imag, color=color, lw=0.35, alpha=alpha * 0.6)
            for x in X_MINOR:
                for s in (1, -1):
                    g = sign * _x_arc(s * x)
                    ax.plot(g.real, g.imag, color=color, lw=0.35, alpha=alpha * 0.6)
            for r in R_VALUES:
                g = sign * _r_circle(r)
                ax.plot(g.real, g.imag, color=color, lw=0.8 if r else 1.4, alpha=alpha)
                if labels and r > 0:
                    gx = sign * (r - 1) / (r + 1)
                    ax.text(gx + 0.01 * sign, 0.012, f"{r:g}", fontsize=7, color="#52606d",
                            ha="left" if sign > 0 else "right", va="bottom")
            for x in X_VALUES:
                for s in (1, -1):
                    g = sign * _x_arc(s * x)
                    ax.plot(g.real, g.imag, color=color, lw=0.8, alpha=alpha)
                    if labels:
                        e = gamma_from_z(1j * s * x, 1.0) * sign
                        ax.text(e.real * 1.06, e.imag * 1.06, f"{'+' if s > 0 else '−'}j{x:g}",
                                fontsize=7, color="#52606d", ha="center", va="center")
            ax.plot([-1, 1], [0, 0], color=color, lw=0.8, alpha=alpha)

        if self.show_admittance:
            grid(-1.0, ADM_COLOR, labels=False, alpha=0.8)
        grid(1.0, IMP_COLOR, labels=True, alpha=1.0)
        ax.plot([1], [0], marker="o", ms=3, color="#52606d")
        ax.plot([0], [0], marker="+", ms=8, color="#52606d")

    # -- data ----------------------------------------------------------------
    def gamma(self, z):
        return gamma_from_z(z, self.z0)

    def plot_point(self, z: complex, label: str, color: str, marker: str = "o",
                   size: float = 9, offset=(8, 6)) -> None:
        g = self.gamma(z)
        self.ax.plot(g.real, g.imag, marker=marker, ms=size, color=color,
                     mec="white", mew=1.2, zorder=6, ls="none")
        self.ax.annotate(label, (g.real, g.imag), xytext=offset, textcoords="offset points",
                         fontsize=9, color=color, fontweight="bold", zorder=7)

    def plot_path(self, z_points, color: str, lw: float = 2.2, arrow: bool = True,
                  label=None) -> None:
        g = self.gamma(np.asarray(z_points))
        self.ax.plot(g.real, g.imag, color=color, lw=lw, zorder=5, solid_capstyle="round",
                     label=label)
        if arrow and len(g) > 4:
            i = int(len(g) * 0.55)
            self.ax.annotate("", xy=(g[i + 1].real, g[i + 1].imag), xytext=(g[i - 1].real, g[i - 1].imag),
                             arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=14),
                             zorder=6)

    def plot_locus(self, z_points, color: str, label=None) -> None:
        g = self.gamma(np.asarray(z_points))
        self.ax.plot(g.real, g.imag, color=color, lw=1.2, ls="--", zorder=4, label=label)

    def plot_q_arcs(self, qs, color: str = Q_COLOR) -> None:
        """Constant-Q arcs (upper: inductive, lower: capacitive), labelled at
        their apex.  Inside the lens between an arc pair the Q is lower."""
        for q in qs:
            for upper in (True, False):
                g = q_arc(q, upper)
                self.ax.plot(g.real, g.imag, color=color, lw=1.0, ls=(0, (5, 3)), alpha=0.85,
                             zorder=3)
                apex = g[len(g) // 2]
                self.ax.annotate(f"Q={q:g}", (apex.real, apex.imag),
                                 xytext=(3, 3 if upper else -3), textcoords="offset points",
                                 ha="left", va="bottom" if upper else "top", fontsize=7.5,
                                 color=color, zorder=3,
                                 bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.7))

    def plot_vswr_circle(self, vswr: float, color: str = "#3e7cb1") -> None:
        rho = (vswr - 1) / (vswr + 1)
        t = np.linspace(0, 2 * np.pi, 200)
        self.ax.plot(rho * np.cos(t), rho * np.sin(t), color=color, lw=0.9, ls=":", zorder=3)

    def plot_vswr_circles(self, values, zs: Optional[complex] = None,
                          color: str = VSWR_COLOR) -> None:
        """Constant-VSWR circles, labelled at their top.  With ``zs`` they are
        mismatch circles about the conjugate match ZS* (as the plots report VSWR);
        without, the usual circles about the chart centre (Z0)."""
        for s in values:
            g = vswr_circle(s, self.z0, zs)
            self.ax.plot(g.real, g.imag, color=color, lw=1.1, ls="-.", alpha=0.9, zorder=3)
            top = g[np.argmax(g.imag)]
            self.ax.annotate(f"VSWR {s:g}", (top.real, top.imag), xytext=(0, 2),
                             textcoords="offset points", ha="center", va="bottom", fontsize=7.5,
                             color=color, zorder=3,
                             bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.7))
