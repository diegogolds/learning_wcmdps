"""
Helpers shared by the notebooks resource_pooling.ipynb, multichain.ipynb, periodic.ipynb and
example_7_3.ipynb.

Keep this file in the same folder as wcmdp.py and the notebooks. It contains no experiment logic:
random numbers, figure style, two functions that estimate a gain by simulation, and a few
plotting and diagnostic helpers (including ``tikz_save``, which writes a plot as a pgfplots file).
Importing it sets the figure style (for the plots shown in the notebooks) and creates the folder ``Tikz``,
the only place where the notebooks save files.
"""

import warnings
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import wcmdp as wc

__all__ = [
    "TIKZ_DIR", "SEED", "set_seed", "make_rng",
    "CATEGORICAL", "MARKERS", "INK", "MUTED", "ordinal_blues", "tikz_save", "n_label",
    "slope", "log_errorbar", "settling_time",
    "gain_ours", "gain_id",
    "summary_curve", "curves_plot", "fluid_batch",
]

TIKZ_DIR = Path("Tikz"); TIKZ_DIR.mkdir(exist_ok=True)

# ---- Random numbers ---------------------------------------------------------------------------
# Every random stream is derived from SEED and a tuple of integers that names its purpose, so
# each cell can be re-run on its own and gives the same numbers. SEED is the global seed: call
# ``set_seed(seed)`` (the notebooks do it in their first code cell) to change all the streams at once.
SEED = 20261014


def set_seed(seed):
    # sets the global seed used by make_rng; it must be a nonnegative integer
    global SEED
    if int(seed) != seed or seed < 0:
        raise ValueError("the seed must be a nonnegative integer")
    SEED = int(seed)


def make_rng(*key):
    return np.random.default_rng(np.random.SeedSequence([SEED, *key]))


# ---- Figure style: thin lines, recessive grid, colorblind-validated palette -------------------
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 300, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e3e2dc", "grid.linewidth": 0.6,
    "axes.edgecolor": "#8a8984", "axes.labelcolor": "#2b2b2a",
    "xtick.color": "#5f5e5a", "ytick.color": "#5f5e5a",
    "lines.linewidth": 1.6, "lines.markersize": 5, "legend.frameon": False,
})
CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
MARKERS = ["o", "s", "^", "D", "v", "P"]
INK, MUTED = "#2b2b2a", "#8a8984"


def ordinal_blues(k):
    # k ordered colors from light to dark (one-hue ramp) for ordered series such as n
    ramp = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0d366b"]
    idx = np.round(np.linspace(0, len(ramp) - 1, k)).astype(int)
    return [ramp[i] for i in idx]


# ---- pgfplots output (same format as template.tikz) -------------------------------------------
def _tex_num(v):
    v = float(v)
    return f"{v:.12g}" if np.isfinite(v) else "nan"


def tikz_save(name, plots, xlabel, ylabel, xlim=None, ylim=None, xmode=None, ymode=None,
              legend_at=None, legend_anchor="south east", legend_outside=False, legend_pos=None, axis_options=()):
    """
    Writes Tikz/<name>.tikz: a tikzpicture with one pgfplots axis, in the format of template.tikz
    (data in ``table[row sep=crcr]`` blocks, one ``\\addlegendentry`` per labelled curve).

    plots : list of dicts with the keys
        "x", "y"   : arrays with the data (nan values are written as ``nan``);
        "options"  : pgfplots options of the curve, e.g. "color = cobalt, mark = o, only marks";
        "legend"   : legend entry (LaTeX), or None for a curve without entry (``forget plot``);
        "yerr"     : optional vertical error bars: an array with the half-widths, or a pair
                     (lower, upper) of arrays with the lower and upper half-widths;
        "legend_image" : instead of "x", "y": options of a curve that only appears in the legend (``\\addlegendimage``).
    xlim, ylim   : (min, max) of the axes (pgfplots chooses them if None).
    xmode, ymode : "log" for a logarithmic axis (in base 10, the data are the values, not their logs).
    legend_at    : (x, y) of the legend anchor in axis coordinates; ``legend_anchor``: pgfplots anchor.
    legend_outside : if True, the legend is placed to the right of the axis (``legend_at`` is ignored).
    legend_pos   : pgfplots position of the legend inside the axis, e.g. "north east" (used if ``legend_at`` is None).
    axis_options : further pgfplots axis options (strings).
    """
    opts = []
    if xlim is not None:
        opts += [f"xmin = {_tex_num(xlim[0])}", f"xmax = {_tex_num(xlim[1])}"]
    if xmode:
        opts.append(f"xmode = {xmode}")
    opts.append(f"xlabel = {xlabel}")
    if ylim is not None:
        opts += [f"ymin = {_tex_num(ylim[0])}", f"ymax = {_tex_num(ylim[1])}"]
    if ymode:
        opts.append(f"ymode = {ymode}")
    opts.append(f"ylabel = {ylabel}")
    opts.append("grid = both")
    if legend_outside:
        opts.append("legend style = {at = {(1.02, 0.5)}, anchor = west, legend cell align = left, align = left, "
                    "draw = black, fill opacity = 0.75, text opacity = 1, font = \\tiny}")
    elif legend_pos is not None and legend_at is None:
        opts.append("legend pos = " + legend_pos)
        opts.append("legend style = {legend cell align = left, align = left, draw = black, fill opacity = 0.75, "
                    "text opacity = 1, font = \\tiny}")
    elif legend_at is not None:
        opts.append("legend style = {at = {(axis cs: " + f"{_tex_num(legend_at[0])}, {_tex_num(legend_at[1])})" + "}, anchor = "
                    + legend_anchor + ", legend cell align = left, align = left, draw = black, fill opacity = 0.75, "
                    "text opacity = 1, font = \\tiny}")
    opts += list(axis_options)
    lines = ["\\begin{tikzpicture}", "\\begin{axis}[%", ",\n".join(opts), "]", ""]
    for p in plots:
        if "legend_image" in p:
            lines += ["\\addlegendimage{" + p["legend_image"] + "}", "\\addlegendentry{" + p["legend"] + "}", ""]
            continue
        x, y = np.asarray(p["x"], float), np.asarray(p["y"], float)
        yerr = p.get("yerr")
        columns = [x, y]
        options = p.get("options", "")
        if p.get("legend") is None:
            options += ", forget plot"
        table_options = "row sep=crcr"
        if yerr is not None:                      # last: after ``error bars/.cd`` the keys belong to the error bars
            options += ", error bars/.cd, y dir = both, y explicit"
            if np.ndim(yerr) == 2:                # (lower, upper); nan becomes 0
                columns += [np.nan_to_num(np.asarray(yerr[0], float)), np.nan_to_num(np.asarray(yerr[1], float))]
                table_options += ", y error minus index = 2, y error plus index = 3"
            else:
                columns += [np.nan_to_num(np.asarray(yerr, float))]
                table_options += ", y error index = 2"
        lines += ["\\addplot [" + options.lstrip(", ") + "]", "  table[" + table_options + "]{%"]
        for k in range(len(x)):
            lines.append("\t".join(_tex_num(col[k]) for col in columns) + "\\\\")
        lines.append("};")
        if p.get("legend") is not None:
            lines.append("\\addlegendentry{" + p["legend"] + "}")
        lines.append("")
    lines += ["\\end{axis}", "\\end{tikzpicture}%"]
    (TIKZ_DIR / f"{name}.tikz").write_text("\n".join(lines) + "\n")


def n_label(n):
    # legend label "n = 10^k" for powers of ten and "n = value" otherwise
    k = int(round(np.log10(n)))
    return rf"$n = 10^{{{k}}}$" if 10 ** k == n else f"$n = {n}$"


# ---- Small numerical helpers ------------------------------------------------------------------
def slope(x, y):
    # least-squares slope of log y against log x (positive finite values only)
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(y) & (y > 0)
    return np.polyfit(np.log(x[ok]), np.log(y[ok]), 1)[0] if ok.sum() >= 2 else np.nan


def log_errorbar(g, c, base=np.e):
    # asymmetric error bars for log(g) (logarithm in the given base) given g +- c
    g, c = np.asarray(g, float), np.asarray(c, float)
    lo = np.where(g - c > 0, np.log(g) - np.log(np.where(g - c > 0, g - c, 1.0)), np.nan)
    return np.vstack([lo, np.log(g + c) - np.log(g)]) / np.log(base)


def settling_time(d):
    # d: distance to a fixed point along a trajectory. Returns the first t at which d is at most
    # three times its average level in the second half of the run (taken as the stationary
    # level), and that level.
    level = d[len(d) // 2:].mean()
    ok = np.flatnonzero(d <= 3 * level)
    return (int(ok[0]) if ok.size else len(d)), level


# ---- Gain estimates by simulation -------------------------------------------------------------
# Both functions start the n processes with state frequency vector x0 and return the mean over
# ``reps`` independent replications of the time average of the rewards after a burn-in of T // 5
# steps, together with the half-width of a 95% Student-t confidence interval. The conditional
# mean rewards r(i, a) are used (no reward noise).
def gain_ours(problem, fluid, n, x0, T, reps, rng):
    # Gain of the admissible control obtained by rounding the fluid control ``fluid`` for n processes.
    ge = wc.expected_average_reward(problem, wc.round_control(fluid, n), n,
                                    initial_counts=wc.counts_from_frequencies(x0, n),
                                    T=T, replications=reps, rng=rng, realized=False)
    return ge.mean, ge.ci


def gain_id(problem, policy, x0, T, reps, rng):
    # Gain of the ID policy (an IDPolicy object for n processes); the identifiers are assigned to
    # the processes uniformly at random. The third output is the average fraction N*/n of
    # processes that follow their ideal actions.
    n = policy.n
    states = wc.id_initial_states(problem.S, n, wc.counts_from_frequencies(x0, n), rng)
    ge = wc.expected_average_reward_id(problem, policy, initial_states=states, T=T,
                                       replications=reps, rng=rng, realized=False)
    return ge.mean, ge.ci, ge.conforming_fraction


# ---- Helpers of the experiments on the estimated solution (Experiments 2 and 3) ---------------
def summary_curve(L, stat):
    # L: array (number of sequences, number of m) with logs of errors, nan where Y_hat is empty.
    # stat: "median", "mean" (of the logs) or "max" over the sequences.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if stat == "median":
            return np.nanmedian(L, axis=0)
        if stat == "mean":
            return np.nanmean(L, axis=0)      # mean of the logs = log of the geometric mean
        if stat == "max":
            return np.nanmax(L, axis=0)       # worst sequence
    raise ValueError('stat must be "median", "mean" or "max"')


def curves_plot(ax, x, Y, color, label, stat, empty=None, base=np.e):
    # Thin lines: one per sequence; thick line: summary over the sequences (see ``summary_curve``).
    # Y: (number of sequences, number of m) values (not logs); x: log m (logarithms in the given base). ``empty`` marks with short
    # ticks at the bottom the values of m for which Y_hat is empty.
    with np.errstate(divide="ignore", invalid="ignore"):
        L = np.log(Y) / np.log(base)
    for row in L:
        ax.plot(x, row, color=color, alpha=0.30, linewidth=0.8)
    if len(L) > 1:
        ax.plot(x, summary_curve(L, stat), color=color, label=label)
    else:
        ax.plot(x, L[0], color=color, label=label)
    if empty is not None:
        first = int(np.flatnonzero(empty.any(axis=1))[0]) if empty.any() else -1
        for s, e in enumerate(empty):
            if e.any():
                ax.plot(x[e], np.full(e.sum(), 0.02 + 0.03 * s), "|", color="#c0392b", markersize=9,
                        transform=ax.get_xaxis_transform(), clip_on=False,
                        label=r"$\hat Y$ empty" if s == first else None)


def fluid_batch(ctrl, X):
    # Vectorized evaluation of a GuidingFluidControl at the rows of X (K, S) -> (K, S, A);
    # same formula as ctrl(x) in wcmdp.py.
    sup = ctrl.support
    beta = np.min(X[:, sup] / ctrl.x_y[sup], axis=1)
    Z = X - beta[:, None] * ctrl.x_y[None, :]
    out = np.repeat((ctrl.gamma / ctrl.A) * Z[:, :, None], ctrl.A, axis=2)
    out[:, :, 0] += (1.0 - ctrl.gamma) * Z
    return beta[:, None, None] * ctrl.y[None] + out
