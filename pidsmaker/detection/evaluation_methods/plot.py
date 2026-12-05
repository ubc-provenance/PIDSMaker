from collections import defaultdict
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np

def _precision_and_detected_attacks(scores, y_truth, nodes, node2attacks, thresholds_raw):
    """
    Compute precision(t) and detected_attack_rate(t) over thresholds.
    detected_attack_rate(t) = 1.0 iff every attack has at least one node predicted positive at threshold t.
    """
    scores = np.asarray(scores, dtype=float)
    y_truth = np.asarray(y_truth, dtype=int)
    thresholds_raw = np.asarray(thresholds_raw, dtype=float)

    # All distinct attacks in dataset
    attack_sets = list(node2attacks.values())
    all_attacks = set().union(*attack_sets) if len(attack_sets) > 0 else set()
    total_attacks = max(len(all_attacks), 1)  # avoid division by zero

    # Map attack -> indices of nodes belonging to that attack
    node_index = {n: i for i, n in enumerate(nodes)}
    attack2idxs = defaultdict(list)
    for n, atts in node2attacks.items():
        if n in node_index:
            idx = node_index[n]
            for a in atts:
                attack2idxs[a].append(idx)

    precision = np.zeros_like(thresholds_raw, dtype=float)
    det_rate  = np.zeros_like(thresholds_raw, dtype=float)

    for i, thr in enumerate(thresholds_raw):
        preds = (scores >= thr).astype(int)

        # Precision
        tp = np.sum((preds == 1) & (y_truth == 1))
        fp = np.sum((preds == 1) & (y_truth == 0))
        precision[i] = tp / (tp + fp) if (tp + fp) > 0 else 0.0

        # All attacks detected?
        if len(all_attacks) == 0:
            det_rate[i] = 0.0
        else:
            detected = 0
            for a, idxs in attack2idxs.items():
                if idxs and np.any(preds[np.asarray(idxs, dtype=int)] == 1):
                    detected += 1
            det_rate[i] = detected / total_attacks

    return precision, det_rate


def plot_scores_distribution(
    scores, y_truth, nodes, node2attacks,
    out_file=None, threshold=None,
    n_curve_points=200, precision_cut=0.5,
    node_to_type=None,
):
    # Keep raw for thresholding; normalize only for plotting
    raw_scores = np.asarray(scores, dtype=float)
    y_truth = np.asarray(y_truth, dtype=int)
    raw_min, raw_max = float(np.min(raw_scores)), float(np.max(raw_scores))
    span = (raw_max - raw_min) if raw_max > raw_min else 1.0
    norm_scores = (raw_scores - raw_min) / span

    # Map any provided threshold to normalized space for drawing
    norm_threshold = None
    if threshold is not None:
        norm_threshold = (float(threshold) - raw_min) / span

    # Colors — three distinct shades of green for benign node types
    benign_type_colors = {
        "subject": "#1b5e20",  # dark forest green
        "file":    "#bbbbbb",  # mid green
        "netflow": "#a5d6a7",  # light mint green
    }
    benign_fallback = "#4daf4a"  # used when node_to_type is not provided
    attack_colors = {
        0: "black",
        1: "red",
        2: "#377eb8",
    }
    alpha_val = 0.7

    # Hist splits
    benign_by_type = defaultdict(list)
    attack_scores = {}
    for s_norm, label, node in zip(norm_scores, y_truth, nodes):
        if label == 0:
            if node_to_type is not None:
                ntype = node_to_type.get(node, "file")
            else:
                ntype = "all"
            benign_by_type[ntype].append(s_norm)
        else:
            attack_type = list(node2attacks.get(node))[0]
            attack_scores.setdefault(attack_type, []).append(s_norm)

    # Figure
    bins = np.linspace(0, 1, 75)
    plt.figure(figsize=(4.5, 3))
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.grid(axis="x", visible=False)
    plt.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.7)

    # Benign — one bar per node type (or single bar if no type info)
    legend_patches = []
    if node_to_type is not None:
        for ntype in ("subject", "file", "netflow"):
            vals = benign_by_type.get(ntype, [])
            if not vals:
                continue
            color = benign_type_colors[ntype]
            label = f"Benign ({ntype})"
            plt.hist(
                vals, bins=bins, alpha=alpha_val, label=label,
                color=color, edgecolor="black", linewidth=0.5, log=True
            )
            legend_patches.append(
                Patch(facecolor=color, edgecolor="black", alpha=alpha_val, label=label)
            )
    else:
        vals = benign_by_type.get("all", [])
        plt.hist(
            vals, bins=bins, alpha=alpha_val, label="Benign",
            color=benign_fallback, edgecolor="black", linewidth=0.5, log=True
        )
        legend_patches.append(
            Patch(facecolor=benign_fallback, edgecolor="black", alpha=alpha_val, label="Benign")
        )

    # Attacks
    for attack_type, values in attack_scores.items():
        plt.hist(
            values, bins=bins, alpha=alpha_val, label=f"Attack #{attack_type+1}",
            color=attack_colors.get(attack_type, "black"),
            edgecolor="black", linewidth=0.5, log=True
        )

    for atype in sorted(attack_scores.keys()):
        if atype in attack_colors:
            legend_patches.append(
                Patch(facecolor=attack_colors[atype], edgecolor="black", alpha=alpha_val, label=f"Attack #{atype+1}")
            )

    # ----- Precision/all-attacks-detected mask over thresholds -----
    thresholds_norm = np.linspace(0, 1, n_curve_points)        # for shading on the plot axis
    thresholds_raw  = raw_min + thresholds_norm * span         # for computations

    precision_curve, det_curve = _precision_and_detected_attacks(
        raw_scores, y_truth, nodes, node2attacks, thresholds_raw
    )

    # Shade regions where precision >= cut AND every attack detected (det_rate == 1)
    eps = 1e-12
    mask = (precision_curve >= precision_cut) & (det_curve >= 1.0 - eps)

    if np.any(mask):
        idx = np.where(mask)[0]
        splits = np.where(np.diff(idx) > 1)[0] + 1
        runs = np.split(idx, splits)
        for run in runs:
            t_start = thresholds_norm[run[0]]
            t_end   = thresholds_norm[run[-1]]
            plt.axvspan(t_start, t_end, color="gray", alpha=0.2)
        # legend_patches.append(
        #     Patch(facecolor="gray", edgecolor="none", alpha=0.2,
        #           label=f"≥{int(precision_cut*100)}% precision, 100% detection")
        # )

    # Optional vertical threshold
    if norm_threshold is not None:
        plt.axvline(
            x=norm_threshold, color="black", linestyle="--", linewidth=1.5,
            label=f"Threshold: {norm_threshold:.2f}"
        )

    # Labels
    plt.xlabel("Node anomaly scores", fontsize=12)
    if out_file and "kairos" in out_file:
        plt.ylabel("Frequency", fontsize=12)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    if out_file and "kairos" in out_file:
        plt.legend(handles=legend_patches, frameon=True, fontsize=12)
    plt.tight_layout()

    if out_file:
        plt.savefig(out_file, dpi=300, bbox_inches="tight", pad_inches=0)
        plt.close()
    else:
        plt.show()


# --------------------------------------------------------------------------------------------
# Score distribution as a standalone, theme-aware SVG (shown on the leaderboard of the docs)

# Colors: CSS variables of the docs (light/dark, validated for color vision deficiencies), with
# their light values as fallbacks when the SVG is opened on its own
_DIST_ATTACK_COLORS = ["var(--pm-ds-1, #2a78d6)", "var(--pm-ds-2, #eb6834)", "var(--pm-ds-3, #1baf7a)"]
_DIST_STYLE = """
.pm-dist text{font-family:var(--md-text-font-family,system-ui,-apple-system,"Segoe UI",sans-serif);font-size:11px;fill:var(--md-default-fg-color--light,#6b6b6b)}
.pm-dist .pm-dist-strong{fill:var(--md-default-fg-color,#222)}
.pm-dist .pm-dist-grid{stroke:var(--pm-bench-grid,#e1e0d9);stroke-width:1}
.pm-dist .pm-dist-axis{stroke:var(--md-default-fg-color--lighter,#9a9a9a);stroke-width:1}
.pm-dist .pm-dist-benign{fill:var(--pm-bench-range,#c3c2b7);fill-opacity:.55;stroke:var(--md-default-fg-color--light,#6b6b6b);stroke-width:1}
.pm-dist .pm-dist-thr{stroke:var(--md-default-fg-color,#222);stroke-width:1.5;stroke-dasharray:5 4}
"""


def _fmt_count(v):
    for div, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "k")):
        if v >= div:
            return f"{v / div:g}{suffix}"
    return f"{v:g}"


def score_distribution_svg(scores, y_truth, attack_ids, threshold=None, unit="node",
                           attack_names=None, bins=60, width=640, height=300):
    """SVG of the distribution of the anomaly scores, benign vs malicious, as text.

    Scores are min-max normalized to [0, 1]; counts are on a log scale. Benign items are one
    gray histogram, malicious ones one histogram per attack (`attack_ids`, -1 for none; all
    attacks together when there are more than 3), with a tick under the axis per malicious
    item. The dashed line is the detection threshold. Colors come from the CSS variables of the
    docs, so the figure follows its light and dark themes when inlined in a page."""
    from xml.sax.saxutils import escape

    scores = np.asarray(scores, dtype=np.float64)
    y_truth = np.asarray(y_truth).astype(bool)
    attack_ids = np.asarray(attack_ids, dtype=np.int64) if attack_ids is not None else np.where(y_truth, 0, -1)
    finite = np.isfinite(scores)
    scores, y_truth, attack_ids = scores[finite], y_truth[finite], attack_ids[finite]
    lo, hi = (float(scores.min()), float(scores.max())) if len(scores) else (0.0, 1.0)
    span = hi - lo if hi > lo else 1.0
    norm = (scores - lo) / span
    edges = np.linspace(0, 1, bins + 1)

    mal = y_truth
    attacks = sorted({int(a) for a in attack_ids[mal] if a >= 0}) or ([0] if mal.any() else [])
    grouped = len(attacks) > len(_DIST_ATTACK_COLORS)
    series = []  # (label, css class color, counts, positions)
    if grouped:
        series.append(("Attack (all)", _DIST_ATTACK_COLORS[0], norm[mal]))
    else:
        for i, a in enumerate(attacks):
            sel = mal & ((attack_ids == a) | ((attack_ids < 0) & (a == attacks[0])))
            name = (attack_names or {}).get(a) if isinstance(attack_names, dict) else None
            series.append((name or f"Attack {a + 1}", _DIST_ATTACK_COLORS[i], norm[sel]))
    benign_counts = np.histogram(norm[~mal], bins=edges)[0]
    attack_counts = [np.histogram(v, bins=edges)[0] for _, _, v in series]
    peak = max([benign_counts.max(initial=0)] + [c.max(initial=0) for c in attack_counts] + [1])
    decades = max(1, int(np.ceil(np.log10(peak))))

    ml, mr, mt, mb = 56, 14, 34, 50
    pw, ph = width - ml - mr, height - mt - mb
    x = lambda v: ml + v * pw  # noqa: E731
    floor = 0.35  # the axis starts below 1, so that a bin of 1 item has a height
    y = lambda c: mt + ph - (np.log10(c) + floor) / (decades + floor) * ph  # noqa: E731
    base = mt + ph

    def step_path(counts):
        """Outline of a histogram: from the baseline, up and across each nonempty bin."""
        d, pen = [], False
        for i, c in enumerate(counts):
            x0, x1 = x(edges[i]), x(edges[i + 1])
            if c >= 1:
                top = y(c)
                if not pen:
                    d.append(f"M{x0:.1f},{base:.1f}")
                d.append(f"L{x0:.1f},{top:.1f}L{x1:.1f},{top:.1f}")
                pen = True
            elif pen:
                d.append(f"L{x0:.1f},{base:.1f}Z")
                pen = False
        if pen:
            d.append(f"L{x(1):.1f},{base:.1f}Z")
        return "".join(p for p in d if p)

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" class="pm-dist" viewBox="0 0 {width} {height}" '
           f'width="{width}" height="{height}" role="img" aria-labelledby="pm-dist-title">',
           f"<title id=\"pm-dist-title\">Distribution of the {unit} anomaly scores: {int((~mal).sum()):,} benign, "
           f"{int(mal.sum()):,} malicious {unit}s</title>",
           f"<style>{_DIST_STYLE}</style>"]
    # Grid and y ticks (powers of ten)
    for k in range(decades + 1):
        yy = y(10**k)
        out.append(f'<line class="pm-dist-grid" x1="{ml}" x2="{ml + pw}" y1="{yy:.1f}" y2="{yy:.1f}"/>')
        out.append(f'<text x="{ml - 6}" y="{yy + 4:.1f}" text-anchor="end">{_fmt_count(10 ** k)}</text>')
    out.append(f'<path class="pm-dist-benign" d="{step_path(benign_counts)}"/>')
    row_h = max(3, 9 // max(1, len(series)))
    for i, ((label, color, values), counts) in enumerate(zip(series, attack_counts)):
        out.append(f'<path d="{step_path(counts)}" style="fill:{color};fill-opacity:.35;stroke:{color};stroke-width:1.5"/>')
        # One tick per malicious item under the axis, one row per attack (at most 400 per attack)
        y0 = base + 3 + i * (row_h + 1)
        for v in np.unique(np.round(values, 3))[:400]:
            out.append(f'<line x1="{x(v):.1f}" x2="{x(v):.1f}" y1="{y0}" y2="{y0 + row_h}" '
                       f'style="stroke:{color};stroke-width:1.5"/>')
    # Axes
    out.append(f'<line class="pm-dist-axis" x1="{ml}" x2="{ml + pw}" y1="{base}" y2="{base}"/>')
    for t in (0, 0.25, 0.5, 0.75, 1):
        out.append(f'<text x="{x(t):.1f}" y="{base + 25}" text-anchor="middle">{t:g}</text>')
    out.append(f'<text x="{ml + pw / 2:.1f}" y="{height - 6}" text-anchor="middle">'
               f'{escape(unit.capitalize())} anomaly score (normalized)</text>')
    out.append(f'<text x="14" y="{mt + ph / 2:.1f}" text-anchor="middle" '
               f'transform="rotate(-90 14 {mt + ph / 2:.1f})">{escape(unit.capitalize())}s (log)</text>')
    # Threshold
    if threshold is not None and np.isfinite(threshold):
        t = (float(threshold) - lo) / span
        if 0 <= t <= 1:
            out.append(f'<line class="pm-dist-thr" x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{mt - 4}" y2="{base}"/>')
            anchor, dx = ("end", -4) if t > 0.8 else ("start", 4)
            out.append(f'<text class="pm-dist-strong" x="{x(t) + dx:.1f}" y="{mt + 8}" text-anchor="{anchor}">'
                       f"threshold</text>")
    # Legend (top left)
    lx = ml
    items = [("Benign", None)] + [(label, color) for label, color, _ in series]
    for label, color in items:
        sw = ('<rect class="pm-dist-benign" ' if color is None else
              f'<rect style="fill:{color};fill-opacity:.35;stroke:{color};stroke-width:1.5" ')
        out.append(f'{sw}x="{lx}" y="{mt - 24}" width="12" height="10" rx="2"/>')
        out.append(f'<text class="pm-dist-strong" x="{lx + 17}" y="{mt - 15}">{escape(label)}</text>')
        lx += 17 + 7 * len(label) + 18
    out.append("</svg>")
    return "\n".join(out) + "\n"


def write_score_distribution_svg(out_file, *args, **kwargs):
    with open(out_file, "w") as f:
        f.write(score_distribution_svg(*args, **kwargs))
