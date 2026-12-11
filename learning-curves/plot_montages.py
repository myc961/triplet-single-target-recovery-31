"""Create score-checked, four-column hexbin plates from released effect vectors."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from html import escape
from io import BytesIO
from math import ceil, sqrt

import numpy as np

from plot_predictions import (
    BUDGETS, COLOR_MAP, CURVES, DATASETS, FEATURED, ROOT,
    display_score, hexagons, match, plot_limit, plt, put, rows, score,
)
from build_tables import method_title
from matplotlib.cm import ScalarMappable
from matplotlib.collections import PolyCollection
from matplotlib.colors import LogNorm, to_hex
from matplotlib.ticker import MaxNLocator


OUTPUT = CURVES / "montages"
EXAMPLES = {"GSE90063": "Stat3", "GSE211862": "Myod1"}
METRIC_NAMES = ("ATE-P", "ATE-R²", "Top20-P", "Top20-R²")
BUDGET_NAMES = {"zero": "Zero", "full": "Full"}
INK = "#173b4b"
MUTED = "#456270"
GRID = "#dbe5e8"
BACKGROUND = "#f8fafb"
LINE = "#6f8792"
PANEL_WIDTH = 355
PANEL_HEIGHT = 382
LEFT = 48
TOP = 78
SIZE = 258
STEP = 37
GENES = 2000


@dataclass(frozen=True)
class Result:
    method: str
    target: str
    observed: np.ndarray
    predicted: np.ndarray
    metrics: tuple
    test_cells: int
    atoms: str

    @property
    def limit(self):
        return plot_limit(self.predicted, self.observed)


def read_results():
    score_rows = [r for r in rows("scores-per-target.csv") if r["category"] == "model"]
    groups = defaultdict(dict)
    for budget in BUDGETS:
        with np.load(ROOT / "results" / "vectors" / f"{budget}.npz", allow_pickle=False) as vectors:
            observed = {}
            for row in (row for row in score_rows if row["budget"] == budget):
                dataset, panel, target, method = (row[name] for name in ("dataset", "panel", "target", "method"))
                stem = f"panel{panel}__{dataset}_{target}"
                if stem not in observed:
                    observed[stem] = vectors[stem + "__truth"]
                truth = observed[stem]
                predicted = vectors[stem + "__" + method]
                metrics = score(predicted, truth)
                match(metrics, row, (budget, stem, method))
                key = dataset, panel, target
                if (budget, method) in groups[key]:
                    raise ValueError(f"Duplicated method and protocol: {key}, {budget}, {method}")
                groups[key][budget, method] = Result(
                    method, target, truth, predicted, metrics, int(row["target_test"]), row["atoms"],
                )
    if len(groups) != 24 or any(len(group) != 62 for group in groups.values()):
        raise ValueError("Expected 24 triplet targets with 31 methods per protocol")
    return groups


def panel_bins(result, limit):
    """Return occupied hexagons and counts; all original genes must be represented."""
    bins = list(hexagons(result.observed, result.predicted, LEFT, TOP, SIZE, limit, columns=STEP))
    if sum(row[3] for row in bins) != GENES:
        raise ValueError(f"Missing source genes: {result.method}, {result.target}")
    return bins


def center_ticks(limit):
    return [value for value in MaxNLocator(nbins=4, symmetric=True).tick_values(-limit, limit)
            if -limit < value < limit]


def plot_path(cx, cy, step):
    half, radius = step / 2, step / sqrt(3)
    return (
        f"M{cx:.2f} {cy-radius:.2f}l{half:.2f} {radius/2:.2f}v{radius:.2f}"
        f"l-{half:.2f} {radius/2:.2f}-{half:.2f} -{radius/2:.2f}v-{radius:.2f}z"
    )


def color_scale(bins_by_panel):
    high = max(count for bins in bins_by_panel for _, _, _, count in bins)
    return LogNorm(vmin=1, vmax=max(high, 2))


def color_ticks(norm):
    high = int(norm.vmax)
    return sorted({1, high} | {n for n in (10, 100, 1000) if n < high * .85})


def plot_svg(result, bins, limit, norm, expanded, col, row):
    right, bottom = LEFT + SIZE, TOP + SIZE
    method = escape(method_title(result.method))
    panel = [
        f'<g class="model-panel" data-method="{escape(result.method, quote=True)}" data-genes="{GENES}" '
        f'transform="translate({30 + col * PANEL_WIDTH} {156 + row * PANEL_HEIGHT})">',
        f'<title>{method} · observed and predicted effects</title>',
        f'<text x="{PANEL_WIDTH/2:g}" y="21" class="method" text-anchor="middle">{method}</text>',
    ]
    if expanded:
        panel.append(f'<text x="{right}" y="72" class="expanded" text-anchor="end">Expanded axes</text>')
    for i, (name, value) in enumerate(zip(METRIC_NAMES, result.metrics)):
        x = 48 + 85*i
        panel.append(f'<text x="{x}" y="37" class="metric-name" text-anchor="middle">{name}</text>')
        panel.append(
            f'<text x="{x}" y="57" class="metric" data-metric="{i}" text-anchor="middle">{display_score(value)}</text>'
        )
    panel.append(f'<rect x="{LEFT}" y="{TOP}" width="{SIZE}" height="{SIZE}" fill="{BACKGROUND}" stroke="#91a6ae"/>')
    for tick in center_ticks(limit):
        tx = LEFT + (1 + tick / limit) * SIZE / 2
        ty = TOP + (1 - tick / limit) * SIZE / 2
        label = f"{tick:.3g}" if tick else "0"
        panel.extend([
            f'<path d="M{tx:.2f},{TOP}v{SIZE}M{LEFT},{ty:.2f}h{SIZE}" stroke="{GRID}"/>',
            f'<text x="{tx:.2f}" y="{bottom+16}" class="tick" text-anchor="middle">{label}</text>',
            f'<text x="{LEFT-7}" y="{ty+3.5:.2f}" class="tick" text-anchor="end">{label}</text>',
        ])
    paths = defaultdict(list)
    for x, y, step, count in bins:
        paths[count].append(plot_path(x, y, step))
    for count, rings in sorted(paths.items()):
        panel.append(f'<path fill="{to_hex(COLOR_MAP(norm(count)))}" d="{"".join(rings)}"/>')
    panel.extend([
        f'<path d="M{LEFT},{bottom}L{right},{TOP}" stroke="{LINE}" stroke-width="1.25" stroke-dasharray="5 4"/>',
        f'<text x="{LEFT+SIZE/2:g}" y="{bottom+34}" class="axis" text-anchor="middle">Observed effect</text>',
        f'<text x="12" y="{TOP+SIZE/2:g}" transform="rotate(-90 12 {TOP+SIZE/2:g})" '
        'class="axis" text-anchor="middle">Predicted effect</text>', '</g>',
    ])
    return panel


def render_plate(dataset, budget, triplet, target, ordered, bins_by_panel, limits, shared, norm):
    width = 4 * PANEL_WIDTH + 60
    height = 166 + ceil(len(ordered)/4) * PANEL_HEIGHT
    n = {result.test_cells for result in ordered}
    assert len(n) == 1
    n = n.pop()
    name = BUDGET_NAMES[budget]
    atoms = escape(ordered[0].atoms.replace("+", " + "))
    title = f"{dataset} · Triplet {triplet} · {target} · {name}"
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img">',
        f'<title>{title}: 31-model montage</title>',
        '<desc>Every method uses 2,000 genes. Brighter hexagons represent more genes. '
        'The dashed diagonal marks exact agreement. Labels give archived test scores.</desc>',
        f'<style>text{{font-family:Arial,sans-serif;fill:{INK}}}.method{{font-size:18px;font-weight:bold}}'
        f'.metric-name{{font-size:11px;fill:{MUTED}}}.metric{{font-size:15px;font-weight:bold}}'
        f'.tick{{font-size:11px;fill:{MUTED}}}.axis{{font-size:12px}}'
        '.expanded{font-size:9px;fill:#834b39}</style>',
        '<defs><linearGradient id="density">',
    ]
    for i, rgba in enumerate(COLOR_MAP(np.linspace(0, 1, 21))):
        out.append(f'<stop offset="{i*5}%" stop-color="{to_hex(rgba)}"/>')
    out.extend([
        '</linearGradient></defs>',
        f'<rect width="{width}" height="{height}" fill="white"/>',
        '<rect x="30" y="25" width="5" height="62" rx="2" fill="#15766e"/>',
        f'<text x="48" y="57" font-size="34" font-weight="700">{title}</text>',
        f'<text x="48" y="85" font-size="17">{atoms} · {n} test cells · 31 methods · 2,000 genes per panel</text>',
        '<text x="48" y="115" font-size="13">All 2,000 genes are shown. Expanded axes are marked where needed. '
        'The dashed diagonal marks exact agreement.</text>',
        '<text x="1080" y="84" font-size="14">Genes per hexagon (log scale)</text>',
        '<rect x="1080" y="92" width="320" height="12" rx="2" fill="url(#density)"/>',
    ])
    for count in color_ticks(norm):
        x = 1080 + 320*norm(count)
        out.append(f'<text x="{x:.1f}" y="119" class="tick" text-anchor="middle">{count}</text>')
    for i, (result, bins, limit) in enumerate(zip(ordered, bins_by_panel, limits)):
        out.extend(plot_svg(result, bins, limit, norm, limit > shared, i%4, i//4))
    out.append("</svg>")
    return "\n".join(out) + "\n"


def points_for_hex(x, y, step):
    radius = step / sqrt(3)
    return [
        (x, y-radius), (x+step/2, y-radius/2), (x+step/2, y+radius/2),
        (x, y+radius), (x-step/2, y+radius/2), (x-step/2, y-radius/2),
    ]


def render_preview(dataset, budget, ordered, bins_by_panel, limit, norm):
    fig, axes = plt.subplots(1, 4, figsize=(14.8, 5.2))
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=.077, right=.965, top=.60, bottom=.17, wspace=.23)
    target = ordered[0].target
    title = f"{dataset} · {BUDGET_NAMES[budget]} · {target}"
    fig.text(.073, .925, title, fontsize=24, fontweight="bold", color=INK)
    fig.text(.073, .870, f"Triplet 1 · {ordered[0].test_cells} test cells · 2,000 genes per panel",
             fontsize=12, color=MUTED)
    for i, (ax, result, bins) in enumerate(zip(axes, ordered, bins_by_panel)):
        ax.set_facecolor(BACKGROUND)
        scale = 2*limit/SIZE
        xy = [points_for_hex((x-LEFT)*scale-limit, limit-(y-TOP)*scale, step*scale)
              for x, y, step, _ in bins]
        colors = [COLOR_MAP(norm(count)) for _, _, _, count in bins]
        ax.add_collection(PolyCollection(xy, facecolors=colors, edgecolors="none"))
        ax.plot([-limit, limit], [-limit, limit], "--", color=LINE, linewidth=1.0)
        ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal")
        ax.set_xticks(center_ticks(limit))
        ax.set_yticks(center_ticks(limit))
        ax.tick_params(colors=MUTED, labelsize=8, length=3, labelleft=i == 0)
        ax.set_axisbelow(True)
        ax.grid(color=GRID, linewidth=.65)
        for spine in ax.spines.values():
            spine.set_color("#91a6ae")
        name = result.method if result.method == "LatentAdditive" else method_title(result.method)
        ax.text(.5, 1.315, name, transform=ax.transAxes, ha="center", fontweight="bold", fontsize=13, color=INK)
        for x, name, value in zip((.07,.355,.645,.94), METRIC_NAMES, result.metrics):
            ax.text(x, 1.17, name, transform=ax.transAxes, ha="center", fontsize=8.4, color=MUTED)
            ax.text(x, 1.075, display_score(value), transform=ax.transAxes, ha="center",
                    fontsize=9.8, fontweight="bold", color=INK)
    fig.supxlabel("Observed expression effect", x=.52, y=.103, fontsize=11, color=INK)
    fig.supylabel("Predicted expression effect", x=.029, y=.395, fontsize=11, color=INK)
    cax = fig.add_axes([.757,.812,.199,.020])
    bar = fig.colorbar(ScalarMappable(norm=norm, cmap=COLOR_MAP), cax=cax,
                       orientation="horizontal", ticks=color_ticks(norm))
    bar.ax.set_xticklabels([str(n) for n in color_ticks(norm)])
    bar.ax.tick_params(colors=MUTED, labelsize=8, length=2)
    bar.ax.set_title("Genes per hexagon", fontsize=9, color=MUTED, loc="left")
    fig.text(.073, .045, "ATE-P and Top20-P are Pearson correlations. Dashed lines mark perfect agreement.",
             fontsize=9, color=MUTED)
    image = BytesIO()
    fig.savefig(image, format="png", dpi=145, metadata={"Software":"Matplotlib"})
    plt.close(fig)
    return image.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare the generated files with the archive")
    args = parser.parse_args()
    groups = read_results()
    plates = previews = panels = 0
    for (dataset, panel, target), results in sorted(groups.items()):
        methods = {method for _, method in results}
        shared_by_method = {method: max(results[budget, method].limit for budget in BUDGETS) for method in methods}
        observed_limit = max(float(np.abs(result.observed).max()) * 1.08 for result in results.values())
        shared = max(observed_limit, float(np.quantile(list(shared_by_method.values()), .90)))
        limits = {method: max(shared, bound) for method, bound in shared_by_method.items()}
        all_bins = {key: panel_bins(result, limits[result.method]) for key, result in results.items()}
        norm = color_scale(all_bins.values())
        for budget in BUDGETS:
            directory = OUTPUT / dataset / budget
            ordered = sorted((results[budget, method] for method in methods),
                             key=lambda result: (-(result.metrics[0] if result.metrics[0] is not None else -2),
                                                 result.method))
            bins = [all_bins[budget, result.method] for result in ordered]
            ranges = [limits[result.method] for result in ordered]
            put(directory / f"panel{panel}-{target}.svg",
                render_plate(dataset, budget, panel, target, ordered, bins, ranges, shared, norm), args.check)
            plates += 1
            panels += len(ordered)
        if panel == "1" and target == EXAMPLES[dataset]:
            example = [(budget, method) for budget in BUDGETS for method in FEATURED]
            limit = max(results[key].limit for key in example)
            bins = {key: panel_bins(results[key], limit) for key in example}
            norm = color_scale(bins.values())
            for budget in BUDGETS:
                ordered = [results[budget, method] for method in FEATURED]
                image = render_preview(dataset, budget, ordered, [bins[budget, method] for method in FEATURED], limit, norm)
                put(OUTPUT / dataset / budget / "preview.png", image, args.check)
                previews += 1
    if (plates, previews, panels) != (48, 4, 1488):
        raise ValueError(f"Unexpected output coverage: {plates} plates, {previews} previews, {panels} model panels")
    print(f"Validated {panels} model panels in {plates} vector plates and {previews} preview images.")


if __name__ == "__main__":
    main()
