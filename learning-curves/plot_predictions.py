"""Render score-checked prediction charts and pair them with archived fit curves.

Use Python 3.9+, NumPy and Matplotlib. Run from any working directory.
With --check, compare all generated assets to the checked-in files.
"""
import argparse
from collections import defaultdict
from html import escape
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, to_hex
from matplotlib.ticker import MaxNLocator
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CURVES = ROOT / "learning-curves"
sys.path.insert(0, str(ROOT / "results"))
from verify_scores import BUDGETS, DATASETS, match, rows, score

KEY = ("method", "dataset", "panel", "target", "budget")
BUDGET_LABELS = {"zero": "零测", "full": "全测"}
SHORT_METRICS = ("ATE-Pearson", "ATE-R²", "Top20 Pearson", "Top20 R²")
DISPLAY_NAMES = {
    "LatentAdditive": "PerturBench LatentAdditive",
    "JanossyPooling": "Janossy Pooling",
    "SetTransformer": "Set Transformer",
}
FEATURED = ("SAMS-VAE", "CRADLE-VAE", "PerturbedVAE", "LatentAdditive")
COLOR_MAP = plt.get_cmap("viridis")
COUNT_SCALE = LogNorm(vmin=1, vmax=2000)


def fit_key(row):
    return tuple(row[name] for name in KEY)


def display_score(value):
    return f"{value:.4f}" if value is not None else "—"


def put(path, data, check):
    if isinstance(data, str):
        data = data.encode("utf-8")
    if check:
        if not path.exists() or path.read_bytes() != data:
            raise ValueError(f"Missing or differing asset: {path.relative_to(ROOT)}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def plot_limit(prediction, observed):
    bound = max(np.abs(observed).max(), np.abs(prediction).max())
    return float(bound) * 1.08 if bound else 1.0


def hexagons(x, y, left, top, size, limit, columns=37):
    """Assign each point to the nearest center on a regular hexagonal grid."""
    step = size / columns
    row_height = step * np.sqrt(3) / 2
    u = (x / limit + 1) * size / (2 * step)
    v = (1 - y / limit) * size / (2 * row_height)
    col0, row0 = np.rint(u), 2 * np.rint(v / 2)
    col1, row1 = np.rint(u - .5) + .5, 2 * np.rint((v - 1) / 2) + 1
    even = (u - col0)**2 + .75 * (v - row0)**2 <= (u - col1)**2 + .75 * (v - row1)**2
    centers = np.column_stack((np.where(even, col0, col1), np.where(even, row0, row1)))
    unique, counts = np.unique(centers, axis=0, return_counts=True)
    if counts.sum() != x.size:
        raise ValueError("Hexbin count differs from the number of scored genes")
    for (col, row), count in zip(unique, counts):
        yield left + col * step, top + row * row_height, step, int(count)


def result_svg(row, observed, prediction, metrics):
    width, height = 536, 535
    left, top, size = 96, 94, 366
    right, bottom = left + size, top + size
    limit = plot_limit(prediction, observed)
    method = escape(DISPLAY_NAMES.get(row["method"], row["method"]))
    protocol = "Zero" if row["budget"] == "zero" else "Full"
    title = f'{method} / {escape(row["target"])}'
    subtitle = f'{row["dataset"]} · Triplet {row["panel"]} · {protocol} · {row["target_test"]} test cells'
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img">',
        f'<title>{title}: observed and predicted effects</title>',
        '<desc>Each hexagon counts scored genes. The dashed line shows equal observed and predicted effects.</desc>',
        '<style>text{font-family:Arial,sans-serif;fill:#173b4b}.small{font-size:13px}'
        '.metric{font-size:15px;font-weight:bold}.axis{font-size:14px}.title{font-size:22px;font-weight:bold}</style>',
        f'<rect width="{width}" height="{height}" fill="white"/>',
        '<path d="M14 12v43" stroke="#13736e" stroke-width="4"/>',
        f'<text x="24" y="29" class="title">{title}</text>',
        f'<text x="24" y="50" class="small">{subtitle}</text>',
        f'<rect x="{left}" y="{top}" width="{size}" height="{size}" fill="#f8fafb" stroke="#95a6ac"/>',
    ]
    for index, (name, value) in enumerate(zip(SHORT_METRICS, metrics)):
        out.append(f'<text x="{95 + 120 * index}" y="70" class="small" text-anchor="middle">{name}</text>')
        out.append(f'<text x="{95 + 120 * index}" y="88" class="metric" text-anchor="middle">{display_score(value)}</text>')
    for tick in MaxNLocator(nbins=4, symmetric=True).tick_values(-limit, limit):
        if -limit < tick < limit:
            x = left + (1 + tick / limit) * size / 2
            y = top + (1 - tick / limit) * size / 2
            value = f"{tick:.3g}" if tick else "0"
            out.extend([
                f'<path d="M{x:.2f},{top}v{size}M{left},{y:.2f}h{size}" stroke="#d8e2e5"/>',
                f'<text x="{x:.2f}" y="{bottom + 19}" text-anchor="middle" class="small">{value}</text>',
                f'<text x="{left - 8}" y="{y + 4:.2f}" text-anchor="end" class="small">{value}</text>',
            ])
    by_count = defaultdict(list)
    for cx, cy, step, count in hexagons(observed, prediction, left, top, size, limit):
        half = step / 2
        radius = step / np.sqrt(3)
        by_count[count].append(
            f'M{cx:.2f} {cy-radius:.2f}l{half:.2f} {radius/2:.2f}v{radius:.2f}'
            f'l-{half:.2f} {radius/2:.2f}-{half:.2f} -{radius/2:.2f}v-{radius:.2f}z'
        )
    for count, paths in sorted(by_count.items()):
        out.append(f'<path fill="{to_hex(COLOR_MAP(COUNT_SCALE(count)))}" d="{"".join(paths)}"/>')
    out.extend([
        f'<path d="M{left},{bottom}L{right},{top}" stroke="#57717d" stroke-width="1.4" stroke-dasharray="6 5" opacity=".85"/>',
        f'<text x="{left+size/2}" y="{bottom+39}" class="axis" text-anchor="middle">Observed expression effect</text>',
        f'<text x="31" y="{top+size/2}" class="axis" text-anchor="middle" transform="rotate(-90 31 {top+size/2})">Predicted expression effect</text>',
        '<text x="96" y="520" class="small">Genes per hexagon</text>',
    ])
    for index, count in enumerate((1, 10, 100, 1000, 2000)):
        x = 220 + index * 48
        out.append(f'<rect x="{x}" y="507" width="11" height="12" fill="{to_hex(COLOR_MAP(COUNT_SCALE(count)))}"/>')
        out.append(f'<text x="{x+14}" y="518" class="small">{count}</text>')
    out.append('</svg>')
    return "\n".join(out) + "\n"


def relative_plots(row, run):
    base = f'{row["method"]}/{row["dataset"]}/panel{row["panel"]}/{row["target"]}-{row["budget"]}.svg'
    return f"prediction-plots/{base}", f"plots/{base}" if run["records"] else None


def thumbnail(url, description):
    if url is None:
        return ""
    return f'<a href="{url}"><img src="{url}" width="405" alt="{escape(description, quote=True)}"></a>'


def paired_row(row, run, prefix):
    pred, curve = relative_plots(row, run)
    valid_note = " · 验证分数" if run["validation_field"] else ""
    status = ""
    if curve:
        status = "训练损失" if "loss" in run["training_field"] else "拟合目标"
        status += valid_note
        if not run["validation_field"]:
            status += "（无逐步验证记录）"
    diag = f' · {row["target_test"]} 个测试细胞'
    label = f'**{escape(row["target"])}**<br>{BUDGET_LABELS[row["budget"]]}{diag}'
    paired = thumbnail(prefix + pred, f'{row["target"]} {BUDGET_LABELS[row["budget"]]} 实测与预测')
    fit = thumbnail(prefix + curve if curve else None, status)
    return f"| {label} | {paired} | {fit} |"


def method_page(method, method_rows, runs):
    title = DISPLAY_NAMES.get(method, method)
    body = [
        f"# {title} 的实测、预测与拟合记录", "",
        "[返回方法索引](../README.md) · [逐靶分数 CSV](../../results/scores-per-target.csv) · [指标公式](../../results/formulas.md)", "",
        "每行对应同一数据集、三靶组、目标、协议的一个运行。左图每个六边形的颜色表示其中的基因数，虚线表示预测等于实测。图中四项指标与逐靶结果表一致。右图若有竖虚线，表示实际用于产生测试预测的检查点。", "",
    ]
    if method in ("MapPFN", "TabPFNv2"):
        body.extend(["该方法使用冻结预训练权重进行推断，曲线栏留空。", ""])
    for dataset in DATASETS:
        body.extend([f"## {dataset}", ""])
        for panel in ("1", "2", "3", "4"):
            part = [r for r in method_rows if r["dataset"] == dataset and r["panel"] == panel]
            atoms = escape(part[0]["atoms"].replace("+", " + "))
            zero_table = f"../../results/triplets/{dataset}-panel{panel}-zero.md"
            full_table = f"../../results/triplets/{dataset}-panel{panel}-full.md"
            body.extend([
                "<details>", f"<summary>第 {panel} 组 · {atoms}</summary>", "",
                f"[零测分数]({zero_table}) · [全测分数]({full_table})", "",
                "| 靶点与协议 | 实测与预测效应 | 拟合或训练曲线 |", "| --- | --- | --- |",
            ])
            for row in sorted(part, key=lambda r: (r["target"], BUDGETS.index(r["budget"]))):
                body.append(paired_row(row, runs[fit_key(row)], "../"))
            body.extend(["", "</details>", ""])
    return "\n".join(body)


def overview(plots):
    """Use a common x/y domain and a common density scale in all eight panels."""
    from io import BytesIO

    fig, axes = plt.subplots(2, 4, figsize=(15.6, 8.6), layout=None)
    fig.patch.set_facecolor("#fcfdfd")
    fig.subplots_adjust(left=.10, right=.91, top=.756, bottom=.13, wspace=.11, hspace=.50)
    limit = max(plot_limit(prediction, observed) for _, observed, prediction, _ in plots)
    fig.text(.10, .956, "Recovering single-target Stat3 expression effects",
             fontsize=24, fontweight="bold", color="#173b4b")
    fig.text(.10, .911, "GSE90063  /  Triplet 1: Nfkb1 + Stat1 + Stat3",
             fontsize=13, color="#456270")
    fig.text(.10, .875, "Each panel compares 2,000 scored genes. Each protocol uses its own held-out test cells.",
             fontsize=11, color="#456270")
    collection = None
    for ax, (row, observed, prediction, metrics) in zip(axes.flat, plots):
        first_col = ax in axes[:, 0]
        upper = ax in axes[0]
        ax.set_facecolor("#f8fafb")
        collection = ax.hexbin(
            observed, prediction, gridsize=37, mincnt=1,
            extent=(-limit, limit, -limit, limit), cmap=COLOR_MAP, norm=COUNT_SCALE,
            linewidths=0, rasterized=True,
        )
        if int(np.sum(collection.get_array())) != observed.size:
            raise ValueError("Overview discarded scored genes")
        ax.plot([-limit, limit], [-limit, limit], "--", color="#64808a", linewidth=1.15)
        ax.axhline(0, color="#b6c6cd", linewidth=.7, zorder=0)
        ax.axvline(0, color="#b6c6cd", linewidth=.7, zorder=0)
        ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal")
        name = row["method"]
        if upper:
            ax.text(.5, 1.21, name, transform=ax.transAxes, ha="center", fontsize=13, fontweight="bold", color="#173b4b")
        for x, (mn, value) in zip((.10, .36, .64, .91), zip(("ATE-P", "ATE-R²", "Top20-P", "Top20-R²"), metrics)):
            ax.text(x, 1.13, mn, transform=ax.transAxes, ha="center", fontsize=8, color="#456270")
            ax.text(x, 1.055, display_score(value), transform=ax.transAxes, ha="center",
                    fontsize=9.2, fontweight="bold", color="#173b4b")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, symmetric=True))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, symmetric=True))
        ax.tick_params(axis="both", labelsize=9, labelcolor="#456270", color="#456270",
                       labelleft=first_col, labelbottom=not upper)
        for spine in ax.spines.values():
            spine.set_color("#91a6ae")
        if first_col:
            label = "ZERO" if upper else "FULL"
            box = ax.get_position()
            fig.text(.035, box.y0 + box.height * .63, label, fontweight="bold", fontsize=12, color="#126d67")
            fig.text(.035, box.y0 + box.height * .52, f'{row["target_test"]} test',
                     fontsize=10, color="#456270")
            fig.text(.035, box.y0 + box.height * .43, "cells", fontsize=10, color="#456270")
    fig.supxlabel("Observed expression effect", x=.51, y=.071, fontsize=13, color="#173b4b")
    fig.supylabel("Predicted expression effect", x=.016, y=.45, fontsize=13, color="#173b4b")
    color_ax = fig.add_axes([.927, .17, .011, .54])
    colorbar = fig.colorbar(collection, cax=color_ax, ticks=[1, 10, 100, 1000, 2000])
    colorbar.set_label("Genes per hexagon", color="#173b4b", fontsize=10)
    colorbar.ax.tick_params(labelsize=8, labelcolor="#456270")
    image = BytesIO()
    fig.savefig(image, format="png", dpi=180, facecolor=fig.get_facecolor(), metadata={"Software": "Matplotlib"})
    plt.close(fig)
    return image.getvalue()


def stat3_page(plots, runs):
    body = [
        "# GSE90063 第 1 组 · Stat3 的实测与预测", "",
        "[返回方法索引](README.md) · [零测逐靶分数](../results/triplets/GSE90063-panel1-zero.md) · [全测逐靶分数](../results/triplets/GSE90063-panel1-full.md)", "",
        "上排为零测，下排为全测。两套协议使用各自留出的测试细胞。图中 ATE-P 和 Top20-P 分别对应表中的 ATE-Pearson 和 Top20 Pearson。", "",
        "![四个方法的 Stat3 实测与预测效应，按零测和全测分别展示](figures/stat3-result-hexbin.png)", "",
        "## 与同一次运行的曲线对照", "",
        "| 方法与协议 | 实测与预测效应 | 训练与验证曲线 |", "| --- | --- | --- |",
    ]
    for row, _, _, _ in plots:
        line = paired_row(row, runs[fit_key(row)], "")
        body.append(line.replace("| **Stat3**", f'| **{DISPLAY_NAMES.get(row["method"], row["method"])}**', 1))
    return "\n".join(body) + "\n"


def dataset_target_page(folds, runs):
    example = folds[0]
    dataset, panel, target = (example[column] for column in ("dataset", "panel", "target"))
    atoms = example["atoms"].replace("+", " + ")
    scores = f"../../../results/triplets/{dataset}-panel{panel}"
    body = [
        f"# {dataset} · 第 {panel} 组 · {target}", "",
        f"三靶组合 **{atoms}**。每行的预测图与曲线来自同一方法、靶点和协议。各协议按该靶点的 ATE-Pearson 从高到低排列。", "",
        f"[返回 {dataset} 图集](README.md) · [零测逐靶评分]({scores}-zero.md) · [全测逐靶评分]({scores}-full.md)", "",
        "点击图可查看原图。MapPFN 和 TabPFNv2 使用冻结权重推断，曲线栏留空。", "",
    ]
    for budget in BUDGETS:
        group = sorted(
            (r for r in folds if r["budget"] == budget),
            key=lambda r: (-float(r["ate_pearson"]), r["method"]),
        )
        tag = "<details open>" if budget == "zero" else "<details>"
        n_test = {r["target_test"] for r in group}
        if len(n_test) != 1:
            raise ValueError(f"Inconsistent held-out cell count for {dataset} {panel} {target} {budget}")
        body.extend([
            tag, f"<summary>{BUDGET_LABELS[budget]} · {len(group)} 种方法 · {n_test.pop()} 个测试细胞</summary>", "",
            "| 方法 | 实测与预测效应 | 拟合或训练曲线 |", "| --- | --- | --- |",
        ])
        for row in group:
            method = row["method"]
            name = DISPLAY_NAMES.get(method, method)
            link = f'[{name}](../../methods/{method}.md#{dataset.lower()})'
            summary = f'{link}<br>ATE-Pearson {display_score(float(row["ate_pearson"]))}'
            prediction, curve = relative_plots(row, runs[fit_key(row)])
            result_img = thumbnail("../../" + prediction, f'{name} {target} {BUDGET_LABELS[budget]} 实测与预测')
            loss_img = thumbnail("../../" + curve if curve else None, f'{name} {target} {BUDGET_LABELS[budget]} 拟合曲线')
            body.append(f"| {summary} | {result_img} | {loss_img} |")
        body.extend(["", "</details>", ""])
    return "\n".join(body)


def dataset_indexes(model_rows, runs, check):
    showcases = {
        "GSE90063": ("Stat3", "../../figures/stat3-result-hexbin.png", "../../stat3.md"),
        "GSE211862": ("Myod1", "../../../gallery/figures/04_myod1.png", "panel1-Myod1.md"),
    }
    datasets = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in model_rows:
        datasets[row["dataset"]][row["panel"]][row["target"]].append(row)

    for dataset in DATASETS:
        panels = datasets[dataset]
        collection = [row for targets in panels.values() for folds in targets.values() for row in folds]
        curve_count = sum(bool(runs[fit_key(row)]["records"]) for row in collection)
        folder = CURVES / "by-dataset" / dataset
        body = [
            f"# {dataset} 结果图与训练曲线", "",
            "[返回数据集汇总](../../../results/dataset-summary.md) · [按方法查看](../../README.md) · "
            f"[切换到另一个数据集](../{next(d for d in DATASETS if d != dataset)}/README.md)", "",
            f"本页汇集已发布的 {len(collection)} 张逐靶预测图和 {curve_count} 张拟合曲线。"
            "选一个靶点后，可按零测和全测查看所有方法。", "",
            f"[零测完整拼图](../../montages/{dataset}/zero/README.md) · "
            f"[全测完整拼图](../../montages/{dataset}/full/README.md)", "",
            "## 四组三靶组合", "",
            "| 组别 | 按靶点查看预测图与训练曲线 | 逐靶评分表 |",
            "| --- | --- | --- |",
        ]
        for panel, targets in sorted(panels.items(), key=lambda part: int(part[0])):
            scores = f"../../../results/triplets/{dataset}-panel{panel}"
            atom_order = next(iter(targets.values()))[0]["atoms"].split("+")
            links = []
            for target in atom_order:
                filename = f"panel{panel}-{target}.md"
                links.append(f"[{target}]({filename})")
                put(folder / filename, dataset_target_page(targets[target], runs), check)
            body.append(
                f"| 第 {panel} 组 | {' · '.join(links)} | [零测]({scores}-zero.md) · [全测]({scores}-full.md) |"
            )
        target, image, paired_page = showcases[dataset]
        body.extend([
            "", f"## 第 1 组 {target} 已发布示例", "",
            f"![{dataset} 第 1 组 {target} 实测与预测效应]({image})", "",
            f"[打开 {target} 的结果图与对应曲线]({paired_page})", "",
        ])
        put(folder / "README.md", "\n".join(body), check)


def montage_indexes(model_rows, check):
    sections = defaultdict(lambda: defaultdict(dict))
    for row in model_rows:
        key = (row["dataset"], row["budget"])
        panel = sections[key][row["panel"]]
        panel[row["target"]] = row["atoms"]

    for (dataset, budget), panels in sections.items():
        label = BUDGET_LABELS[budget]
        other = "full" if budget == "zero" else "zero"
        example = "Stat3" if dataset == "GSE90063" else "Myod1"
        parts = [
            f"# {dataset} · {label} · 逐基因结果拼图", "",
            "[四套拼图入口](../../../../README.md#四套结果拼图) · "
            f"[{BUDGET_LABELS[other]}拼图](../{other}/README.md) · "
            f"[按靶点查看原图与训练曲线](../../../by-dataset/{dataset}/README.md)", "",
            "本页按四组三靶组合排版。每组的三个靶点各有一张拼图，每张包含该靶点的全部 31 种方法。"
            "横轴为实测表达效应，纵轴为预测效应，虚线表示二者相等，六边形的颜色表示区域内的基因数。"
            "每个方法的小图列出该靶点的四项评分。", "",
            f"![{dataset} {label}第一组 {example} 的四方法预览](preview.png)", "",
        ]
        for panel in sorted(panels, key=int):
            entries = panels[panel]
            atoms = next(iter(entries.values())).split("+")
            group_scores = f"../../../../results/triplets/{dataset}-panel{panel}-{budget}.md"
            parts.extend([
                f"## 第 {panel} 组 · {' + '.join(atoms)}", "",
                f"[本组逐靶四项指标及基线]({group_scores})", "",
            ])
            for target in atoms:
                chart = f"panel{panel}-{target}.svg"
                curves = f"../../../by-dataset/{dataset}/panel{panel}-{target}.md"
                parts.extend([
                    "<details open>" if panel == "1" and target == example else "<details>",
                    f"<summary>{target} · 展开 31 种方法的拼图</summary>", "",
                    f"[打开完整拼图]({chart}) · [原图与对应训练曲线]({curves})", "",
                    f"![{dataset} {label}第 {panel} 组 {target} 的 31 种方法]({chart})", "",
                    "</details>", "",
                ])
        destination = CURVES / "montages" / dataset / budget / "README.md"
        put(destination, "\n".join(parts), check)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="check existing plots and method pages")
    parser.add_argument("--dataset-index-only", action="store_true",
                        help="build dataset pages using published figures")
    args = parser.parse_args()
    model_rows = [r for r in rows("scores-per-target.csv") if r["category"] == "model"]
    import csv
    with (CURVES / "runs.csv").open(encoding="utf-8-sig", newline="") as file:
        run_rows = list(csv.DictReader(file))
    joint_runs = {fit_key(r): r for r in run_rows}
    if len(joint_runs) != len(run_rows) or set(joint_runs) != {fit_key(r) for r in model_rows}:
        raise ValueError("Score rows and curve records must match one for one")

    dataset_indexes(model_rows, joint_runs, args.check)
    montage_indexes(model_rows, args.check)
    if args.dataset_index_only:
        print(f"Indexed {len(model_rows)} published prediction charts by dataset and target.")
        return
    by_method = defaultdict(list)
    special = {}
    pairs = 0
    for budget in BUDGETS:
        with np.load(ROOT / "results" / "vectors" / f"{budget}.npz", allow_pickle=False) as vectors:
            for row in (entry for entry in model_rows if entry["budget"] == budget):
                ident = fit_key(row)
                stem = f'panel{row["panel"]}__{row["dataset"]}_{row["target"]}'
                prediction = vectors[stem + "__" + row["method"]]
                observed = vectors[stem + "__truth"]
                metrics = score(prediction, observed)
                match(metrics, row, ident)
                run = joint_runs[ident]
                plot, curve = relative_plots(row, run)
                if curve:
                    if not (CURVES / curve).is_file():
                        raise FileNotFoundError(CURVES / curve)
                    pairs += 1
                put(CURVES / plot, result_svg(row, observed, prediction, metrics), args.check)
                by_method[row["method"]].append(row)
                if row["dataset"] == "GSE90063" and row["panel"] == "1" and row["target"] == "Stat3" and row["method"] in FEATURED:
                    special[budget, row["method"]] = row, observed, prediction, metrics

    for method, records in by_method.items():
        put(CURVES / "methods" / f"{method}.md", method_page(method, records, joint_runs), args.check)
    ordered = [special[budget, method] for budget in BUDGETS for method in FEATURED]
    put(CURVES / "figures" / "stat3-result-hexbin.png", overview(ordered), args.check)
    put(CURVES / "stat3.md", stat3_page(ordered, joint_runs), args.check)
    print(f"{len(model_rows)} score-verified result charts, {pairs} paired fit curves, {len(by_method)} method pages")


if __name__ == "__main__":
    main()
