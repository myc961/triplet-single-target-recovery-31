"""Build GitHub-readable tables from the archived benchmark scores."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from math import isclose, isfinite
from pathlib import Path
from statistics import fmean
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parent
DATASETS = ("GSE90063", "GSE211862")
BUDGETS = {"zero": "零测", "full": "全测"}
METRICS = ("ate_pearson", "ate_r2", "top20_pearson", "top20_r2")
HEADERS = ("ATE-Pearson ↑", "ATE-R² ↑", "Top20 Pearson ↑", "Top20 R² ↑")
BASELINES = {
    "TrainMean": "训练条件平均效应",
    "ObservedFullMean": "可见单靶训练均值",
    "PartnerSubtraction": "双靶减搭档",
    "TripleMinusPair": "三靶减搭档双靶",
    "TripleCorrection": "三靶校正",
    "Zero": "零效应",
}
ARCHIVE_METHODS = json.loads((ROOT / "methods-source.json").read_text(encoding="utf-8"))
METHODS = {row["id"]: row for row in ARCHIVE_METHODS["methods"]}
BASELINES_ACTIVE = {
    "zero": tuple(m for m in BASELINES if m != "ObservedFullMean"),
    "full": tuple(BASELINES),
}
MODES = (
    "零测沿用 GitHub 冻结划分，目标单靶细胞全部退出训练和验证。"
    "全测将对照和各扰动条件分别按 70%／15%／15% 划分，"
    "使用目标单靶的训练细胞。两套协议的单靶测试细胞不同，"
    "测试样本变化也会影响两套成绩之间的分差。"
)
GUIDE = (
    "ATE 评价全部 2,000 个基因，Top20 评价当折实测绝对效应最大的 20 个基因。"
    "先单独评分每个靶点，组内等权平均三个靶点，再等权平均四组。"
    "表中显示四位小数，CSV 保留原始精度。"
    "「—」表示指标无定义。恒为零的效应预测没有 Pearson 相关。"
)


def read(name):
    with (ROOT / name).open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def cell(value):
    return str(value).replace("|", r"\|").replace("\n", "<br>")


def table(headers, rows, numeric=0):
    assert all(len(row) == len(headers) for row in rows)
    def row(values):
        return "| " + " | ".join(map(cell, values)) + " |"
    return "\n".join([
        row(headers),
        row(["---"] * (len(headers) - numeric) + ["---:"] * numeric),
        *map(row, rows),
    ])


def save(path, blocks):
    dest = ROOT / path
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")


def values(row):
    return tuple(float(row[m]) if row[m] else None for m in METRICS)


def display_score(x):
    return "—" if x is None else f"{x:.4f}"


def method_title(name):
    return METHODS[name]["name"] if name in METHODS else BASELINES[name]


def paper(name):
    return f"[{method_title(name)}]({METHODS[name]['url']})"


def averages(rows):
    return tuple(fmean(col) if all(v is not None for v in col) else None
                 for col in zip(*map(values, rows)))


def compare(left, right, key):
    for metric, a, b in zip(METRICS, left, right):
        assert (a is None and b is None) or (
            a is not None and b is not None and isfinite(a) and isfinite(b)
            and isclose(a, b, rel_tol=1e-10, abs_tol=1e-10)
        ), (key, metric, a, b)


def audit():
    target = read("scores-per-target.csv")
    panel = read("scores-per-triplet.csv")
    summary = read("scores-summary.csv")
    assert len(METHODS) == 31
    assert len(target) == 1752 and len(panel) == 584 and len(summary) == 146
    fold_keys = Counter((r["dataset"], r["budget"], r["panel"], r["target"], r["method"]) for r in target)
    assert set(fold_keys.values()) == {1}
    truth = defaultdict(set)
    targets = defaultdict(list)
    panels = defaultdict(list)
    for r in target:
        key = (r["dataset"], r["budget"], r["panel"])
        truth[key].add(r["target"])
        targets[key + (r["method"],)].append(r)
        if r["method"] in METHODS:
            assert all(v is not None and isfinite(v) for v in values(r)), key
    assert len(truth) == 16 and all(len(t) == 3 for t in truth.values())
    for r in panel:
        key = (r["dataset"], r["budget"], r["panel"], r["method"])
        folds = targets.pop(key)
        assert len(folds) == 3
        compare(averages(folds), values(r), key)
        panels[(r["dataset"], r["budget"], r["method"])].append(r)
    assert not targets
    aggregate = {}
    for r in summary:
        key = (r["dataset"], r["budget"], r["method"])
        folds = panels.pop(key)
        assert len(folds) == 4
        compare(averages(folds), values(r), key)
        aggregate[key] = values(r)
    assert not panels
    expected = {(data, budget, model) for data in DATASETS for budget in BUDGETS
                for model in (*METHODS, *BASELINES_ACTIVE[budget])}
    assert set(aggregate) == expected
    return target, panel, aggregate


def new_method_ids():
    return tuple(METHODS)[ARCHIVE_METHODS["groups"][0][1]:]


def badges():
    folder = ROOT / "badges"
    folder.mkdir(exist_ok=True)
    for method in new_method_ids():
        title = method_title(method)
        width = 18 + round(sum(12 if ord(c) > 127 else 7.7 for c in title))
        markup = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="23" '
            f'viewBox="0 0 {width} 23" role="img" aria-label="{escape(title)}">'
            f'<title>{escape(title)}</title>'
            f'<rect width="{width}" height="23" rx="5" fill="#d6f5f0"/>'
            f'<text x="{width/2}" y="15.7" text-anchor="middle" '
            'font-family="Verdana,DejaVu Sans,sans-serif" font-size="11.5" font-weight="600" '
            f'fill="#0c4a50">{escape(title)}</text></svg>'
        )
        (folder / (method + ".svg")).write_text(markup + "\n", encoding="utf-8")


def home_table(aggregate, prefix):
    headers = ("排名", "方法与原论文", "期刊／会议及年份", "原论文任务", "原论文输入", "原论文输出",
               "模型架构与创新", *(f"{d} {b} ↑" for d in DATASETS for b in BUDGETS.values()))
    ordered = sorted(METHODS, key=lambda m: (-aggregate["GSE90063", "zero", m][0], method_title(m)))
    colored = set(new_method_ids())
    rows = []
    for rank, method in enumerate(ordered, 1):
        r = METHODS[method]
        label = f"![{r['name']}]({prefix}badges/{method}.svg)" if method in colored else f"**{r['name']}**"
        title = f"{label}<br>[{r['paper']}]({r['url']})"
        scores = tuple(display_score(aggregate[d, b, method][0]) for d in DATASETS for b in BUDGETS)
        rows.append((rank, title, r["venue"], r["task"], r["input"], r["output"], r["innovation"], *scores))
    return table(headers, rows, numeric=4)


def top_baselines(aggregate):
    descriptions = []
    for dataset in DATASETS:
        for budget in BUDGETS:
            candidates = ((key, aggregate[dataset, budget, key][0]) for key in BASELINES_ACTIVE[budget])
            name, score = max(((k, v) for k, v in candidates if v is not None), key=lambda pair: pair[1])
            descriptions.append(f"{dataset} {BUDGETS[budget]} {method_title(name)} {display_score(score)}")
    return "各列最高简单基线 ATE-Pearson 为 " + "、".join(descriptions) + "。"


def triplet_pages(target, panel):
    records = {(r["dataset"], r["budget"], r["panel"], r["method"], r["target"]): r for r in target}
    means = {(r["dataset"], r["budget"], r["panel"], r["method"]): r for r in panel}
    groups = {}
    for r in target:
        key = r["dataset"], r["panel"]
        names = tuple(r["atoms"].split("+"))
        assert len(names) == 3
        assert groups.setdefault(key, names) == names
    index = []
    for (dataset, group), atoms in sorted(groups.items(), key=lambda item: (DATASETS.index(item[0][0]), item[0][1])):
        scenario = f"{dataset}-panel{group}"
        index.append((dataset, group, "、".join(atoms), *(f"[{label}]({scenario}-{b}.md)" for b, label in BUDGETS.items())))
        for budget, label in BUDGETS.items():
            points = [(a, records[dataset, budget, group, next(iter(METHODS)), a]["target_test"]) for a in atoms]
            out = [
                f"# {dataset} 第 {group} 组三靶组合（{label}）",
                f"**组合**　{' + '.join(atoms)}",
                "[八组索引](README.md) · [四项指标汇总 CSV](../scores-summary.csv) · [全部方法及论文](../../README.md)",
                "同组每次只恢复一个靶点。三靶平均等权汇总三个单靶指标。留出的测试细胞数为 "
                + "、".join(f"{name} {count}" for name, count in points) + "。",
            ]
            rows = []
            for name in (*METHODS, *BASELINES_ACTIVE[budget]):
                kind = "模型" if name in METHODS else "简单基线"
                for atom in atoms:
                    r = records[dataset, budget, group, name, atom]
                    rows.append((kind, method_title(name), atom, *map(display_score, values(r))))
                average = values(means[dataset, budget, group, name])
                rows.append((kind, f"**{method_title(name)}**", "**三靶平均**", *(f"**{display_score(v)}**" for v in average)))
            if dataset == "GSE90063" and group == "1":
                out.insert(2, "[Stat3 结果图与同次训练曲线](../../learning-curves/stat3.md)")
            out.append(table(("类型", "方法", "目标", *HEADERS), rows, numeric=4))
            out.append("[逐靶原始精度 CSV](../scores-per-target.csv) · [组均值原始精度 CSV](../scores-per-triplet.csv)")
            save(f"triplets/{scenario}-{budget}.md", out)
    save("triplets/README.md", ["# 八组三靶组合的逐靶结果", "[四组汇总结果](../README.md) · [论文与方法](../../README.md)",
                               MODES, GUIDE,
                               table(("数据集", "组合编号", "三个目标靶点", "零测", "全测"), index),
                               "16 张分表共收录 1,488 条模型评分和 264 条简单基线评分。"
                               "[逐靶 CSV](../scores-per-target.csv) · [各组三靶均值 CSV](../scores-per-triplet.csv)"])


def reproduction_page():
    rows = []
    names = {row["name"]: row["id"] for row in METHODS.values()}
    for name, *columns in ARCHIVE_METHODS["original_task_audit"]:
        rows.append((paper(names[name]), *columns))
    save("original-reproduction.md", [
        "# 十种补跑方法的原论文任务核对",
        "[31 种方法的论文、模型与实验成绩](../README.md) · [两套数据的全测和零测](README.md)",
        "十种方法均有原论文相关任务的本机执行和评分记录。数据划分、汇总方式和指标定义的差异见各行说明。"
        "这些记录评价原论文任务。两套小鼠数据的零测和全测成绩另见结果表。",
        table(("方法", "原论文任务", "论文或作者发布指标", "本机原任务指标", "核对结论"), rows),
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", action="store_true", help="Print the homepage table with repository-root links")
    args = parser.parse_args()
    target, panel, summary = audit()
    if args.home:
        print("\n\n".join([
            "方法按 GSE90063 零测 ATE-Pearson 从高到低排序。浅青底色标记后来加入的 20 种方法。"
            "四列均为每个数据集和协议的平均 ATE-Pearson。",
            home_table(summary, "results/"),
            top_baselines(summary),
            "[四项指标汇总 CSV](results/scores-summary.csv) · "
            "[八组三靶的逐靶评分](results/triplets/README.md) · "
            "[原论文任务核对](results/original-reproduction.md) · [结果索引](results/README.md)",
        ]))
        return
    badges()
    save("README.md", [
        "# 31 种方法的实验结果",
        "[首页排名总表](../README.md) · [原论文任务核对](original-reproduction.md) · "
        "[八组三靶的逐靶评分](triplets/README.md) · [逐靶结果图和训练曲线](../learning-curves/README.md)",
        MODES,
        "## 四项指标与原始精度",
        GUIDE,
        "[四组汇总 CSV](scores-summary.csv) · [逐靶 CSV](scores-per-target.csv) · "
        "[逐组均值 CSV](scores-per-triplet.csv) · [指标与基线公式](formulas.md) · "
        "[完整 Word 报告](31-method-report.docx)",
        "分数覆盖 31 种方法、24 个预测目标和两套协议，合计 1,488 条逐靶模型评分。"
        "另有 264 条简单基线评分。",
    ])
    triplet_pages(target, panel)
    reproduction_page()
    print(f"Verified {len(METHODS)} methods, {len(target)} target rows, {len(panel)} panel rows and {len(summary)} macro rows.")


if __name__ == "__main__":
    main()
