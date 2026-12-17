"""Consolidate verified results without changing raw experimental data."""
import csv
import json
from pathlib import Path
import shutil
import struct
import sys

from clcs1214_workbook_inputs import DECIMAL, INTEGER, PERCENT, SMALL_DECIMAL, phase1, phase2, phase3, sheet


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


root = Path(sys.argv[1])
out = root / "最终结果"
figures = out / "英文图表"
figures.mkdir(parents=True, exist_ok=True)
stages = sorted(p for p in root.iterdir() if p.is_dir() and p.name[:2].isdigit())
assert [p.name[:2] for p in stages] == [f"{n:02}" for n in range(1, 8)]
reports = [stage / "report" for stage in stages]
gate1 = stages[0] / "verified_batches" / "01_reproduction"
gates = [load(gate1 / "GATE.json"), *[load(stage / "GATE.json") for stage in stages[1:]]]
assert all(gate["passed"] is True for gate in gates)
counts = [
    sum(load(path)["candidate_rows"] for path in (gate1 / "validation").glob("*.json")),
    gates[1]["runs"], gates[2]["E05_runs"] + gates[2]["E06_runs"], *[gate["runs"] for gate in gates[3:]],
]
assert counts[:3] == [4400, 5200, 26000]
assert (root / "work" / "ALL_STAGES_PASSED").read_text().strip().endswith(" ALL_STAGES_PASSED")
by_id = {}
for path in sorted(root.glob("[0-9][0-9]_*/**/Fig*.pdf")):
    if any(part in ("smoke", "checkpoints") for part in path.relative_to(root).parts):
        continue
    by_id.setdefault(int(path.name[3:5]), path)
assert set(by_id) == set(range(1, 12)), sorted(by_id)
for pdf in by_id.values():
    png = pdf.with_suffix(".png")
    assert pdf.read_bytes().startswith(b"%PDF-"), pdf
    with png.open("rb") as handle:
        assert handle.read(8) == b"\x89PNG\r\n\x1a\n"
        while True:
            size, chunk = struct.unpack(">I4s", handle.read(8))
            if chunk == b"pHYs":
                x, y, unit = struct.unpack(">IIB", handle.read(size))
                assert unit == 1 and abs(x * .0254 - 600) < .1 and abs(y * .0254 - 600) < .1, png
                break
            assert chunk not in (b"IDAT", b"IEND"), png
            handle.seek(size + 4, 1)
    for path in (pdf, png):
        shutil.copy2(path, figures / path.name)

stage_rows = [dict(stage=index, name=stage.name, runs=count, gate="Passed", failures=gate.get("failures"))
              for index, (stage, count, gate) in enumerate(zip(stages, counts, gates), 1)]
primary = [r for r in read(reports[6] / "paired_significance.csv") if r["family"] == "primary"]
assert len(primary) == 4 and all(int(row["n_maps"]) == 10 for row in primary)
holdout = load(stages[6] / "results" / "manifest.json")["requests"]
assert len(holdout) == 40 and len({row["layout"] for row in holdout}) == 10
assert all(row["repeats"] == 10 and len(row["arms"]) == 12 for row in holdout)
stat_cols = (
    ("comparator", "Comparator arm", 19, None), ("metric", "Endpoint", 24, None),
    ("n_maps", "Paired maps", 16, INTEGER), ("usable_pairs", "Usable pairs", 17, INTEGER),
    ("mean_diff", "CLCS minus comparator (min)", 34, DECIMAL),
    ("ci_low", "95% CI low", 16, DECIMAL), ("ci_high", "95% CI high", 16, DECIMAL),
    ("paired_t_p_holm", "Holm-adjusted paired t p", 26, SMALL_DECIMAL),
    ("wilcoxon_p_holm", "Holm-adjusted Wilcoxon p", 30, SMALL_DECIMAL),
)
summary_columns = (
    ("scenario", "Scenario", 43, None), ("size", "Stations", 15, INTEGER),
    ("arm", "Arm", 10, None), ("scheduled", "Scheduled runs", 19, INTEGER),
    ("completed", "Completed runs", 19, INTEGER), ("timeout_rate", "Timeout rate", 17, PERCENT),
    ("closure_min_mean", "Closed-loop completion (min)", 32, DECIMAL),
    ("flight_min_mean", "Fleet sortie operation (min)", 32, DECIMAL),
    ("planning_seconds_mean", "Planning time (s)", 20, DECIMAL),
    ("mean_decision_seconds_mean", "Mean decision time (s)", 23, SMALL_DECIMAL),
    ("overall_peak_rss_mib_mean", "Peak RSS (MiB)", 19, DECIMAL),
)
sheets = [
    sheet("Pipeline", "Formal experiment verification", stage_rows, (
        ("stage", "Stage", 12, INTEGER), ("name", "Experiment folder", 40, None),
        ("runs", "Run records", 18, INTEGER), ("gate", "Gate", 15, None),
        ("failures", "Unsuccessful runs (reported)", 31, INTEGER))),
    sheet("Holdout primary tests", "Independent validation primary tests", primary, stat_cols),
    *phase1(gate1), *phase2(stages[1] / "results"), *phase3(stages[2] / "results"),
]
for i, label in enumerate(("Algorithm development", "Combined comparison", "Efficiency and scale", "Holdout results"), 3):
    sheets.append(sheet(label, label, read(reports[i] / "detailed_summary.csv"), summary_columns))
(root / "work" / "final_workbook.json").write_text(json.dumps({"sheets": sheets}, ensure_ascii=False), encoding="utf-8")
with (out / "独立验证_主要检验.csv").open("w", encoding="utf-8-sig", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(primary[0]))
    writer.writeheader()
    writer.writerows(primary)


def fmt(row, name, digits=2):
    return f"{float(row[name]):.{digits}f}" if row.get(name) else "—"


def pvalue(row, name):
    return f"{float(row[name]):.4g}" if row.get(name) else "—"


endpoint = {"flight_min": "机队总架次运行时间", "closure_min": "平均闭环完成时间"}
report = [
    "# CLCS 补跑实验结果", "",
    "服务器完成时间为 2026-12-14 12:38:10（UTC+8）。七个阶段的验收记录均已核对。", "",
    "## 独立地图验证", "",
    "10 张新地图、4 个场景、每场景 10 次重复、12 种算法，共 4,800 条运行记录。"
    "统计单位为地图。先对同图同场景的配对重复取平均，再在地图内等权合并场景。", "",
    "下表差值为全量 CLCS（L）减对照。A 为原始基线，J 为 ALNS + RHO。负值表示耗时下降。", "",
    "| 对照 | 指标 | 可用配对样本 | 差值（分钟） | 95% CI | Holm 校正配对 t 检验 p | Holm 校正 Wilcoxon p |",
    "|---|---|---:|---:|---:|---:|---:|",
]
for row in primary:
    report.append(f"| {row['comparator']} | {endpoint[row['metric']]} | {row['usable_pairs']} | "
                  f"{fmt(row, 'mean_diff')} | [{fmt(row, 'ci_low')}, {fmt(row, 'ci_high')}] | "
                  f"{pvalue(row, 'paired_t_p_holm')} | {pvalue(row, 'wilcoxon_p_holm')} |")
report.extend(["", "95% CI 为地图级配对差值的 t 区间。Bootstrap 区间、效应量、校正前 p 值及其他对照见统计 CSV。",
               "", "## 预测与规模实验", ""])
calibration = [row for row in read(stages[1] / "results" / "calibration_summary.csv")
               if row["scenario"] == "pooled"]
for row in calibration:
    report.append(f"- {row['model']} 的 pooled Brier 分数为 {fmt(row, 'brier_score', 4)}。"
                  f"两种模型共用 {int(row['n']):,} 个预测时点。")
report.extend([f"- E05 和 E06 分别保留 {gates[2]['E05_runs']:,} 与 {gates[2]['E06_runs']:,} 条运行记录。",
               f"- 计算效率与规模阶段共 {counts[5]:,} 条记录，"
               f"其中 {gates[5]['failures']:,} 条未成功。详细规模、方法和失败类型见阶段 6 报告。",
               "", "## 验收与运行记录", "", "| 阶段 | 运行记录 | 未成功记录（该阶段验收文件提供时） |",
               "|---|---:|---:|"])
for row in stage_rows:
    failed = row["failures"] if row["failures"] is not None else "见阶段原始表"
    report.append(f"| {row['name']} | {row['runs']:,} | {failed} |")
report.extend(["", "阶段 5 复用了阶段 4 中口径相同的对照记录。各阶段行数不能直接相加当作独立运行数。"
               "规模实验保留超时与不可行记录。主指标均值和配对检验使用可用样本，分母与失败数同时保留。",
               "", "## 文件索引", "",
               "- CLCS实验汇总.xlsx 汇总各阶段和最终主要检验。",
               "- 独立验证_主要检验.csv 保存四项主要检验的完整字段。",
               "- 英文图表目录包含 Fig. 1–11 的 PDF 与 600 dpi PNG。",
               "- 各阶段目录保留逐次数据、配置、种子、检查点、统计结果及日志。"])
(out / "实验结果总览.md").write_text("\n".join(report) + "\n", encoding="utf-8")
print(json.dumps(dict(counts=counts, figures=len(by_id), primary=primary), ensure_ascii=False))
