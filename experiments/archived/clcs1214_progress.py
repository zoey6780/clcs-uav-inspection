"""Display persisted stage gates and checkpoint counts without changing any job."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import time


STAGES = (
    ("01_reproduction", "原始实验复现", "original_retry.log"),
    ("02_forecast", "预测模块", "forecast_pipeline.log"),
    ("03_supply_uncertainty", "运力与整改时间", "supply_uncertainty.log"),
    ("04_algorithms", "RHO 与 ALNS", "04_algorithms.log"),
    ("05_comparison", "先进算法对比", "05_comparison.log"),
    ("06_efficiency_scale", "计算效率与规模", "06_efficiency_scale.log"),
    ("07_validation_statistics", "独立验证与统计", "07_validation_statistics.log"),
)


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}


def progress_bar(done, total):
    if not total:
        return "等待批次初始化"
    filled = min(24, done * 24 // total)
    return f"[{'█' * filled}{'░' * (24 - filled)}] {done}/{total}  {done / total:.0%}"


def checkpoints(folder):
    return sum(1 for _ in (folder / "checkpoints").glob("*.json.gz"))


def latest_log(path):
    try:
        with path.open("rb") as source:
            source.seek(max(0, path.stat().st_size - 4096))
            lines = source.read().decode("utf-8", errors="replace").splitlines()
        return next((line for line in reversed(lines) if line.strip()), "")
    except OSError:
        return ""


def snapshot(root):
    gates = [read_json(root / name / "GATE.json").get("passed") is True for name, _, _ in STAGES]
    count = sum(gates)
    lines = [f"{datetime.now():%Y-%m-%d %H:%M:%S}   正式阶段  {progress_bar(count, len(STAGES))}"]
    if count == len(STAGES):
        lines.append("七个正式阶段均已通过验收。")
        return lines, True
    index = gates.index(False)
    name, label, log_file = STAGES[index]
    lines.append(f"当前阶段 {index + 1}/7  {label}")
    folder = root / name / "results"
    manifest = read_json(folder / "manifest.json")
    complete = read_json(folder / "COMPLETE.json")
    if index == 2 and manifest:
        layouts = len(manifest["layouts"])
        fleet_rotations = sum(1 if size in (5, 10) else 5 for size in manifest["fleet_sizes"])
        for experiment, total in (
            ("E05", layouts * fleet_rotations * len(manifest["alphas"])),
            ("E06", len(manifest["scenarios"]) * len(manifest["sd_multipliers"])),
        ):
            lines.append(f"{experiment} 参数批次  {progress_bar(checkpoints(folder / experiment), total)}")
    elif index >= 3 and manifest:
        lines.append(f"正式批次  {progress_bar(checkpoints(folder), len(manifest.get('requests', [])))}")
    elif index == 1 and manifest:
        lines.append(f"正式批次  {progress_bar(checkpoints(folder), len(manifest.get('scenarios', [])))}")
    if complete.get("passed") is True:
        lines.append("原始运行已写入，阶段验收或报告待完成。")
    log = latest_log(root / "logs" / log_file)
    if log:
        lines.append("最新日志  " + log)
    return lines, False


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--watch", action="store_true", help="refresh every 10 seconds")
    args = parser.parse_args()
    try:
        while True:
            lines, finished = snapshot(args.root)
            if args.watch and sys.stdout.isatty():
                print("\033[H\033[J", end="")
            print("\n".join(lines), flush=True)
            if args.watch and not finished:
                print("每 10 秒刷新。Ctrl+C 只退出查看。", flush=True)
                time.sleep(10)
            else:
                return
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
