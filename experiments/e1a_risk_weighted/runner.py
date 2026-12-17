from pathlib import Path
import sys, csv, ast, statistics, json, hashlib, platform, time

ROOT = Path(r"D:\github\clcs-uav-inspection\experiments")
OUT = ROOT / "e1a_risk_weighted"
SRC = ROOT / "source" / "formal_engine_scaled.py"
sys.path.insert(0, str(ROOT / "source"))
import supplement_20261202 as s

def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    source = SRC.read_text(encoding="utf-8")
    old = "delay=sum(max(0.,min(ct,240)-plan_before[j]) for j,ct in survey.items())"
    new = "delay=sum(RISK_PROBABILITY[points[j].risk]/0.13 * max(0.,min(ct,240)-plan_before[j]) for j,ct in survey.items())"
    assert old in source
    patched = source.replace(old, new, 1)
    e = s.engine("e1a_engine", patched)
    s.setup(e, 5)
    key = lambda r: (int(r["layout"]), r["scenario"])
    selected = {key(r): ast.literal_eval(r["routes"]) for r in read_csv(ROOT/"ablation"/"selected_routes.csv")}
    target = (20290611, "heavy_concentrated")
    plan = selected[target]
    points = e.make_points(target[0], True)
    routes = tuple(tuple(e.patrol([points[i] for i in seq]) for seq in rr) for rr in plan)
    assert sorted(i for rr in plan for seq in rr for i in seq) == list(range(100))
    _, inspected, _, flights = e.simulate(points, routes, {}, "no_reflight")
    baseline = e.Baseline(inspected)
    baseline.flight_total = sum(x[1] for x in flights)
    e0 = {(int(r["layout"]), r["scenario"], int(r["seed"])): r for r in read_csv(ROOT/"original_components.csv") if r["arm"] == "clcs"}
    rows = []
    for seed in range(992100, 992110):
        cases = e.make_cases(points, seed, 1.6)
        e.DECISION_TIMES = []
        result = e.simulate(points, routes, cases, "cfa_prediction", baseline)[0]
        assert result["tasks"] == result["verified"] == len(cases)
        oldrow = e0[(target[0], target[1], seed)]
        rows.append({"layout": target[0], "scenario": target[1], "seed": seed,
                     "E0_C": float(oldrow["C"]), "E0_F": float(oldrow["F"]),
                     "E1a_C": result["closure_min"], "E1a_F": result["flight_min"],
                     "E1a_score": result["flight_min"] + 8*result["closure_min"],
                     "tasks": len(cases), "cross": result["cross"], "relocations": result["stay"]})
    write_csv(OUT/"runs.csv", rows)
    mean = {"n": len(rows), "E0_C": statistics.mean(r["E0_C"] for r in rows), "E0_F": statistics.mean(r["E0_F"] for r in rows),
            "E1a_C": statistics.mean(r["E1a_C"] for r in rows), "E1a_F": statistics.mean(r["E1a_F"] for r in rows),
            "E1a_score": statistics.mean(r["E1a_score"] for r in rows), "cross": statistics.mean(r["cross"] for r in rows),
            "relocations": statistics.mean(r["relocations"] for r in rows)}
    mean["delta_C_E1a_minus_E0"] = mean["E1a_C"] - mean["E0_C"]
    mean["delta_F_E1a_minus_E0"] = mean["E1a_F"] - mean["E0_F"]
    mean["delta_score_E1a_minus_E0"] = mean["E1a_F"] + 8*mean["E1a_C"] - (mean["E0_F"] + 8*mean["E0_C"])
    write_csv(OUT/"summary.csv", [mean])
    write_csv(OUT/"paired_differences.csv", [{"seed":r["seed"], "delta_C":r["E1a_C"]-r["E0_C"], "delta_F":r["E1a_F"]-r["E0_F"], "delta_score":r["E1a_score"]-(r["E0_F"]+8*r["E0_C"])} for r in rows])
    manifest = {"experiment":"E1a risk weighted initial protection", "layout":20290611, "scenario":"heavy_concentrated", "seeds":list(range(992100,992110)), "routes":"experiments/ablation/selected_routes.csv", "planning":"unchanged; no replanning", "changed":"CFA delay term uses p_i / p_bar with p_bar=0.13", "risk_probabilities":{"high":0.30,"medium":0.15,"low":0.05}, "e0_source":"experiments/original_components.csv clcs rows", "source_sha256":hashlib.sha256(source.encode()).hexdigest(), "python":sys.version, "platform":platform.platform(), "generated_at":time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (OUT/"manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT/"README.md").write_text("# E1a 风险加权初检保护\n\n仅运行 20290611 / heavy_concentrated 的 10 次测试。E0 采用原始 components.csv 中对应 CLCS 记录；E1a 沿用同一初巡方案、随机种子和异常案例，仅将 CFA 延误项按 `p_i / 0.13` 加权。论文未修改。\n", encoding="utf-8")
    print(json.dumps(mean, ensure_ascii=False, indent=2))

if __name__ == "__main__": main()
