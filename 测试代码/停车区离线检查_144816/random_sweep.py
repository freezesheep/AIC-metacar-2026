"""对同一批随机布局做局部信息闭环，不给控制器完整的静态图。先运行 plan_cases.py。"""
import json
from closed_loop import HERE, run

if __name__ == "__main__":
    plan = json.loads((HERE/"plan_results.json").read_text(encoding="utf8"))
    outputs = []
    for case in plan["cases"]:
        if not case["name"].startswith("随机"):
            continue
        result = run(case["name"], list(map(tuple, case["cars"])), list(map(tuple, case["cones"])))
        outputs.append(result)
        print(result["case"],result["completed"],result["result"],result["sighted_cars"],
              result["confirmed_cones"],result["min_gap"],result["peak_ms"],flush=True)
    (HERE/"random_results.json").write_text(json.dumps(outputs, ensure_ascii=False, allow_nan=False, indent=2),encoding="utf8")

