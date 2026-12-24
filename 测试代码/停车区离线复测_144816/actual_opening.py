"""最新四相机开场实图。后续使用按新位姿生成的可见目标，不能回放旧路线照片代替新视角。"""
import json
from closed_loop import run, CARS, CONES, HERE

if __name__ == "__main__":
    # 位置取自 445～458 帧锥桶地面投影的近似值，不表示平台真值。
    grid = [(25.9, 25.5)]
    cases = [run("实拍首帧和六车", CARS, actual_first=True),
             run("实拍首帧和网格内锥桶", CARS, grid, camera=True, actual_first=True),
             run("实拍首帧和网格内锥桶再加三锥", CARS, grid+CONES, camera=True, actual_first=True)]
    for r in cases:
        print(r["case"], r["completed"], r["initial_m"], r["travel_m"], r["sighted_cars"],
              r["confirmed_cones"], r["min_gap"], r["peak_ms"])
    (HERE/"opening_results.json").write_text(json.dumps(cases,ensure_ascii=False,allow_nan=False,indent=2),encoding="utf8")

