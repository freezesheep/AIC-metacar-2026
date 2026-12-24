"""21 米视野，先走第一段，途中通过相机发现回程通道上的连续锥桶。"""
import json
from closed_loop import synthetic_scene, run, HERE

if __name__=="__main__":
    regions=synthetic_scene()[0].vla_extension.model_dump(mode="json")["regions"]
    cases=[]
    for cones in [[(39.,25.9)],[(26.,25.9),(31.,25.9),(39.,25.9)]]:
        row=run(f"行驶中发现{len(cones)}个锥桶",[(12.22,.52),(9.17,11.18)],cones,21.,True,
                periodic=True,regions=regions)
        assert row["confirmed_cones"]==len(cones)
        assert row["completed"] and row["park_clear"] and row["margin_ok"]
        switch,=row["reroutes"]
        assert switch["at_m"]<switch["branch_m"]<switch["blocked_m"]
        row["regions"]=regions
        cases.append(row)
        print(row["case"], row["min_gap"], switch)
    (HERE/"branch_results.json").write_text(json.dumps(cases,ensure_ascii=False,indent=2),encoding="utf8")

