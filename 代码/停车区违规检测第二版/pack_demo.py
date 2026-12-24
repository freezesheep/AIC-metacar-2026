"""保留一小段测试片段，脱离旧项目仍可回放。不复制原版的决策与上报。"""
from pathlib import Path
import hashlib
import shutil

from corpus import ROOT, RUNS, SPLITS, read, dump


def pack():
    run=RUNS/SPLITS["test"][0]
    demo=ROOT/"demo"
    for n in range(105,128):
        src=run/"samples"/f"{n:05}.json"
        data=read(src)
        sample={k:data[k] for k in ("scene_status","pose_gnss","images")}
        sample["main_vehicle"]={k:data["main_vehicle"][k] for k in ("id","length","width")}
        sample["sensor"]={"ego_rgb_cams":data["sensor"]["ego_rgb_cams"]}
        for info in sample["images"]:
            f=Path(info["file"])
            dest=(demo/f).resolve()
            if not dest.is_relative_to(demo) or f.suffix!=".png":
                raise ValueError(f)
            dest.parent.mkdir(parents=True,exist_ok=True)
            if hashlib.sha256((run/f).read_bytes()).hexdigest()!=info["sha256"]:
                raise ValueError(f)
            shutil.copyfile(run/f,dest)
        dump(demo/"samples"/src.name,sample)
    dump(demo/"source.json",dict(run=run.name,split="test",first=105,last=127))


if __name__=="__main__":
    pack()
