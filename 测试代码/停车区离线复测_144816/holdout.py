"""独立布局。四种尺寸，旋转平移，6 辆换位静止车，以及 2～5 个随机锥桶。"""
import json
import math
import numpy as np
from plan_cases import read, evaluate, HERE

def run():
    rng = np.random.default_rng(382065)
    results = []
    for i in range(32):
        sample = read("samples/00000.json")
        regions = read("static.json")["vla_extension"]["regions"]
        w, h = [(40.,40.), (35.,32.), (45.,36.), (32.,43.)][i%4]
        r = regions[1]
        r.update(length=w, width=h, pos_y=6.1+h*.5)
        angle = float(rng.uniform(-math.pi, math.pi))
        shift = rng.uniform(-90., 90., 2)
        c, s = math.cos(angle), math.sin(angle)
        def transform(x, y):
            return tuple((shift+[c*x-s*y,s*x+c*y]).tolist())
        for obj in regions+[sample["pose_gnss"]]:
            x,y = transform(obj["pos_x"],obj["pos_y"])
            obj.update(pos_x=x,pos_y=y,ori_z=obj["ori_z"]-math.degrees(angle))
        cars = [(float(rng.uniform(13.,22.)),0.),(float(rng.uniform(30.,39.)),0.)]
        cones = []
        for _ in range(500):
            if len(cars)<6:
                car = tuple(rng.uniform([29.-w*.5,9.],[23.4+w*.5,h+3.]))
                if min(math.dist(car,p) for p in cars)>6.:
                    cars.append(car)
            elif len(cones)<2+(i//4)%4:
                cone = tuple(rng.uniform([6.,-7.],[47.,h+9.]))
                if min(math.dist(cone,p) for p in cars)>3.5 and all(math.dist(cone,q)>.9 for q in cones):
                    cones.append(cone)
            else:
                break
        assert len(cars)==6 and len(cones)==2+(i//4)%4
        cars = [transform(*p) for p in cars]
        cones = [transform(*p) for p in cones]
        info = evaluate(regions,sample,cars,cones)
        results.append(dict(name=i+1,regions=regions,start=sample["pose_gnss"],cars=cars,cones=cones,result=info))
        print(i+1,info.get("views_near"),info.get("length_m"),info.get("near_fraction"),info.get("error"),flush=True)
    (HERE/"holdout_results.json").write_text(json.dumps(results,ensure_ascii=False,allow_nan=False),encoding="utf8")

if __name__=="__main__":
    run()
