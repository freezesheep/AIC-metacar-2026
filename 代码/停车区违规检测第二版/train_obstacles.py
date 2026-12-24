"""路障专项模型，独立保存。保留第二版原车辆实例分割权重。"""
import argparse
import hashlib
import shutil

from corpus import ART, SEED, WEIGHTS, configure, dump
from obstacle_data import STORE, CLASSES


def main():
    configure()
    import torch
    import onnx
    from ultralytics import YOLO, settings
    settings.update({"sync":False,"wandb":False,"comet":False,"mlflow":False,"clearml":False})
    parser=argparse.ArgumentParser()
    parser.add_argument("--export-only",action="store_true")
    parser.add_argument("--angles",action="store_true",help="基于初次模型继续训练斜视样本")
    parser.add_argument("--contrast",action="store_true",help="在斜视模型上增加车辆与路障对照训练")
    parser.add_argument("--epochs",type=int,default=16)
    parser.add_argument("--batch",type=int,default=24)
    options=parser.parse_args()
    out=ART/("road_objects_angles" if options.angles else "road_objects")
    if options.contrast:
        out=ART/"road_objects_contrast"
    if not options.export_only:
        initial=WEIGHTS/"yolo11n.pt"
        if hashlib.sha256(initial.read_bytes()).hexdigest()!="0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1":
            raise RuntimeError("初始化权重校验未通过")
        torch.set_num_threads(3)
        weights=ART/"road_objects"/"weights"/"best.pt" if options.angles else initial
        config="angles.yaml" if options.angles else "data.yaml"
        if options.contrast:
            weights=ART/"road_objects_angles"/"weights"/"best.pt"
            config="contrast.yaml"
        net=YOLO(str(weights))
        net.train(data=str(STORE/config),project=str(ART),name=out.name,exist_ok=True,
                  imgsz=384,epochs=options.epochs,batch=options.batch,device=0,workers=0,cache="ram",
                  seed=SEED,optimizer="AdamW",lr0=.0005 if options.contrast else .0006 if options.angles else .0018,lrf=.10,warmup_epochs=1.3,cos_lr=True,
                  amp=True,plots=False,verbose=False,deterministic=True,save=True,patience=7,
                  mosaic=.25,close_mosaic=4,translate=.08,scale=.27,degrees=2.5,
                  hsv_h=.012,hsv_s=.28,hsv_v=.24,flipud=0,fliplr=.5,freeze=3)
    best=out/"weights"/"best.pt"
    model=YOLO(str(best))
    assert tuple(model.names.values())==CLASSES
    path=model.export(format="onnx",imgsz=(256,640),batch=1,dynamic=True,simplify=False,opset=17,
                      device="cpu",half=False,nms=False)
    onnx.checker.check_model(path)
    dest=WEIGHTS/"obstacles.onnx"
    shutil.copyfile(path,dest)
    shutil.copyfile(best,WEIGHTS/"obstacles.pt")
    dump(WEIGHTS/"obstacles.json",dict(model="YOLO11n",classes=CLASSES,sha256=hashlib.sha256(dest.read_bytes()).hexdigest()))


if __name__=="__main__":
    main()
