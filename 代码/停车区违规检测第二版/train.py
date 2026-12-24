"""在训练环境运行。输入为 dataset/data.yaml 和本地预训练权重。"""
import argparse
import hashlib
import shutil

from corpus import ART, DATA, SEED, WEIGHTS, configure, dump

EPOCHS = 14
BATCH = 16
SIZE = 448


def export(weights):
    from ultralytics import YOLO
    import onnx
    model=YOLO(str(weights))
    path=model.export(format="onnx",imgsz=(SIZE//2,SIZE),opset=17,device="cpu",dynamic=True,
                      batch=1,simplify=False,half=False,nms=False)
    onnx.checker.check_model(str(path))
    dest=WEIGHTS/"parking.onnx"
    shutil.copyfile(path,dest)
    shutil.copyfile(weights,WEIGHTS/"parking.pt")
    dump(WEIGHTS/"model.json",dict(model="YOLO11n-seg", classes=model.names,
         input_rgb=[SIZE//2,SIZE],top_crop_fraction=1/3,
         sha256=hashlib.sha256(dest.read_bytes()).hexdigest(), source=weights.parent.parent.name))
    print("ONNX",dest,flush=True)


def main():
    configure()
    import torch
    from ultralytics import YOLO, settings
    p=argparse.ArgumentParser()
    p.add_argument("--export-only",action="store_true")
    p.add_argument("--refine",action="store_true",help="从第一阶段最佳模型继续训练难例")
    p.add_argument("--name",default="instance_v2")
    p.add_argument("--epochs",type=int,default=EPOCHS)
    p.add_argument("--batch",type=int,default=BATCH)
    args=p.parse_args()
    if args.refine and args.name=="instance_v2":
        args.name="instance_refined"
    settings.update({"sync":False, "wandb":False,"comet":False,"mlflow":False,"clearml":False})
    out=ART / args.name
    if not args.export_only:
        start=WEIGHTS/"yolo11n-seg.pt"
        if args.refine:
            start=ART/"instance_v2"/"weights"/"best.pt"
        elif hashlib.sha256(start.read_bytes()).hexdigest()!="55ed65c56c91713d23e8402371c6c49a6fd84f257f7dce452e8d70e41dcbe152":
            raise ValueError("请检查预训练权重来源")
        if not torch.cuda.is_available():
            raise RuntimeError("此配置面向 CUDA GPU，请检查训练环境与显卡")
        model=YOLO(str(start))
        torch.set_num_threads(3)
        model.train(data=str(DATA/("refine.yaml" if args.refine else "data.yaml")),project=str(ART),name=args.name,exist_ok=True,
                    epochs=args.epochs,imgsz=SIZE,batch=args.batch,device=0,workers=0,cache="ram",
                    seed=SEED,optimizer="AdamW",lr0=.00048 if args.refine else .0015,lrf=.08,cos_lr=True,warmup_epochs=1.2,
                    deterministic=True,amp=True,plots=False,verbose=False,save=True,patience=6,
                    mosaic=.10 if args.refine else .25,close_mosaic=3,translate=.06,scale=.23,hsv_h=.012,hsv_s=.28,
                    hsv_v=.23,flipud=0,fliplr=.5,mask_ratio=4 if args.refine else 2,freeze=5)
        out=model.trainer.save_dir
    export(out/"weights"/"best.pt")


if __name__=="__main__":
    main()
