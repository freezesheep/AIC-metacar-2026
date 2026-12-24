"""抽取训练轮视野中的远处色块。编号只用于离线标注。"""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from corpus import ART, DATA, RUNS, read, dump, image, save_img


def pick(row):
    im=image(RUNS/row["image"])
    hsv=cv2.cvtColor(im[246:266],cv2.COLOR_BGR2HSV)
    if cv2.countNonZero(cv2.inRange(hsv,(19,75,130),(36,255,255)))<100:
        return None
    hot=cv2.inRange(hsv,(4,95,80),(16,255,255))
    count=cv2.boxFilter((hot>0).astype(np.float32),-1,(9,9),normalize=False)
    red=cv2.inRange(hsv,(145,85,35),(179,255,255))
    score=count-cv2.boxFilter((red>0).astype(np.float32),-1,(15,13),normalize=False)
    score[count>47]=0
    score[15:]=0
    _,v,_,(x,y)=cv2.minMaxLoc(score)
    if v<3 or x<6 or x>634:
        return None
    y+=246
    return [row["image"],x,y]


def mine():
    cv2.setNumThreads(1)
    read_cones=read(DATA/"cone_reviews.json")
    rows=[r for r in read(DATA/"inventory.json") if r["split"]=="train" and
          r["image"].startswith(("20261222_133513","20261222_140413","20261222_141749")) and
          r["image"] not in read_cones]
    with ThreadPoolExecutor(6) as pool:
        picks=[p for p in pool.map(pick,rows) if p]
    dump(DATA/"distant_candidates.json",picks)
    print(len(picks))
    for k in range(0,len(picks),100):
        board=np.zeros((800,1000,3),np.uint8)
        for i,(name,x,y) in enumerate(picks[k:k+100]):
            im=image(RUNS/name)
            u=max(0,min(590,x-25))
            tile=cv2.resize(im[y-20:y+20,u:u+50],(100,80),interpolation=cv2.INTER_NEAREST)
            cv2.putText(tile,str(k+i),(2,16),0,.47,(30,30,30),2)
            cv2.putText(tile,str(k+i),(2,16),0,.47,(250,250,250),1)
            a,b=i//10*80,i%10*100
            board[a:a+80,b:b+100]=tile
        save_img(ART/f"distant_{k}.jpg",board)


if __name__=="__main__":
    mine()
