"""从训练、验证轮中额外抽取近车和锥桶候选，不查看测试轮。"""
from concurrent.futures import ThreadPoolExecutor
from corpus import ART, DATA, RUNS, read, image, save_img, dump
import cv2
import numpy as np


def inspect(row):
    im = image(RUNS / row["image"])[235:]
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    orange = cv2.inRange(hsv, (5, 115, 110), (17,255,255))
    # 上下橙色条带之间的亮色反光带
    orange[:20] = 0
    _, _, stats, _ = cv2.connectedComponentsWithStats(orange)
    candidates = []
    for x,y,w,h,n in stats[1:]:
        x,y,w,h,n = map(int,(x,y,w,h,n))
        if w<5 or h<2 or n<8 or w>90 or w<h*0.7 or n<w*h*.26:
            continue
        side = max(h*3, min(w, h*5))
        x0, x1 = max(0,x-1), min(640,x+w+1)
        top = max(0, y+h-side)
        stripe = hsv[top:y, x:x+w]
        if stripe.size == 0 or not ((stripe[:,:,1]<100)&(stripe[:,:,2]>175)).any():
            continue
        if not np.any(orange[top:max(top,y-1),x:x+w]):
            continue
        candidates.append([x0,top+235,x1,y+h+236])
    blue = cv2.inRange(hsv, (92,55,15),(132,255,160))
    score = int(cv2.countNonZero(blue[52:]))
    return row["image"], candidates, score


def mine():
    cv2.setNumThreads(1)
    rows = [r for r in read(DATA/"inventory.json") if r["split"]!="test"]
    with ThreadPoolExecutor(max_workers=5) as pool:
        out = list(pool.map(inspect, rows))
    dump(ART/"mined.json", out)
    all_boxes = [(p,box) for p,boxes,_ in out for box in boxes]
    print("候选框",len(all_boxes))
    dump(ART/"candidates.json", all_boxes)
    for offset in range(0,len(all_boxes),100):
        board = np.zeros((10*92,10*112,3),np.uint8)
        for idx, (p,box) in enumerate(all_boxes[offset:offset+100]):
            x,y,r,b=box
            x0=max(0,min(528,(x+r)//2-56))
            y0=max(0,min(388,(y+b)//2-46))
            im=image(RUNS/p)[y0:y0+92,x0:x0+112]
            cv2.putText(im,str(offset+idx),(3,17),0,.51,(0,0,0),3)
            cv2.putText(im,str(offset+idx),(3,17),0,.51,(255,255,255),1)
            cv2.rectangle(im,(x-x0-1,y-y0-1),(r-x0,b-y0),(0,255,0),1)
            v,u=idx//10*92,idx%10*112
            board[v:v+92,u:u+112]=im
        save_img(ART/f"mined_{offset}.jpg",board)


if __name__ == "__main__":
    mine()
