"""把已有不带贴图的 GLB 三角面投到新视角，扩展路障训练数据。仅支持本项目静态材质模型。"""
import json
import struct
import math

import cv2
import numpy as np

from corpus import SPRITES


def triangles(kind):
    path=next((SPRITES.parent/"02_路障与隔离设施").glob(f"{kind:02}*.glb"))
    binary=path.read_bytes()
    length=struct.unpack_from("<I",binary,12)[0]
    meta=json.loads(binary[20:20+length])
    start=20+length+8

    def attr(n):
        entry=meta["accessors"][n]
        view=meta["bufferViews"][entry["bufferView"]]
        if "byteStride" in view:
            raise ValueError("不支持交错存储")
        shape=3 if entry["type"]=="VEC3" else 1
        dtype={5126:"<f4",5125:"<u4",5123:"<u2"}[entry["componentType"]]
        offset=start+view.get("byteOffset",0)+entry.get("byteOffset",0)
        return np.frombuffer(binary,dtype=dtype,count=entry["count"]*shape,offset=offset).reshape(-1,shape)

    vertices,normals,colors=[],[],[]
    for node in meta["nodes"]:
        if set(node)-{"name","mesh"}:
            raise ValueError("仅支持变换已烘焙的静态物体")
        for section in meta["meshes"][node["mesh"]]["primitives"]:
            idx=attr(section["indices"]).reshape(-1,3)
            xyz=attr(section["attributes"]["POSITION"])[idx]
            n=attr(section["attributes"]["NORMAL"])[idx].mean(axis=1)
            material=meta["materials"][section["material"]]["pbrMetallicRoughness"]
            base=np.asarray(material["baseColorFactor"][:3])[::-1]**(1/2.2)
            vertices.append(xyz)
            normals.append(n)
            colors.append(np.tile(base,(len(n),1)))
    return np.vstack(vertices),np.vstack(normals),np.vstack(colors)


def render(mesh,yaw,elevation):
    points,normals,colors=mesh
    cy,sy=math.cos(math.radians(yaw)),math.sin(math.radians(yaw))
    ce,se=math.cos(math.radians(elevation)),math.sin(math.radians(elevation))
    basis=np.array([[cy,0,-sy],[-se*sy,ce,-se*cy],[ce*sy,se,ce*cy]])
    camera=points@basis.T
    depth=camera[:,:,2]
    xy=camera[:,:,:2]*[1,-1]
    xy-=xy.min(axis=(0,1))
    xy*=430/max(1e-6,xy.max())
    w,h=np.ceil(xy.max(axis=(0,1))).astype(int)+1
    rgba=np.zeros((h,w,4),np.uint8)
    intensity=.65+.50*np.maximum(0,(normals@basis.T)@[-.35,.55,.74])
    shades=np.clip(255*colors*intensity[:,None],0,255).astype(int)
    pixels=np.rint(xy).astype(np.int32)
    for j in np.argsort(depth.mean(axis=1)):
        cv2.fillConvexPoly(rgba,pixels[j],(*shades[j].tolist(),255))
    return rgba


def varied_views():
    result={}
    for k in (1,2,4):
        mesh=triangles(k)
        result[k]=[(f"glb{k:02}_{yaw}_{elev}",render(mesh,yaw,elev))
                   for yaw in (12,38,49,54,66,71,76,82,126,142) for elev in (5,12,20)]
    return result
