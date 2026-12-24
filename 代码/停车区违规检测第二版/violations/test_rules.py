"""仅用本地人工几何场景验证规则，不连接 SDK。"""
import json
import math
import unittest

import cv2
import numpy as np

from .rules import Rules
from .geometry.body import axes, vertices, _fit


def zone(x=0.,y=0.,kind=0,length=6.,width=2.8,yaw=0.):
    return dict(type=kind,pos_x=x,pos_y=y,length=length,width=width,ori_z=-math.degrees(yaw))


def car(x=0.,y=0.,yaw=0.,sigma=0.):
    return dict(center=[x,y],mark="A",length_m=4.,width_m=2.,yaw_rad=yaw,sigma_m=sigma)


def frame(t,x):
    return dict(scene_status=dict(used_time=t),main_vehicle=dict(speed=0.),
                pose_gnss=dict(pos_x=x,pos_y=0.,ori_z=0.))


class TestRules(unittest.TestCase):
    def test_single_slot_and_boundary(self):
        rules=Rules([zone()])
        self.assertIs(rules.classify(car())["violation"],False)
        self.assertIs(rules.classify(car(y=.38))["violation"],True)
        self.assertEqual(rules.classify(car(y=.38))["reason"],"压线停车")
        self.assertIsNone(rules.classify(car(y=.38,sigma=.09))["violation"])
        self.assertEqual(rules.classify(car(x=1.5))["reason"],"越界停车")
        self.assertIsNone(rules.classify(car(x=40.))["violation"])

    def test_rotated_pair(self):
        for yaw in (.76,-1.9,math.pi):
            mid=np.array([-43.,14.])
            shift=axes(yaw)[1]*1.4
            rules=Rules([zone(*(mid+shift),yaw=yaw),zone(*(mid-shift),yaw=yaw)])
            self.assertEqual(rules.classify(car(*mid,yaw=yaw))["reason"],"跨车位停车")
            self.assertIs(rules.classify(car(*(mid+shift),yaw=yaw))["violation"],False)
            self.assertIs(rules.classify(car(*(mid-shift),yaw=yaw+.68))["violation"],True)

    def test_restricted_and_ambiguous(self):
        rules=Rules([zone(kind=1,length=8.,width=8.)])
        self.assertIs(rules.classify(dict(center=[0.,0.]))["violation"],True)
        self.assertIsNone(rules.classify(dict(center=[0.,0.],motion="moving"))["violation"])
        self.assertIsNone(rules.classify(dict(center=[3.95,0.],sigma_m=.25))["violation"])
        self.assertIs(rules.classify(car(x=5.4,sigma=.1))["violation"],True)
        self.assertIsNone(rules.classify(car(x=5.95,sigma=.1))["violation"])
        result=rules.classify(dict(center=[5.,1.],polygon=vertices([5.,1.],4.,2.,.3).tolist()))
        self.assertIs(result["violation"],True)
        json.dumps(result,allow_nan=False)

    def test_large_area_is_not_a_slot(self):
        rules=Rules([zone(length=30.,width=6.)])
        self.assertIsNone(rules.classify(car())["violation"])
        self.assertIsNone(rules.classify(dict(center=[0.,0.]))["violation"])
        self.assertIs(rules.classify(car(y=2.4))["violation"],True)
        self.assertIsNone(Rules([zone(kind=2)]).classify(car())["violation"])
        with self.assertRaises(ValueError):
            rules.classify(car(sigma=float("nan")))
        with self.assertRaises(ValueError):
            Rules([zone(length=-2.)])

    def test_white_lines_require_fresh_views_and_closed_ends(self):
        for color,closed,fresh,expected in ((2,True,True,0),(3,True,False,0),
                                            (3,False,True,0),(3,True,True,2)):
            with self.subTest(color=color,closed=closed,fresh=fresh):
                rules=Rules([zone(length=15.,width=6.)])
                for i,x in enumerate((-1.2,-.6,0.,.6,1.2)):
                    grid=np.ones((200,200),np.uint8)
                    def uv(a,b):
                        return (round(100-5*b),round(100-5*(a-x)))
                    for a in (-2.8,0.,2.8):
                        cv2.line(grid,uv(a,-3),uv(a,3),color,1)
                    for b in ((-3,3) if closed else (-3,)):
                        cv2.line(grid,uv(-2.8,b),uv(2.8,b),color,1)
                    rules.update(frame(i,x),dict(fresh_cameras=["0"] if fresh else []),grid)
                self.assertEqual(len(rules.slots),expected)
                if expected:
                    self.assertIs(rules.classify(car(1.4,0.,math.pi/2))["violation"],False)
                    self.assertEqual(rules.classify(car(yaw=math.pi/2))["reason"],"跨车位停车")

    def test_outline_requires_baseline(self):
        center=np.array([-31.,8.])
        poly=vertices(center,4.2,1.82,.628)
        views=[]
        for yaw in np.linspace(-1.4,1.,20):
            pos=center+axes(yaw)[0]*8.
            dirs=poly-pos
            directions=np.unwrap(np.arctan2(dirs[:,1],dirs[:,0]))
            edges=dirs[[directions.argmin(),directions.argmax()]]
            normals=edges[:,::-1]*[-1.,1.]
            normals/=np.linalg.norm(normals,axis=1,keepdims=True)
            views.append((pos,normals))
        self.assertIsNone(_fit(center,[views[0]]*8))
        fitted=_fit(center+[.15,-.2],views)
        self.assertIsNotNone(fitted)
        np.testing.assert_allclose(fitted[0],poly,atol=.08)


if __name__=="__main__":
    unittest.main()
