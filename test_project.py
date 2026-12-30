import unittest
from pathlib import Path
import tempfile
import numpy as np
import cv2
from scipy.spatial.transform import Rotation
from workflow import marker_scale,dictionary
from fusion import align,reduce_cloud,ply
from reconstruct import evaluate,prepare


class Geometry(unittest.TestCase):
    def test_alignment(self):
        R = Rotation.from_rotvec([.2,.3,.4]).as_matrix()
        a,b = {},{}
        for i in range(5):
            p = np.eye(4)
            p[:3,3] = [i,.2*i*i,0]
            a[i] = p
            q = np.eye(4)
            q[:3,:3] = R
            q[:3,3] = 3*R@p[:3,3]+2
            b[i] = q
        scale,r,t,error = align(a,b)
        self.assertAlmostEqual(scale,3)
        np.testing.assert_allclose(r,R)
        np.testing.assert_allclose(t,2)
        self.assertLess(error,1e-8)

    def test_degenerate(self):
        with self.assertRaises(ValueError):
            align(dict.fromkeys(range(4),np.eye(4)),dict.fromkeys(range(4),np.eye(4)))

    def test_marker_detection_and_scale(self):
        tag = cv2.aruco.generateImageMarker(dictionary,0,100)
        observations = []
        for i in range(3):
            frame = np.full((480,640),255,np.uint8)
            frame[190:290,270-i*50:370-i*50] = tag
            corners,ids,_ = cv2.aruco.ArucoDetector(dictionary).detectMarkers(frame)
            self.assertEqual(ids.item(),0)
            p = np.eye(4)
            p[0,3] = i*.25
            observations.append((p,corners[0]))
        K = np.array([[500.,0,320],[0,500,240],[0,0,1]])
        self.assertAlmostEqual(marker_scale(observations,K,np.zeros(5),.099),.2,places=5)
        with self.assertRaises(ValueError):
            marker_scale(observations[:1],K,np.zeros(5),.099)

    def test_metrics(self):
        m = evaluate([[0,0,0]],[[0,0,0],[1,0,0]],.05)
        self.assertAlmostEqual(m['f1'],2/3)
        self.assertEqual(m['completeness'],.5)

    def test_voxels_and_export(self):
        x = np.array([[0,0,0],[.04,0,0],[1,0,0]])
        y,c = reduce_cloud(x,np.zeros_like(x),.1)
        self.assertEqual(len(y),2)
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp)/'out.ply'
            ply(f,y,c)
            self.assertEqual(len(f.read_bytes().split(b'end_header\n')[1]),30)

    def test_prepare(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for i in range(7):
                cv2.imwrite(str(folder/f'{i}.png'),np.full((30,40),i,np.uint8))
            prepare(folder,folder/'frames',3)
            self.assertEqual([cv2.imread(str(p),0)[0,0] for p in sorted((folder/'frames').glob('*.png'))],[0,3,6])


if __name__=='__main__':
    unittest.main()
