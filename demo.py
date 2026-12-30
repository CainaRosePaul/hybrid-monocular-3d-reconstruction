"""Synthetic textured landmarks viewed by a translating pinhole camera."""
from pathlib import Path
import cv2
import numpy as np

folder = Path('demo/input')
folder.mkdir(parents=True,exist_ok=True)
rng = np.random.default_rng(42)
points = rng.uniform([-2,-1.5,3],[2,1.5,7],(350,3))
tiles = rng.integers(0,256,(len(points),10,10),dtype=np.uint8)
for i in range(8):
    im = np.full((600,800),100,np.uint8)
    for (x,y,z),tile in zip(points,tiles):
        u,v = round(400+960*(x-.12*(i-3.5))/z),round(300+960*y/z)
        if 16<u<784 and 16<v<584:
            im[v-16:v+16,u-16:u+16] = cv2.resize(tile,(32,32))
    cv2.imwrite(str(folder/f'{i:04}.png'),im)
