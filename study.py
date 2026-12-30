"""Run controlled perturbations on a fixed subset of the TUM clip."""
import json
from pathlib import Path
import subprocess
import sys
import cv2
import numpy as np


def run(folder,method,python):
    out = folder/method
    if (out/'stats.json').exists():
        return
    with (folder/(method+'.log')).open('w') as log:
        proc = subprocess.run([python,'reconstruct.py','dust3r' if method=='learned' else method,
                               folder/'frames',out],stdout=log,stderr=subprocess.STDOUT)
    print(folder,method,proc.returncode,flush=True)


def cases():
    parent = Path('runs/desk8')
    records = json.loads((parent/'records.json').read_text())
    for effect in ('clean','blur','glare'):
        folder = Path('runs/study')/effect
        frames = folder/'frames'
        frames.mkdir(exist_ok=True,parents=True)
        selected = {}
        for j,i in enumerate((0,2,5,7)):
            src,name = f'{i:04}.png',f'{j:04}.png'
            im = cv2.imread(str(parent/'frames'/src))
            if effect=='blur':
                im = cv2.GaussianBlur(im,(0,0),3)
            if effect=='glare':
                y,x = np.indices(im.shape[:2])
                glow = 320*np.exp(-((x-180-80*j)**2+(y-210)**2)/(2*75**2))
                im = np.clip(im+glow[:,:,None],0,255).astype('uint8')
            assert cv2.imwrite(str(frames/name),im)
            selected[name] = records[src]
        (folder/'records.json').write_text(json.dumps(selected))
        yield folder


if __name__=='__main__':
    for folder in cases():
        run(folder,'sfm',sys.executable)
        run(folder,'learned',str(Path('.learn/Scripts/python.exe')))
