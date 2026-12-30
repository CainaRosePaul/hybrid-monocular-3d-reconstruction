"""Local workflow and automatic scale from a stationary ArUco marker."""
from pathlib import Path
import argparse
import subprocess
import sys
import json
import cv2
import numpy as np
from fusion import camera,load,build
from reconstruct import prepare

dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)


def marker_scale(observations,K,D,side):
    if len(observations)<2 or not np.isfinite(side) or side<=0:
        raise ValueError('Show marker 0 in at least two registered views and supply its side in metres')
    rows = []
    for pose,corners in observations:
        P = np.linalg.inv(pose)[:3]
        uv = cv2.undistortPoints(np.asarray(corners,float).reshape(4,1,2),K,D).reshape(4,2)
        rows.extend(uv[:,:,None]*P[2]-P[:2])
    _,_,v = np.linalg.svd(np.asarray(rows).reshape(len(observations),4,2,4).transpose(1,0,2,3).reshape(4,-1,4))
    points = v[:,-1,:3]/v[:,-1,3:]
    for pose,corners in observations:
        local = (points-pose[:3,3])@pose[:3,:3]
        projected = cv2.projectPoints(local,np.zeros(3),np.zeros(3),K,D)[0].reshape(4,2)
        if np.any(local[:,2]<=0) or np.max(np.linalg.norm(projected-np.asarray(corners).reshape(4,2),axis=1))>4:
            raise ValueError('Marker reprojection failed. Check camera motion and marker visibility.')
    edges = np.linalg.norm(points-np.roll(points,1,axis=0),axis=1)
    if not np.isfinite(edges).all() or edges.min()<1e-8 or edges.max()/edges.min()>1.15:
        raise ValueError('Unreliable marker geometry')
    return side/np.median(edges)


def detect(root,poses,side):
    detector = cv2.aruco.ArucoDetector(dictionary)
    observations = []
    for name,p in poses.items():
        corners,ids,_ = detector.detectMarkers(cv2.imread(str(root/'frames'/name),0))
        if ids is not None and 0 in ids:
            observations.append((p,corners[ids.ravel().tolist().index(0)]))
    return marker_scale(observations,*camera(root/'sfm'),side)


def execute(root,source,count,mode,reference,length):
    def run(python,*args):
        subprocess.run([python,'reconstruct.py',*args],check=True)
    root.mkdir(parents=True,exist_ok=False)
    if mode=='orbit':
        if reference!='none':
            raise ValueError('Orbit uses supplied calibration. Set scale source to none.')
        from orbit import build as build_orbit
        print('Carving calibrated silhouettes and sampling colour',flush=True)
        build_orbit(source,root/'result')
        return
    print('Preparing frames',flush=True)
    prepare(source,root/'frames',count)
    if source.is_dir() and (source/'subject.json').is_file():
        spec = json.loads((source/'subject.json').read_text(encoding='utf-8-sig'))
        files = sorted(p for p in source.iterdir() if p.suffix.lower() in {'.png','.jpg','.jpeg'})
        chosen = np.linspace(0,len(files)-1,min(count,len(files)),dtype=int)
        for i,k in enumerate(chosen):
            if files[k].name==spec['frame']:
                spec['frame'] = f'{i:04}.png'
                ratio = min(1,1200/max(cv2.imread(str(files[k]),0).shape))
                spec['outline'] = np.rint(np.asarray(spec['outline'])*ratio).astype(int).tolist()
                (root/'frames/subject.json').write_text(json.dumps(spec))
                break
    if mode!='learned':
        print('Estimating COLMAP poses',flush=True)
        run(sys.executable,'sfm',root/'frames',root/'sfm')
    if mode in ('dense','hybrid'):
        print('Matching stereo pairs',flush=True)
        try:
            build(root,'dense')
        except ValueError as exc:
            if mode!='hybrid':
                raise
            print('Using sparse reference:',exc,flush=True)
    if mode in ('hybrid','learned'):
        print('Running DUSt3R on CPU',flush=True)
        run(Path('.learn/Scripts/python.exe'),'dust3r',root/'frames',root/'learned')
    if mode=='hybrid':
        print('Aligning and fusing clouds',flush=True)
        build(root,'hybrid')
    options = []
    if reference!='none':
        if not np.isfinite(length) or length<=0:
            raise ValueError('Supply a positive length in metres')
        poses = load(root/mode)[2]
        names = sorted(p.name for p in (root/'frames').glob('*.png'))
        a,b = names[0],names[-1]
        if reference=='marker':
            if mode=='learned':
                raise ValueError('Marker scaling requires COLMAP')
            s = detect(root,poses,length)
            a,b = sorted(poses)[0],sorted(poses)[-1]
            length = s*np.linalg.norm(poses[a][:3,3]-poses[b][:3,3])
        if a not in poses or b not in poses:
            raise ValueError('Both endpoint cameras must register')
        options = ['--baseline',a,b,str(length)]
    run(sys.executable,'evaluate',root/mode,root/'result',*options)
    if mode in ('dense','hybrid'):
        from surface import export
        print('Reconstructing textured surface',flush=True)
        try:
            export(root)
        except ValueError as exc:
            print('Point cloud only:',exc,flush=True)
    print('Saved',root/'result',flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('root',type=Path)
    p.add_argument('--count',type=int,default=8)
    p.add_argument('--mode',choices=['sfm','dense','learned','hybrid','orbit'],default='hybrid')
    p.add_argument('--reference',choices=['none','baseline','marker'],default='none')
    p.add_argument('--length',type=float,default=0)
    execute(**vars(p.parse_args()))
