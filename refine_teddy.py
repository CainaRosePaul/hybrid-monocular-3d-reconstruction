"""Refine the TUM teddy hull with four depth maps and audit two held-out depth maps."""
from pathlib import Path
import json
import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation,Slerp
from scipy import ndimage as ndi
import orbit

folder=Path('datasets/Teddy-Orbit')
cache=Path('runs/depth-check')
out=Path('runs/orbit/teddy-depth')
_,origin,width,views,basis=orbit.inputs(folder)
gt=np.loadtxt('runs/teddy/groundtruth.txt')
rot=Slerp(gt[:,0],Rotation.from_quat(gt[:,4:]))
maps={}
for view in views:
    name,img,mask,K,R,C,D=view
    t=float((cache/Path(name).with_suffix('.txt')).read_text())
    center=np.array([np.interp(t,gt[:,0],col) for col in gt[:,1:4].T])
    depth=cv2.imread(str(cache/name),cv2.IMREAD_UNCHANGED)/5000.
    # Only use interior pixels to reduce background contamination.
    mask=cv2.erode(mask,np.ones((23,23),np.uint8))
    depth[(mask==0)|(depth<.4)|(depth>2.3)]=0
    maps[name]=((name,img,mask,K,rot(t).as_matrix().T,center,D),depth)

test=['1150.png','0010.png']
def refine(inside,low,step):
    ijk=np.argwhere(inside)
    x=low+ijk*step
    cut=np.zeros(len(x),bool)
    for name,(cam,dep) in maps.items():
        if name in test:
            continue
        u,v,z,ok=orbit.project(x,cam)
        # Reject isolated depth spikes and leave a voxel of tolerance.
        smooth=cv2.medianBlur(dep.astype('f'),5)
        d=smooth[v,u]
        cut |= ok & (d>0)&(d-z>step)&(d-z<.22)
    inside[tuple(ijk[cut].T)]=False
    return ndi.binary_closing(inside,iterations=2)


def samples(name):
    (_,_,_,K,R,C,D),dep=maps[name]
    v,u=np.nonzero(dep)
    rays=cv2.undistortPoints(np.column_stack([u,v]).astype(float),K,D).reshape(-1,2)
    return (np.c_[rays,np.ones(len(v))]*dep[v,u,None])@R+C


def score(x):
    tree=cKDTree(x)
    distances={k:tree.query(samples(k))[0]*1000 for k in test}
    distances['pooled']=np.concatenate(list(distances.values()))
    return {k:dict(samples=len(d),median_mm=float(np.median(d)),mean_mm=float(d.mean()),
                   p90_mm=float(np.percentile(d,90)),within_20mm=float(np.mean(d<=20))) for k,d in distances.items()}

base=orbit.carve(views,origin,width,144)[0]
before=score(base)
print('Original',before,flush=True)
world=orbit.build(folder,out,refine=refine)
report=dict(depth_inputs=sorted(set(maps)-set(test)),held_out_depth=test,original=before,refined=score(world))
print(report,flush=True)
(out/'validation.json').write_text(json.dumps(report,indent=2))
# Direct comparison for vertices visible in the two test cameras only.
residual=np.full(len(world),np.inf)
for name in test:
    cam,dep=maps[name]
    u,v,z,ok=orbit.project(world,cam)
    zbuffer=np.full(dep.shape,np.inf,np.float32)
    np.minimum.at(zbuffer,(v[ok],u[ok]),z[ok])
    valid=ok & (dep[v,u]>0) & (z<=cv2.erode(zbuffer,np.ones((5,5),np.uint8))[v,u]+.015)
    residual[valid]=np.minimum(residual[valid],abs(dep[v[valid],u[valid]]-z[valid]))
with np.load(out/'mesh.npz') as mesh:
    payload=dict(mesh)
np.savez_compressed(out/'mesh.npz',**payload,check=np.where(np.isfinite(residual),np.where(residual<=.02,1,2),0).astype('uint8'))
orbit.viewer(folder,out)
