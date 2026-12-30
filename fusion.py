"""CPU stereo, camera-based alignment and geometric fusion."""
import argparse
import json
from pathlib import Path
import time
import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def load(path):
    poses = {k:np.asarray(p) for k,p in json.loads((path/'poses.json').read_text()).items()}
    with np.load(path/'cloud.npz') as data:
        return data['xyz'],data['rgb'],poses


def camera(folder):
    import pycolmap as pc
    model = max((pc.Reconstruction(str(p)) for p in (folder/'sparse').iterdir() if p.is_dir()),
                key=lambda m:m.num_reg_images())
    cam = next(iter(model.cameras.values()))
    if cam.model.name != 'SIMPLE_RADIAL':
        raise ValueError('Expected shared SIMPLE_RADIAL intrinsics')
    return cam.calibration_matrix(),np.array([cam.params[3],0.,0.,0.,0.])


def align(source,target):
    names = sorted(source.keys() & target.keys())
    if len(names)<3:
        raise ValueError('At least three registered cameras are required')
    R = Rotation.from_matrix(np.stack([target[k][:3,:3]@source[k][:3,:3].T for k in names])).mean().as_matrix()
    x,y = [np.array([p[k][:3,3] for k in names]) for p in (source,target)]
    a,b = x-x.mean(0),y-y.mean(0)
    if np.linalg.norm(a)<1e-8 or np.linalg.norm(b)<1e-8:
        raise ValueError('No camera baseline')
    scale = np.linalg.norm(b)/np.linalg.norm(a)
    translation = y.mean(0)-scale*R@x.mean(0)
    residual = np.linalg.norm(scale*a@R.T-b)/np.linalg.norm(b)
    if residual>.45:
        raise ValueError(f'Inconsistent trajectories ({residual:.2f}). Fusion rejected.')
    return scale,R,translation,float(residual)


def stereo(left,right,A,B,K,D):
    h,w = left.shape[:2]
    T = np.linalg.inv(B)@A
    if np.linalg.norm(T[:3,3])<1e-7:
        return
    r1,r2,p1,p2,Q,*_ = cv2.stereoRectify(K,D,K,D,(w,h),T[:3,:3].copy(),T[:3,3:].copy(),
                                      flags=cv2.CALIB_ZERO_DISPARITY,alpha=0)
    vertical = abs(p2[1,3])>abs(p2[0,3])
    if p1[0,0]<=0 or p1[0,0]>4*K[0,0]:
        return
    def rectify(im,r,p):
        u,v = cv2.initUndistortRectifyMap(K,D,r,p,(w,h),cv2.CV_32FC1)
        return cv2.remap(im,u,v,cv2.INTER_LINEAR),(u>=1)&(v>=1)&(u<w-1)&(v<h-1)
    l,ml = rectify(left,r1,p1)
    r,mr = rectify(right,r2,p2)
    n = min(160,16*((h if vertical else w)//48))
    if n<16:
        return
    low = 0 if p2[int(vertical),3]<0 else -n
    match = cv2.StereoSGBM_create(minDisparity=low,numDisparities=n,blockSize=5,
            P1=200,P2=800,disp12MaxDiff=1,uniquenessRatio=12,speckleWindowSize=80,
            speckleRange=2,mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    a,b = [cv2.cvtColor(im,cv2.COLOR_BGR2GRAY) for im in (l,r)]
    if vertical:
        a,b = a.T.copy(),b.T.copy()
    d = match.compute(a,b).astype('float32')/16
    match.setMinDisparity(-low-n+1)
    rev = match.compute(b,a).astype('float32')/16
    if vertical:
        d,rev = d.T,rev.T
    xyz = cv2.reprojectImageTo3D(d,Q)
    y,x = np.indices(d.shape)
    xr,yr = (x,y-np.rint(d).astype(int)) if vertical else (x-np.rint(d).astype(int),y)
    valid = ml & (xr>=0)&(xr<w)&(yr>=0)&(yr<h)&(d>low)&(abs(d)>2)&(xyz[:,:,2]>0)
    ix = yr.clip(0,h-1),xr.clip(0,w-1)
    valid &= mr[ix] & (rev[ix]>-low-n) & (abs(d+rev[ix])<=1)
    valid &= np.isfinite(xyz).all(2)
    return xyz[valid]@r1@A[:3,:3].T+A[:3,3],l[valid][:,::-1]


def reduce_cloud(x,c,size):
    keys = np.floor(x/size).astype(np.int64)
    _,i = np.unique(keys,axis=0,return_index=True)
    return x[i],c[i]


def ply(path,x,c):
    data = np.empty(len(x),dtype=[('xyz','<f4',3),('rgb','u1',3)])
    data['xyz'],data['rgb'] = x,c
    with path.open('wb') as f:
        f.write(('ply\nformat binary_little_endian 1.0\nelement vertex %d\n'%len(x)+
                 'property float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n').encode())
        data.tofile(f)


def save(path,x,c,poses,start,**extra):
    if not len(x) or not np.isfinite(x).all():
        raise ValueError('No valid points')
    path.mkdir()
    stats = dict(method=path.name,units='arbitrary',registered=len(poses),points=len(x),
                 seconds=time.perf_counter()-start,**extra)
    np.savez_compressed(path/'cloud.npz',xyz=x,rgb=c)
    ply(path/'cloud.ply',x,c)
    (path/'poses.json').write_text(json.dumps({k:v.tolist() for k,v in poses.items()}))
    (path/'stats.json').write_text(json.dumps(stats,indent=2))
    print(stats,flush=True)


def build(root,mode):
    start = time.perf_counter()
    sparse,colors,poses = load(root/'sfm')
    names = sorted(poses)
    if len(names)<3:
        raise ValueError('Insufficient registered views')
    origin = np.mean([p[:3,3] for p in poses.values()],axis=0)
    radius = np.median(np.linalg.norm(sparse-origin,axis=1))
    size = radius/300
    if mode=='dense':
        K,D = camera(root/'sfm')
        clouds = []
        for i,j in [(names[k],names[k+gap]) for k in range(len(names)) for gap in (1,2) if k+gap<len(names)]:
            pair = stereo(*[cv2.imread(str(root/'frames'/k)) for k in (i,j)],poses[i],poses[j],K,D)
            if pair is None:
                continue
            x,c = pair
            keep = np.linalg.norm(x-origin,axis=1)<4*radius
            if keep.any():
                clouds.append(reduce_cloud(x[keep],c[keep],size))
        if len(clouds)<2:
            raise ValueError('Need two stereo pairs with overlap')
        accepted = []
        trees = [cKDTree(x) for x,c in clouds]
        for i,(x,c) in enumerate(clouds):
            support = np.zeros(len(x),bool)
            for j in (i-2,i-1,i+1,i+2):
                if 0<=j<len(trees):
                    support |= trees[j].query(x,distance_upper_bound=3*size)[0]<3*size
            accepted.append(np.c_[x[support],c[support]])
        all_pts = np.concatenate(accepted)
        x,c = reduce_cloud(all_pts[:,:3],all_pts[:,3:].astype('uint8'),size)
        save(root/mode,x,c,poses,start,pairs=len(clouds))
    else:
        x,c,learned = load(root/'learned')
        scale,R,t,error = align(learned,poses)
        x = scale*x@R.T+t
        ref,rc = sparse,colors
        if (root/'dense/cloud.npz').exists():
            dense,dc,_ = load(root/'dense')
            if len(dense)>len(sparse):
                ref,rc = dense,dc
        dist,idx = cKDTree(ref).query(x)
        near = dist<4*size
        x[near] = .65*x[near]+.35*ref[idx[near]]
        keep = (np.linalg.norm(x-origin,axis=1)<4*radius)&(dist<.12*radius)
        if keep.mean()<.1:
            raise ValueError('Too little geometric agreement for fusion')
        merged,rgb = reduce_cloud(np.vstack([x[keep],ref]),np.vstack([c[keep],rc]),size)
        save(root/mode,merged,rgb,poses,start,reference='sparse' if ref is sparse else 'dense',relative_pose_residual=error,
             learned_retained=float(keep.mean()),supported=int(near.sum()))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('mode',choices=['dense','hybrid'])
    args = parser.parse_args()
    build(args.folder,args.mode)
