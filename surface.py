"""Photometric plane sweep in the reference camera and textured surface export."""
import base64
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.ndimage import median_filter, gaussian_filter, distance_transform_edt
from fusion import load,camera


def sweep(root,subject):
    folder = root/'frames'
    x,_,poses = load(root/'result')
    K,D = camera(root/'sfm')
    names = sorted(poses)
    key = subject.get('frame',names[len(names)//2])
    if key not in poses:
        raise ValueError('Subject image was not registered')
    P = poses[key]
    im = cv2.imread(str(folder/key))
    h,w = im.shape[:2]
    mask = np.ones((h,w),np.uint8)
    if 'outline' in subject:
        mask[:] = 0
        cv2.fillPoly(mask,[np.array(subject['outline'],np.int32)],1)
        mask = cv2.erode(mask,np.ones((7,7),np.uint8))
    local = (x-P[:3,3])@P[:3,:3]
    local = local[local[:,2]>0]
    uv = cv2.projectPoints(local,np.zeros(3),np.zeros(3),K,D)[0].reshape(-1,2)
    inside = (uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
    u,v = uv[inside].astype(int).T
    depths = local[inside,2][mask[v,u]>0]
    if len(depths)<30:
        raise ValueError('Insufficient depth support in subject region')
    center = np.median(depths)
    scale = max(2,round(max(w,h)/360))
    yy,xx = np.mgrid[0:h:scale,0:w:scale]
    grid = np.stack([xx,yy],axis=-1).astype('float32')
    rays = cv2.undistortPoints(grid.reshape(-1,1,2),K,D).reshape(*xx.shape,2)
    rays = np.dstack([rays,np.ones_like(xx,dtype='float32')])
    def gray(img):
        g = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY).astype('float32')
        return (g-cv2.GaussianBlur(g,(0,0),5))*.75+g*.25
    ref = gray(im)[::scale,::scale]
    views = []
    for name in sorted(names,key=lambda n:np.linalg.norm(poses[n][:3,3]-P[:3,3]),reverse=True):
        M = np.linalg.inv(poses[name])@P
        if np.linalg.norm(M[:3,3])<.018*center or M[2,2]<.72:
            continue
        img = gray(cv2.undistort(cv2.imread(str(folder/name)),K,D))
        views.append((img,(rays@(K@M[:3,:3]).T).astype('float32'),(K@M[:3,3]).astype('float32')))
        if len(views)==6:
            break
    if len(views)<2:
        raise ValueError('Insufficient parallax')
    narrow = 'outline' in subject
    planes = center/np.linspace(.68 if narrow else .42,1.42 if narrow else 2.2,96)
    costs = []
    for z in planes:
        errors = []
        for img,a,b in views:
            proj = a+b/np.float32(z)
            coords = proj[:,:,:2]/np.maximum(proj[:,:,2:],1e-6)
            warped = cv2.remap(img,coords,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=-500)
            error = np.minimum(abs(warped-ref),28)
            errors.append(cv2.boxFilter(error,-1,(7,7)))
        costs.append(np.sort(errors,axis=0)[:max(2,len(views)-1)].mean(0))
    costs = np.stack(costs)
    best = costs.argmin(0)
    z = planes[best]
    area = mask[::scale,::scale].astype(bool)
    good = area & (best>0)&(best<len(planes)-1)&(costs.min(0)<13)
    good &= np.abs(z-median_filter(z,5))<.055*center
    if narrow:
        good &= cv2.erode(area.astype('uint8'),np.ones((7,7),np.uint8)).astype(bool)
    if good.sum()<max(150,.12*area.sum()):
        raise ValueError('Too few consistent depth estimates')
    distances,nearest = distance_transform_edt(~good,return_indices=True)
    z = z[tuple(nearest)]
    z = median_filter(z,5)
    z = gaussian_filter(z,1.65 if narrow else 1)
    area &= distances<=(10 if narrow else 4)
    ids = np.arange(area.size).reshape(area.shape)
    a,b,c,d = [m.ravel() for m in (ids[:-1,:-1],ids[1:,:-1],ids[:-1,1:],ids[1:,1:])]
    faces = np.vstack([np.column_stack([a,b,c]),np.column_stack([c,b,d])])
    faces = faces[area.ravel()[faces].all(axis=1)&(np.ptp(z.ravel()[faces],axis=1)<.035*center)]
    if not len(faces):
        raise ValueError('No connected surface')
    keep,indices = np.unique(faces.ravel(),return_inverse=True)
    points = (rays*z[:,:,None]).reshape(-1,3)[keep]
    tex = (grid.reshape(-1,2)[keep]+.5)/[w,h]
    xyz = (points*[1,-1,-1]).astype('<f4')
    xyz -= (np.percentile(xyz,99,axis=0)+np.percentile(xyz,1,axis=0))/2
    return key,xyz,tex.astype('<f4'),indices.reshape(-1,3).astype('<u4'),dict(views=len(views),direct_samples=int(good.sum()),vertices=len(keep),triangles=len(faces))


def export(root):
    root = Path(root)
    out = root/'result'
    subject = root/'frames/subject.json'
    obj = json.loads(subject.read_text(encoding='utf-8-sig')) if subject.exists() else {}
    key,x,uv,faces,info = sweep(root,obj)
    photo = (root/'frames'/key).read_bytes()
    stats = json.loads((out/'stats.json').read_text())
    info.update(source=key,units=stats['units'],label=obj.get('label','Reference surface'))
    (out/'surface.json').write_text(json.dumps(info,indent=2))
    print(info,flush=True)
    material = 'newmtl Photo\nKd 1 1 1\nmap_Kd texture.png\n'
    (out/'texture.png').write_bytes(photo)
    (out/'surface.mtl').write_text(material)
    with (out/'surface.obj').open('w') as f:
        f.write('mtllib surface.mtl\n')
        np.savetxt(f,x,fmt='v %.7f %.7f %.7f')
        np.savetxt(f,np.column_stack([uv[:,0],1-uv[:,1]]),fmt='vt %.7f %.7f')
        f.write('usemtl Photo\n')
        np.savetxt(f,np.repeat(faces+1,2,axis=1),fmt='f %d/%d %d/%d %d/%d')
    encode = lambda b:base64.b64encode(b).decode()
    data = dict(info=info,vertices=encode(x.tobytes()),uv=encode(uv.tobytes()),faces=encode(faces.tobytes()),photo=encode(photo))
    html = Path(__file__).with_name('surface.html').read_text(encoding='utf-8')
    page = html.replace('/*DATA*/',json.dumps(data).replace('<','\\u003c'))
    if not (out/'points.html').exists():
        (out/'view.html').rename(out/'points.html')
    (out/'view.html').write_text(page,encoding='utf-8')


if __name__=='__main__':
    import sys
    export(sys.argv[1])
