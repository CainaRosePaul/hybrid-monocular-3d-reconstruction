"""Closed visual hulls from calibrated silhouettes. Cameras use world-to-camera R."""
import base64,json,struct
from pathlib import Path
import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-10)


def inputs(folder):
    views=[]
    if (folder/'orbit.json').exists():
        spec=json.loads((folder/'orbit.json').read_text())
        origin,width,label=np.array(spec['origin']),spec['width'],spec['label']
        K=np.array([[517.3,0,318.6],[0,516.5,255.3],[0,0,1.]])
        D=np.array([.2624,-.9531,-.0054,.0026,1.1633])
        for item in spec['views']:
            img=cv2.imread(str(folder/item['name']))
            mask=np.zeros(img.shape[:2],np.uint8)
            cv2.fillPoly(mask,[np.int32(item['outline'])],1)
            views.append((item['name'],img,mask,K,np.array(item['R']),np.array(item['center']),D))
        up=np.array([0.,0.,1.])
    else:
        par=folder/'dinoSR_par.txt'
        if not par.exists():
            raise ValueError('Orbit requires the calibrated Teddy-Orbit or dinoSparseRing folder')
        label='Dino'
        origin=np.array([-.0255,.0246765,-.021175])
        width=.102
        good=set((folder/'dinoSR_good_silhouette_images.txt').read_text().split())
        for line in par.read_text().splitlines()[1:]:
            name,*parts=line.split()
            if name not in good:
                continue
            v=np.array(parts,float)
            K,R=v[:9].reshape(3,3),v[9:18].reshape(3,3)
            img=cv2.imread(str(folder/name))
            mask=(img.max(axis=2)>45).astype('uint8')
            mask=cv2.erode(cv2.dilate(mask,np.ones((21,21),np.uint8)),np.ones((15,15),np.uint8))
            mask=ndi.binary_fill_holes(mask).astype('uint8')
            views.append((name,img,mask,K,R,-R.T@v[18:],None))
        up=unit(np.mean([v[5] for v in views],0)-origin)
        # Camera centres lie on a plane perpendicular to the rotation axis.
        centres=np.array([v[5] for v in views])
        axis=np.linalg.svd(centres-centres.mean(0))[2][-1]
        up=axis*np.sign(axis@up)
    forward=unit(views[0][5]-origin)
    right=unit(np.cross(up,forward))
    basis=np.stack([right,up,np.cross(right,up)],axis=1)
    return label,origin,width,views,basis


def project(x,view):
    name,img,mask,K,R,C,D=view
    q=(x-C)@R.T
    z=q[:,2]
    if D is None:
        uv=q[:,:2]/z[:,None]*K.diagonal()[:2]+K[:2,2]
    else:
        uv=cv2.projectPoints(q,np.zeros(3),np.zeros(3),K,D)[0].reshape(-1,2)
    u,v=np.rint(uv).astype(np.int32).T
    h,w=mask.shape
    valid=(z>0)&(u>=0)&(u<w)&(v>=0)&(v<h)
    return u.clip(0,w-1),v.clip(0,h-1),z,valid


def carve(views,origin,width,n,refine=None):
    step=width/(n-1)
    low=origin-width/2
    field=np.zeros((n,n,n),np.float32)
    for view in views:
        mask=view[2]
        sdf=cv2.distanceTransform(mask,cv2.DIST_L2,5)-cv2.distanceTransform(1-mask,cv2.DIST_L2,5)
        for start in range(0,n,10):
            sub=field[start:start+10]
            ok=sub.ravel()>=0
            ids=np.flatnonzero(ok)
            if not len(ids):
                continue
            x=np.column_stack(np.unravel_index(ids,sub.shape))
            x[:,0]+=start
            u,v,z,valid=project(low+x*step,view)
            cut=valid & (sdf[v,u]<-2)
            sub.ravel()[ids[cut]]=-1
            sub.ravel()[ids[~cut]]+=valid[~cut]
    inside=field>=3
    if refine is not None:
        inside=refine(inside,low,step)
    labels,count=ndi.label(inside)
    if not count:
        raise ValueError('Silhouettes do not overlap')
    inside=labels==1+np.bincount(labels.ravel())[1:].argmax()
    smooth=ndi.gaussian_filter(np.pad(ndi.binary_fill_holes(inside).astype('f'),4),1.65)
    x,f,_,_=marching_cubes(smooth,.5,allow_degenerate=False,gradient_direction='ascent')
    x=low+(x-4)*step
    f=f.astype('<u4')
    a,b,c=x[f].transpose(1,0,2)
    if (a*np.cross(b,c)).sum()<0:
        f=f[:,::-1].copy()
    normals=np.zeros_like(x)
    a,b,c=x[f].transpose(1,0,2)
    for idx in f.T:
        np.add.at(normals,idx,np.cross(b-a,c-a))
    edges=np.sort(np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1)
    if not np.all(np.unique(edges,axis=0,return_counts=True)[1]==2):
        raise ValueError('Mesh failed closed-edge check')
    return x,f,unit(normals),step


def paint(views,x,normals,step,teddy):
    rgb=np.zeros_like(x)
    total=np.zeros(len(x))
    for j,view in enumerate(views):
        name,img,mask,K,R,C,D=view
        u,v,z,ok=project(x,view)
        depth=np.full(mask.shape,np.inf,np.float32)
        np.minimum.at(depth,(v[ok],u[ok]),z[ok])
        depth=cv2.erode(depth,np.ones((5,5),np.uint8))
        facing=(unit(C-x)*normals).sum(1)
        margin=cv2.distanceTransform(mask,cv2.DIST_L2,5)[v,u]
        valid=ok & (margin>2)&(z<depth[v,u]+step*3)&(facing>.18)
        color=img[v,u,::-1].astype(float)
        if teddy:
            valid &= (color[:,0]>color[:,2]*.91)|(color.max(1)<50)
        wt=valid*np.maximum(facing,0)**4*np.clip(margin/9,0,1)
        if teddy and j==0:
            wt=30*(ok & (margin>3) & (facing>.1) & (z<depth[v,u]+step*6)).astype(float)
        rgb+=color*wt[:,None]
        total+=wt
    seen=total>1e-5
    rgb[seen]/=total[seen,None]
    if not seen.all():
        _,idx=cKDTree(x[seen]).query(x[~seen],k=12)
        rgb[~seen]=np.median(rgb[seen][idx],axis=1)
    return np.clip(rgb,0,255).astype('uint8'),seen


def glb(path,x,f,n,c):
    chunks=[];access=[];buffers=[]
    for array,kind,typ in [(x,'VEC3',5126),(n,'VEC3',5126),((c/255.)**2.2,'VEC3',5126),(f.ravel(),'SCALAR',5125)]:
        raw=array.astype('<u4' if typ==5125 else '<f4').tobytes()
        access.append(dict(bufferView=len(chunks),componentType=typ,count=len(array),type=kind))
        buffers.append(dict(buffer=0,byteOffset=sum(map(len,chunks)),byteLength=len(raw)))
        chunks.append(raw)
    access[0].update(min=x.min(0).tolist(),max=x.max(0).tolist())
    blob=b''.join(chunks)
    obj=dict(asset=dict(version='2.0'),scene=0,scenes=[dict(nodes=[0])],nodes=[dict(mesh=0)],
             meshes=[dict(primitives=[dict(attributes=dict(POSITION=0,NORMAL=1,COLOR_0=2),indices=3,material=0)])],
             materials=[dict(pbrMetallicRoughness=dict(metallicFactor=0,roughnessFactor=1))],
             accessors=access,bufferViews=buffers,buffers=[dict(byteLength=len(blob))])
    data=json.dumps(obj).encode()
    data+=b' '*(-len(data)%4)
    path.write_bytes(struct.pack('<4sIIII',b'glTF',2,28+len(data)+len(blob),len(data),0x4e4f534a)+data+struct.pack('<II',len(blob),0x004e4942)+blob)


def build(folder,out,n=144,refine=None):
    label,origin,width,views,basis=inputs(folder)
    x,f,normals,step=carve(views,origin,width,n,refine)
    world=x.copy()
    rgb,seen=paint(views,x,normals,step,label=='Teddy')
    x=((x-(x.max(0)+x.min(0))/2)@basis).astype('<f4')
    normals=(normals@basis).astype('<f4')
    out.mkdir(parents=True,exist_ok=True)
    glb(out/'model.glb',x,f,normals,rgb)
    stats=dict(label=label,method='visual hull',views=len(views),vertices=len(x),points=len(x),
               triangles=len(f),units='m',closed_edges=True,photo_sampled_vertices=int(seen.sum()),
               dimensions_m=np.ptp(x,axis=0).tolist(),source=views[0][0])
    if refine is not None:
        stats['method']='Depth-refined visual hull'
    print(stats,flush=True)
    (out/'stats.json').write_text(json.dumps(stats,indent=2))
    np.savez_compressed(out/'mesh.npz',xyz=x,faces=f,normals=normals,rgb=rgb,seen=seen)
    viewer(folder,out)
    return world


def viewer(folder,out):
    info=json.loads((out/'stats.json').read_text())
    encode=lambda raw:base64.b64encode(raw).decode()
    with np.load(out/'mesh.npz') as mesh:
        data={k:encode(mesh[k].tobytes()) for k in mesh.files}
    data['info']=info
    data['photo']=encode((folder/info['source']).read_bytes())
    template=Path(__file__).with_name('orbit.html').read_text(encoding='utf8')
    (out/'view.html').write_text(template.replace('/*DATA*/',json.dumps(data).replace('<','\\u003c')),encoding='utf8')


if __name__=='__main__':
    import sys
    build(Path(sys.argv[1]),Path(sys.argv[2]))
