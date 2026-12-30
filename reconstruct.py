import argparse
import json
import time
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial import cKDTree


def prepare(source, folder, count):
    folder.mkdir(parents=True)
    if source.is_dir():
        files = sorted(p for p in source.iterdir() if p.suffix.lower() in {'.png','.jpg','.jpeg'})
        n = len(files)
        def read(i):
            return cv2.imread(str(files[i]))
    else:
        cap = cv2.VideoCapture(str(source))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        def read(i):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            return cap.read()[1]
    if min(n, count) < 3:
        raise ValueError('Need at least three readable frames')
    for j, i in enumerate(np.linspace(0, n-1, min(n,count), dtype=int)):
        im = read(i)
        if im is None:
            raise ValueError(f'Cannot decode frame {i}')
        scale = min(1, 1200/max(im.shape[:2]))
        im = cv2.resize(im,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
        if not cv2.imwrite(str(folder/f'{j:04}.png'), im):
            raise IOError(folder)


def classical(folder, out, dense):
    import pycolmap as pc
    db = out/'db.db'
    sparse = out/'sparse'
    sparse.mkdir()
    pc.extract_features(db,folder,camera_mode=pc.CameraMode.SINGLE,device=pc.Device.cpu)
    pc.match_exhaustive(db,device=pc.Device.cpu)
    models = pc.incremental_mapping(db,folder,sparse)
    if not models:
        raise RuntimeError('No model registered. Increase overlap, texture and lateral motion.')
    idx = max(models,key=lambda k: models[k].num_reg_images())
    model = models[idx]
    poses = {im.name: np.linalg.inv(np.vstack([im.cam_from_world().matrix(),[0,0,0,1]]))
             for im in model.images.values() if im.has_pose}
    if dense:
        import subprocess
        import plyfile
        work = out/'dense'
        work.mkdir()
        def run(*args):
            subprocess.run(['colmap',*map(str,args)],check=True)
        run('image_undistorter','--image_path',folder,'--input_path',sparse/str(idx),'--output_path',work)
        run('patch_match_stereo','--workspace_path',work,'--PatchMatchStereo.geom_consistency','true')
        run('stereo_fusion','--workspace_path',work,'--input_type','geometric','--output_path',work/'fused.ply')
        v = plyfile.PlyData.read(str(work/'fused.ply'))['vertex']
        return np.column_stack([v[k] for k in ('x','y','z')]),np.column_stack([v[k] for k in ('red','green','blue')]),poses
    points = list(model.points3D.values())
    return np.array([p.xyz for p in points]),np.array([p.color for p in points]),poses


def learned(folder, device):
    import sys
    import torch
    repo = Path(__file__).resolve().parent/'dust3r'
    if (repo/'dust3r/model.py').exists():
        sys.path.insert(0,str(repo))
    if device == 'cpu':
        torch.set_num_threads(min(6,torch.get_num_threads()))
    from dust3r.model import AsymmetricCroCo3DStereo
    from dust3r.utils.image import load_images
    from dust3r.image_pairs import make_pairs
    from dust3r.inference import inference
    from dust3r.cloud_opt import global_aligner, GlobalAlignerMode
    files = sorted(folder.glob('*.png'))
    if len(files)<3:
        raise ValueError('Prepare at least three PNG frames first')
    images = load_images(list(map(str,files)),size=224)
    pairs = make_pairs(images,scene_graph='swin-2-noncyclic',symmetrize=True)
    checkpoint = repo/'224.pth'
    weights = str(checkpoint) if checkpoint.is_file() else 'naver/DUSt3R_ViTLarge_BaseDecoder_224_linear'
    model = AsymmetricCroCo3DStereo.from_pretrained(weights).to(device).eval()
    pred = inference(pairs,model,device,batch_size=1)
    del model
    scene = global_aligner(pred,device=device,mode=GlobalAlignerMode.PointCloudOptimizer)
    scene.compute_global_alignment(init='mst',niter=200,schedule='cosine',lr=0.01)
    masks = [m.detach().cpu().numpy() for m in scene.get_masks()]
    xyz = np.concatenate([p.detach().cpu().numpy()[m] for p,m in zip(scene.get_pts3d(),masks)])
    rgb = np.concatenate([im[m] for im,m in zip(scene.imgs,masks)])
    return xyz,(255*rgb).astype('uint8'),dict(zip([p.name for p in files],scene.get_im_poses().detach().cpu().numpy()))


def evaluate(x,y,t):
    a = cKDTree(y).query(x)[0]
    b = cKDTree(x).query(y)[0]
    p,r = float(np.mean(a<=t)),float(np.mean(b<=t))
    return dict(mean_error_m=float(a.mean()), completeness=r, precision=p,
                f1=2*p*r/(p+r) if p+r else 0,threshold_m=t)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('method',choices=['prepare','sfm','mvs','dust3r','evaluate'])
    parser.add_argument('source',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--count',type=int,default=10)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--baseline',nargs=3,metavar=('FRAME1','FRAME2','METRES'))
    parser.add_argument('--reference',type=Path)
    parser.add_argument('--truth',type=Path)
    parser.add_argument('--transform',type=Path)
    parser.add_argument('--threshold',type=float,default=.01)
    args = parser.parse_args()
    src,out = args.source,args.out
    if args.method=='prepare':
        return prepare(src,out,args.count)
    out.mkdir(parents=True)
    start = time.perf_counter()
    if args.method=='evaluate':
        data = np.load(src/'cloud.npz')
        x,c = data['xyz'],data['rgb']
        poses = {k:np.array(v) for k,v in json.loads((src/'poses.json').read_text()).items()}
        stats = json.loads((src/'stats.json').read_text())
    else:
        x,c,poses = learned(src,args.device) if args.method=='dust3r' else classical(src,out,args.method=='mvs')
        stats = dict(method=args.method,seconds=time.perf_counter()-start,registered=len(poses),
                     inputs=len(list(src.glob('*.png'))),units='arbitrary')
    if not len(x):
        raise ValueError('Empty cloud')
    if args.baseline:
        a,b,d = args.baseline
        dist = np.linalg.norm(poses[a][:3,3]-poses[b][:3,3])
        if dist<1e-9 or not float(d)>0:
            raise ValueError('Invalid baseline')
        s = float(d)/dist
        x = x*s
        for pose in poses.values():
            pose[:3,3] *= s
        stats.update(units='m',scale=float(s))
    if args.transform:
        T = np.loadtxt(args.transform)
        R = T[:3,:3]
        if T.shape!=(4,4) or not np.allclose(R.T@R,np.eye(3),atol=1e-5) or np.linalg.det(R)<0 or not np.allclose(T[3],[0,0,0,1]):
            raise ValueError('Expected rigid 4x4 transform')
        x = x@R.T+T[:3,3]
        poses = {k:T@v for k,v in poses.items()}
    if args.truth:
        truth = json.loads(args.truth.read_text())
        keys = sorted(poses.keys() & truth.keys())
        if not keys or stats['units']!='m':
            raise ValueError('Need matching frame names and metric poses')
        delta = np.stack([np.linalg.inv(np.array(truth[k]))@poses[k] for k in keys])
        angles = np.arccos(np.clip((np.trace(delta[:,:3,:3],axis1=1,axis2=2)-1)/2,-1,1))
        stats.update(pose_count=len(keys),rotation_mean_deg=float(np.degrees(angles).mean()),
                     position_rmse_m=float(np.sqrt(np.mean(np.sum(delta[:,:3,3]**2,axis=1)))))
    if args.reference:
        if stats['units']!='m' or args.threshold<=0:
            raise ValueError('Supply metric scale and positive threshold')
        stats.update(evaluate(x,np.loadtxt(args.reference,usecols=(0,1,2),ndmin=2),args.threshold))
    np.savez_compressed(out/'cloud.npz',xyz=x,rgb=c)
    from fusion import ply
    ply(out/'cloud.ply',x,c)
    (out/'poses.json').write_text(json.dumps({k:v.tolist() for k,v in poses.items()},indent=2))
    stats['points'] = len(x)
    (out/'stats.json').write_text(json.dumps(stats,indent=2))
    print(stats)
    import plotly.graph_objects as go
    i = np.random.default_rng(42).choice(len(x),min(len(x),80000),replace=False)
    fig = go.Figure(go.Scatter3d(x=x[i,0],y=x[i,1],z=x[i,2],mode='markers',marker=dict(size=2,color=['rgb(%d,%d,%d)'%tuple(v) for v in c[i]])))
    fig.update_layout(scene_aspectmode='data',title=f"{stats['method']} · {len(x):,} points · {stats['units']}")
    fig.write_html(out/'view.html')


if __name__=='__main__':
    main()
