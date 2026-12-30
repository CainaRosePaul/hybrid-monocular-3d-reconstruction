from pathlib import Path
import json
import tarfile
import sys
import subprocess
import numpy as np
import cv2
from scipy.spatial.transform import Rotation, Slerp

wide = '--wide' in sys.argv
root = Path('runs/metric' if wide else 'runs/desk8')
base = 'rgbd_dataset_freiburg1_desk/'
frames = root/'frames'


def prepare():
    frames.mkdir(parents=True,exist_ok=True)
    with tarfile.open('runs/desk.tgz') as archive:
        def table(name,dtype):
            return np.loadtxt(archive.extractfile(base+name+'.txt'),dtype=dtype,skiprows=3)
        rgb,depth = [table(k,str) for k in ('rgb','depth')]
        gt = table('groundtruth',float)
        times = gt[:,0]
        rot = Slerp(times,Rotation.from_quat(gt[:,4:]))
        def pose(t):
            p = np.eye(4)
            p[:3,:3] = rot(t).as_matrix()
            p[:3,3] = [np.interp(t,times,col) for col in gt[:,1:4].T]
            return p
        records = {}
        wanted = {}
        for i,j in enumerate(range(18,74,7) if wide else range(58,82,3)):
            name = f'{i:04}.png'
            t = float(rgb[j,0])
            k = abs(depth[:,0].astype(float)-t).argmin()
            d = float(depth[k,0])
            assert abs(t-d)<.025
            wanted[base+rgb[j,1]] = frames/name
            wanted[base+depth[k,1]] = root/('depth'+name)
            records[name] = dict(rgb=t,depth=d,pose=pose(t).tolist(),depth_pose=pose(d).tolist())
        for member in sorted((archive.getmember(n) for n in wanted),key=lambda m:m.offset):
            wanted[member.name].write_bytes(archive.extractfile(member).read())
        (root/'records.json').write_text(json.dumps(records,indent=2))


if __name__=='__main__' and sys.argv[1]=='prepare':
    prepare()


def reference(records):
    K = np.array([[517.3,0,318.6],[0,516.5,255.3],[0,0,1.]])
    D = np.array([.2624,-.9531,-.0054,.0026,1.1633])
    clouds = []
    for name,row in records.items():
        z = cv2.imread(str(root/('depth'+name)),cv2.IMREAD_UNCHANGED)
        assert z.dtype == np.uint16 and z.shape == (480,640)
        v,u = np.nonzero(z)
        rays = cv2.undistortPoints(np.column_stack([u,v]).astype(float),K,D).reshape(-1,2)
        points = np.column_stack([rays,np.ones(len(v))])*(z[v,u,None]/5000.)
        p = np.array(row['depth_pose'])
        clouds.append(points@p[:3,:3].T+p[:3,3])
    x = np.concatenate(clouds)
    # Represent each occupied 1 cm voxel by one measured point.
    idx = np.unique(np.floor(x/.01).astype(np.int32),axis=0,return_index=True)[1]
    np.savetxt(root/'reference.xyz',x[idx],fmt='%.7f')


def score(method):
    records = json.loads((root/'records.json').read_text())
    a,*middle,b = sorted(records)
    truth = {k:np.array(v['pose']) for k,v in records.items()}
    distance = np.linalg.norm(truth[b][:3,3]-truth[a][:3,3])
    raw = root/method
    poses = {k:np.array(v) for k,v in json.loads((raw/'poses.json').read_text()).items()}
    if poses.keys()!=records.keys():
        raise ValueError('Incomplete registration')
    scale = distance/np.linalg.norm(poses[b][:3,3]-poses[a][:3,3])
    anchor = poses[a].copy()
    anchor[:3,3] *= scale
    transform = truth[a]@np.linalg.inv(anchor)
    np.savetxt(root/(method+'.txt'),transform)
    (root/'heldout.json').write_text(json.dumps({k:records[k]['pose'] for k in middle}))
    if not (root/'reference.xyz').exists():
        reference(records)
    out = root/(method+'-metric')
    subprocess.run([sys.executable,'reconstruct.py','evaluate',raw,out,'--baseline',a,b,str(distance),
                    '--transform',root/(method+'.txt'),'--truth',root/'heldout.json',
                    '--reference',root/'reference.xyz','--threshold','0.05'],check=True)
    aligned = json.loads((out/'poses.json').read_text())
    np.testing.assert_allclose(aligned[a],truth[a],atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(np.array(aligned[b])[:3,3]-truth[a][:3,3]),distance,atol=1e-6)
    stats = json.loads((out/'stats.json').read_text())
    assert stats['pose_count']==len(middle) and np.isfinite(list(v for v in stats.values() if isinstance(v,float))).all()
    stats['baseline_m'] = float(distance)
    (out/'stats.json').write_text(json.dumps(stats,indent=2))
    print('Baseline',distance,'max sync error',max(abs(v['rgb']-v['depth']) for v in records.values()))


if __name__=='__main__' and sys.argv[1]=='score':
    score(sys.argv[2])


def report():
    import plotly.graph_objects as go
    fig = go.Figure()
    rng = np.random.default_rng(42)
    records = json.loads((root/'records.json').read_text())
    summary = {}
    for method,label,color in [('reference','Kinect + motion capture','#8395a7'),
                               ('sfm','COLMAP','#ef6027'),('learned','DUSt3R','#007f83'),
                               ('dense','CPU stereo','#824ec0'),('hybrid','Hybrid','#2465c4')]:
        if method in ('dense','hybrid') and not (root/(method+'-metric')/'stats.json').exists():
            continue
        if method=='reference':
            x = np.loadtxt(root/'reference.xyz')
            poses = {k:v['pose'] for k,v in records.items()}
        else:
            folder = root/(method+'-metric')
            x = np.load(folder/'cloud.npz')['xyz']
            poses = json.loads((folder/'poses.json').read_text())
            summary[method] = json.loads((folder/'stats.json').read_text())
        pts = x[rng.choice(len(x),min(45000,len(x)),replace=False)]
        fig.add_trace(go.Scatter3d(x=pts[:,0],y=pts[:,1],z=pts[:,2],mode='markers',
                      marker=dict(color=color,size=2.5 if method=='sfm' else 1.4,opacity=.35 if method=='reference' else .75),
                      name=label,legendgroup=method))
        centers = np.array([poses[k] for k in sorted(poses)])[:,:3,3]
        fig.add_trace(go.Scatter3d(x=centers[:,0],y=centers[:,1],z=centers[:,2],
                      mode='lines+markers',line=dict(color=color,width=5),marker=dict(size=4,color=color),
                      name=label+' cameras',legendgroup=method,showlegend=False))
    fig.update_layout(title='Freiburg desk · click a legend entry to toggle a cloud and its camera path',
                      scene=dict(aspectmode='data',xaxis_title='X (m)',yaxis_title='Y (m)',zaxis_title='Z (m)'))
    fig.write_html(root/'comparison.html')
    (root/'comparison.json').write_text(json.dumps(summary,indent=2))


if __name__=='__main__' and sys.argv[1]=='report':
    report()
