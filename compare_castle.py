"""Compare unscaled camera trajectories without treating either as truth."""
import json
from itertools import combinations
from pathlib import Path
import numpy as np


def read(folder):
    stats = json.loads((folder/'stats.json').read_text())
    poses = json.loads((folder/'poses.json').read_text())
    with np.load(folder/'cloud.npz') as data:
        if data['xyz'].shape != data['rgb'].shape or data['xyz'].shape != (stats['points'],3):
            raise ValueError('Inconsistent cloud export')
        if not np.isfinite(data['xyz']).all():
            raise ValueError('Invalid 3D coordinates')
    return stats, {k:np.asarray(p) for k,p in poses.items()}


def geometry(poses,pairs):
    distances,rotations = [],[]
    for i,j in pairs:
        a,b = poses[i],poses[j]
        distances.append(np.linalg.norm(a[:3,3]-b[:3,3]))
        rotations.append(a[:3,:3].T @ b[:3,:3])
    if max(distances) <= 0:
        raise ValueError('No camera displacement')
    return np.array(distances)/max(distances),np.array(rotations)


def compare(a,b):
    names = sorted(a.keys() & b.keys())
    if len(names)<3:
        raise ValueError('Need at least three shared cameras')
    pairs = list(combinations(names,2))
    x,r = geometry(a,pairs)
    y,s = geometry(b,pairs)
    angles = np.degrees(np.arccos(np.clip(((r*s).sum(axis=(1,2))-1)/2,-1,1)))
    return dict(shared_views=len(names),pairs=len(pairs),
                distance_mae_percentage_points=float(abs(x-y).mean()*100),
                median_relative_rotation_difference_deg=float(np.median(angles)))


if __name__ == '__main__':
    root = Path('runs/castle')
    classical,a = read(root/'sfm')
    learned,b = read(root/'learned')
    m = compare(a,b)
    results = dict(colmap=classical,dust3r=learned,agreement=m)
    print(json.dumps(results,indent=2))
    (root/'comparison.json').write_text(json.dumps(results,indent=2))
    panels = ''
    for name,key,stats in [('COLMAP','sfm',classical),('DUSt3R','learned',learned)]:
        panels += f"""<section><h2>{name}</h2><p>{stats['registered']} views &nbsp; / &nbsp;
        {stats['points']:,} points &nbsp; / &nbsp; {stats['seconds']:.1f} s</p>
        <iframe title="{name}" src="{key}/view.html"></iframe></section>"""
    (root/'index.html').write_text(f"""<!doctype html><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Château de Sceaux | Reconstruction comparison</title>
    <style>body{{margin:4%;font:16px/1.5 system-ui;color:#18323a;background:#f3f5f2}}
    main{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(420px,100%),1fr));gap:20px}}
    iframe{{border:0;width:100%;height:55vh}}h2{{margin:0}}section{{padding:16px;background:white}}
    img{{width:16.66%}}a{{color:#16685f}}</style>
    <h1>Château de Sceaux</h1>
    <p>Six photographs by Pierre Moulon, 2012 · <a href="https://github.com/openMVG/ImageDataset_SceauxCastle">openMVG</a></p>
    {''.join(f'<img alt="View {i+1}" src="frames/{i:04}.png">' for i in range(6))}
    <p>Drag to rotate each cloud independently. Scroll to zoom. Coordinates and scales differ.</p>
    <main>{panels}</main>
    <h2>Camera agreement across {m['pairs']} pairs</h2>
    <p>Median relative rotation difference <b>{m['median_relative_rotation_difference_deg']:.2f}°</b>.
    Mean absolute separation difference <b>{m['distance_mae_percentage_points']:.2f} percentage points</b>
    after dividing each set of camera distances by its maximum.</p>
    <p>No measured poses or reference scan are provided. Agreement cannot establish accuracy.
    The DUSt3R viewer samples up to 80,000 points.</p>""",encoding='utf8')
