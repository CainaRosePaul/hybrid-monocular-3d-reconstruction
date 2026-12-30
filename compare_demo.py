"""Compare the two eight-frame demo runs against the known linear trajectory."""
import json
from pathlib import Path
import numpy as np


def compare(folder):
    stats = json.loads((folder/'stats.json').read_text())
    poses = json.loads((folder/'poses.json').read_text())
    if stats['units'] != 'm' or stats['inputs'] != 8:
        raise ValueError('Expected the eight-frame metric demo')
    centers = np.array([np.array(poses[f'{i:04}.png'])[:3, 3] for i in range(8)])
    steps = np.linalg.norm(np.diff(centers, axis=0), axis=1)
    target = np.linspace(centers[0], centers[-1], 8)
    np.testing.assert_allclose(np.linalg.norm(centers[-1]-centers[0]), 0.84, atol=1e-5)
    with np.load(folder/'cloud.npz') as cloud:
        assert cloud['xyz'].shape == cloud['rgb'].shape == (stats['points'], 3)
        assert np.isfinite(cloud['xyz']).all()
    return dict(method=stats['method'], points=stats['points'], seconds=stats['seconds'],
                step_mae_mm=float(np.mean(abs(steps-.12))*1000),
                interior_position_rmse_mm=float(np.sqrt(np.mean(np.sum((centers[1:-1]-target[1:-1])**2,axis=1)))*1000))


if __name__ == '__main__':
    results = [compare(Path('demo')/name) for name in ('run','learned')]
    print(json.dumps(results,indent=2))
    Path('demo/comparison.json').write_text(json.dumps(results,indent=2))
