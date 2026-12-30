"""Score study runs against a fixed scene reference, preserving failures."""
from pathlib import Path
import json
import shutil
import subprocess
import metric
from fusion import build,load,ply

methods = ('sfm','learned','dense','hybrid')


def main():
    metric.report()
    results = {'eight':json.loads((metric.root/'comparison.json').read_text())}
    for key in methods:
        src = metric.root/(key+'-metric')
        ply(src/'cloud.ply',*load(src)[:2])
    for case in ('clean','blur','glare'):
        folder = Path('runs/study')/case
        metric.root = folder
        results[case] = {}
        if not (folder/'reference.xyz').exists():
            shutil.copyfile('runs/desk8/reference.xyz',folder/'reference.xyz')
        for method in methods:
            try:
                if method in ('dense','hybrid') and not (folder/method/'stats.json').exists():
                    build(folder,method)
                path = folder/(method+'-metric')/'stats.json'
                if not path.exists():
                    metric.score(method)
                results[case][method] = json.loads(path.read_text())
            except (ValueError,FileNotFoundError,subprocess.CalledProcessError) as exc:
                results[case][method] = {'failure':str(exc)}
    Path('results').mkdir(exist_ok=True)
    Path('results/study.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':
    main()
