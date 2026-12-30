import tarfile
from pathlib import Path
src=Path('runs/teddy')
files=sorted(src.glob('*.png'))
dest=Path('runs/depth-check')
dest.mkdir(exist_ok=True,parents=True)
with tarfile.open('runs/teddy.tgz') as archive:
    deps=[m for m in archive if '/depth/' in m.name and m.name.endswith('.png')]
    for i in [1250,1150,925,750,180,10]:
        t=float(files[i].stem)
        m=min(deps,key=lambda m:abs(float(Path(m.name).stem)-t))
        print(i,Path(m.name).stem,float(Path(m.name).stem)-t,flush=True)
        (dest/f'{i:04}.png').write_bytes(archive.extractfile(m).read())
        (dest/f'{i:04}.txt').write_text(Path(m.name).stem)
