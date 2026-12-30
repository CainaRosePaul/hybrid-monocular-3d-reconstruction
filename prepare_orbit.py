"""Prepare the calibrated TUM silhouette subset. No sensor depth is used."""
import json
from pathlib import Path
import shutil
import numpy as np
from scipy.spatial.transform import Rotation,Slerp

# Manually traced contours. Points may extend beyond the photo where cropped.
contours = {
1250:json.loads(Path('annotations/subject.json').read_text(encoding='utf-8-sig'))['outline'],
1150:[[145,76],[141,47],[150,36],[183,32],[215,12],[249,13],[280,19],[297,36],[287,69],[284,100],[267,130],[301,149],[320,183],[320,218],[302,250],[277,254],[262,295],[226,364],[192,367],[164,352],[144,314],[120,343],[90,341],[49,311],[38,275],[43,260],[65,255],[94,265],[104,252],[100,231],[125,183],[165,148],[170,121]],
925:[[355,195],[367,175],[384,173],[420,148],[465,145],[483,157],[492,195],[478,239],[456,296],[442,349],[422,372],[367,381],[354,397],[304,411],[278,394],[266,370],[273,343],[288,337],[275,313],[284,280],[297,279],[316,294],[342,288],[357,265],[384,243],[385,228],[364,222]],
750:[[358,77],[366,54],[402,56],[433,46],[490,60],[511,62],[519,98],[503,124],[449,152],[387,238],[354,275],[314,286],[258,264],[223,266],[201,246],[193,214],[204,192],[233,181],[247,190],[250,162],[266,149],[285,149],[308,182],[338,160],[361,144],[370,117]],
180:[[257,301],[264,283],[291,274],[310,260],[342,258],[364,272],[382,300],[402,309],[399,341],[382,355],[431,395],[434,417],[416,412],[420,434],[477,456],[510,452],[518,491],[490,600],[279,592],[275,420],[281,380],[266,359]],
10:[[199,242],[204,215],[228,197],[261,187],[288,194],[312,211],[319,252],[307,266],[338,279],[374,320],[394,335],[399,368],[381,403],[358,411],[312,401],[293,385],[277,410],[241,424],[217,414],[204,378],[177,362],[174,334],[203,281],[220,269]]
}
src=Path('runs/teddy')
files=sorted(src.glob('*.png'))
gt=np.loadtxt(src/'groundtruth.txt')
rot=Slerp(gt[:,0],Rotation.from_quat(gt[:,4:]))
out=Path('datasets/Teddy-Orbit')
out.mkdir(exist_ok=True)
views=[]
for i,outline in contours.items():
    t=float(files[i].stem)
    center=[np.interp(t,gt[:,0],v) for v in gt[:,1:4].T]
    name=f'{i:04}.png'
    shutil.copyfile(files[i],out/name)
    views.append(dict(name=name,outline=outline,center=center,R=rot(t).as_matrix().T.tolist()))
(out/'orbit.json').write_text(json.dumps(dict(label='Teddy',origin=[.42,-.89,.75],width=.99,views=views),indent=2))
