"""Build the portfolio figures and a printable research brief."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

out = Path('results')
data = json.loads((out/'study.json').read_text())
methods = ['sfm','dense','learned','hybrid']
labels = ['Sparse SfM','CPU stereo','DUSt3R','Hybrid']
colors = ['#657c90','#b15b31','#077669','#344faa']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'svg.fonttype':'none'})
fig = plt.figure(figsize=(8.27,11.69),facecolor='white')
def text(x,y,s,size=10,bold=False,color='#162f42'):
    fig.text(x,y,s,fontsize=size,weight='bold' if bold else 'normal',color=color,va='top',linespacing=1.5)
text(.08,.955,'COMPUTER VISION     /     TUM FREIBURG 1 DESK',10,True,'#077669')
text(.08,.918,'Metric monocular reconstruction',22,True)
text(.08,.871,'DUSt3R covered the most measured geometry. Hybrid fusion improved on CPU\nstereo, but discarded valid learned points where stereo support was weak.',11)
text(.08,.804,'01    Geometry quality across captures',13,True)
ax = fig.add_axes([.15,.565,.79,.196])
for j,m in enumerate(methods):
    values = [data[k][m].get('f1',np.nan)*100 for k in ('eight','clean','blur','glare')]
    pos = np.arange(4)+(j-1.5)*.2
    ax.bar(pos,values,width=.175,color=colors[j],label=labels[j])
    for p,v in zip(pos,values):
        if not np.isfinite(v):
            ax.text(p,1,'×',ha='center')
ax.set_xticks(range(4),['8 clean','4 clean','4 blurred','4 with glare'])
ax.set_ylim(0,82)
ax.set_ylabel('F1 at 5 cm (%)')
ax.spines[['top','right']].set_visible(False)
ax.legend(ncol=4,frameon=False,fontsize=8,loc='upper center')
ax.grid(axis='y',alpha=.18)
text(.08,.52,'02    Eight-view benchmark',13,True)
for i,(label,m) in enumerate(zip(['Method']+labels,[None]+methods)):
    row = ['Method','Points','Error (mm)','Precision','Coverage','F1'] if not m else None
    if m:
        d = data['eight'][m]
        row = [label,format(d['points'],','),format(d['mean_error_m']*1000,'.1f')]+[format(d[k],'.1%') for k in ('precision','completeness','f1')]
    for x,value in zip([.08,.29,.43,.60,.745,.89],row):
        text(x,.48-i*.029,value,9,i==0)
text(.08,.315,'03    Method and limits',13,True)
text(.08,.277,'Only RGB images entered reconstruction. Motion capture supplied the 220.2 mm baseline\nand first camera pose. The six remaining camera positions gave RMSEs of 11.7 mm for\nCOLMAP and 14.0 mm for DUSt3R. Stereo and hybrid inherit the COLMAP trajectory.\n\nError measures mean distance to the nearest Kinect reference sample. All conditions use\nthe same eight-frame depth reference. Four-view trials keep both endpoints and two\ninterior frames. Blur and moving glare were simulated. A cross marks a failed run.\n\nThese overlapping views represent one scene. Sampling density, lens distortion, depth\nnoise and different image crops affect the scores. No general ranking follows.',9.5)
text(.08,.059,'Source   Sturm et al. (IROS 2012)   ·   TUM RGB-D benchmark   /   fr1/desk',8,False,'#526575')
for ext in ('svg','pdf','png'):
    fig.savefig(out/('benchmark.'+ext),dpi=220)
