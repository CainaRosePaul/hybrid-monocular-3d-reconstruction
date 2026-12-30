# Hybrid monocular 3D reconstruction

A CPU-based study of **COLMAP, DUSt3R and geometric fusion** for reconstructing 3D scenes from ordinary RGB photos and video. The project includes a Windows desktop app, metric scale recovery, controlled image degradation experiments and interactive mesh viewers.

[Benchmark report (PDF)](results/benchmark.pdf) · [Results (CSV)](results/benchmarks.csv) · [Setup and experiments](GUIDE.md) · [Fusion code](fusion.py)

![Textured front mesh compared with the reference photograph](results/front.png)

*Front surface reconstructed from an object-centred TUM sequence. A manually traced outline isolates the bear. The open mesh is textured from one reference image.*

## What worked

On eight overlapping views of **TUM Freiburg 1 desk**, DUSt3R had the best surface F1. COLMAP had the smallest camera-position error. Fusion improved on CPU stereo but lost coverage where classical geometry offered little support.

| Method | Points | Mean nearest reference distance | Coverage at 5 cm | F1 at 5 cm |
|---|---:|---:|---:|---:|
| Sparse COLMAP | 1,575 | 31.5 mm | 21.1% | 34.3% |
| CPU stereo | 154,440 | 34.4 mm | 20.2% | 32.3% |
| DUSt3R | 328,789 | 15.5 mm | 50.8% | 66.6% |
| Hybrid | 269,644 | 26.3 mm | 36.1% | 51.3% |

Only RGB images entered reconstruction. Motion capture provided the 220.245 mm endpoint distance for scale and the initial pose for alignment. Position RMSE on the six interior views was **11.7 mm for COLMAP and 14.0 mm for DUSt3R**. The geometry reference comes from Kinect depth.

The wider clip registered only two COLMAP views. In the four-frame blur test fusion rejected conflicting trajectories. The [full study](results/study.json) includes the failed case. These overlapping clips represent one scene. The table records the earlier stereo implementation, before vertical matching and reverse disparity checks were added.

## Pipeline

1. **Prepare** ordered photos or sample video frames with OpenCV.
2. **Estimate** camera poses and landmarks with PyCOLMAP. Rectify overlapping pairs and compute dense stereo on the CPU.
3. **Predict** dense geometry with a pretrained DUSt3R model and optimize global alignment.
4. **Fuse** the two coordinate frames using shared camera rotations and centres. Filter unsupported predictions, blend nearby points and downsample into voxels.
5. **Recover scale** from a measured camera baseline or a stationary ArUco marker. Marker recovery has synthetic validation only.
6. **Inspect** the result in an offline 3D viewer or export PLY and textured OBJ files.

## Separate experiment · calibrated silhouettes and RGB-D

![Depth check on the reconstructed Teddy mesh](results/teddy-depth.png)

Six manually traced silhouettes and known camera poses produced a closed visual hull. Four Kinect maps refined its geometry. Across 62,751 samples from two reserved depth maps, mean distance to the nearest mesh vertex fell from **29.2 to 11.7 mm**. Both hulls used the corresponding RGB silhouettes. This result measures visible geometry only. The chair hides the back.

The screenshot shows a separate vertex check. Green indicates agreement within 20 mm, red indicates larger differences and grey indicates untested areas. [Depth measurements](results/teddy-validation.json) · [Dino ring example](results/dino.png) · [Dimension check](results/dino-dimensions.json)

## Quick start

Python 3.11 and Windows PowerShell. This synthetic example runs without model weights or a CUDA GPU.

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -m unittest -v test_project
& $py demo.py
& $py workflow.py demo/input runs/first --mode sfm --count 8 --reference baseline --length 0.84
Invoke-Item runs/first/result/view.html
```

Use a new output directory for each run. The 0.84 m baseline applies only to the synthetic example. For a desktop session, open **Studio.bat** and select **sfm** or **dense**. The learned and hybrid modes need the [separate DUSt3R environment](GUIDE.md). Orbit uses calibrated inputs.

## Sources and scope

- [COLMAP](https://github.com/colmap/colmap) and [NAVER DUSt3R](https://github.com/naver/dust3r). The pretrained model and external repositories are excluded. Review upstream terms, including DUSt3R’s noncommercial restrictions.
- [TUM RGB-D benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset), Sturm et al. (2012). Desk and Teddy results and preview imagery. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The images are shown alongside reconstructed geometry.
- [Middlebury Multi-View Stereo](https://vision.middlebury.edu/mview/data/), Seitz, Diebel, Scharstein, Curless and Szeliski. Dino Sparse Ring.
- [Château de Sceaux](https://github.com/openMVG/ImageDataset_SceauxCastle), photographs by Pierre Moulon (2012). [Camera agreement results](results/castle.json).

The project uses existing reconstruction libraries and pretrained weights. Its implementation focuses on integrating the pipelines, filtering and fusing geometry, recovering scale and evaluating failure cases on CPU hardware.
