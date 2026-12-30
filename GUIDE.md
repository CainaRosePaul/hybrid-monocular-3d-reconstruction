# Hybrid monocular reconstruction

[Research brief (PDF)](results/benchmark.pdf) · [Study data](results/study.json) · [Printable scale marker](marker.png)

Reconstruct a static scene from ordered photographs or video on Windows with Python 3.11. The desktop app offers sparse COLMAP, CPU stereo, DUSt3R and hybrid fusion. Outputs include a colored binary PLY point cloud, camera poses, NumPy arrays, an offline interactive viewer and JSON statistics. No cloud account is required.

## Run locally

Double-click **Studio.bat** after setup. Choose Photos or Video, select a method and start with eight frames. After preparing the TUM clip, select runs/desk8/frames, hybrid, baseline and 0.220244672256146 metres. This value applies only to that eight-view sequence. Each job gets a timestamped folder under runs. The result folder contains the final cloud.ply and view.html. A sibling log records progress. Intermediate folders remain available if a later stage fails.

For unscaled output choose none. For baseline, measure the straight-line distance between the first and last camera centres. For marker, print marker.png flat, measure the outer black square in metres, keep it still and visible in multiple views, and enter its side length. The detector triangulates corners of ArUco 4x4_50 ID 0, checks reprojection and side consistency, and infers scale. Marker mode requires COLMAP. Its validation used synthetic images only. Check a second known distance before relying on physical measurements.

Equivalent terminal commands from the project root:

    .\.venv\Scripts\python workflow.py photos runs/example --mode hybrid --count 8
    .\.venv\Scripts\python workflow.py clip.mp4 runs/tagged --mode hybrid --reference marker --length 0.10
    .\.venv\Scripts\python -m unittest -v test_project

Use a fresh destination each time. Keep a fixed focal length, high overlap, a stationary scene and lateral motion. Launching the learned or hybrid mode requires the separate .learn environment and upstream model described below.

## How fusion works

1. COLMAP estimates camera intrinsics, poses and landmarks. OpenCV rectifies adjacent registered views and computes horizontal SGBM disparities. Vertical and severely distorted pairs are skipped. A point needs support within three voxels in a neighbouring stereo cloud. The voxel edge is the median sparse scene radius divided by 300.
2. Fit DUSt3R to the COLMAP frame using the mean relative camera rotation, ratio of centred trajectory norms and aligned centroids. Reject a relative position residual above 0.45.
3. Use stereo when it supplies more points than sparse SfM, otherwise use sparse landmarks. Blend nearby learned points 65/35 with their classical neighbours. Discard learned samples farther than 12% of the scene radius from support and reject runs retaining under 10%. Merge and voxel-sample both clouds. These are engineering heuristics, not calibrated confidence estimates.
4. Scale the output and all camera translations together. The final model is a point cloud. No watertight mesh is inferred.

## Reproduce the research brief

Follow the environment and TUM benchmark setup below first. Then run the following once in fresh output folders. For plotting install matplotlib 3.10.0 in the plotting environment. Study scripts reuse existing stage outputs. Use new folders or archive old runs when changing inputs.

    $py = ".\.venv\Scripts\python.exe"
    & $py fusion.py runs/desk8 dense
    & $py fusion.py runs/desk8 hybrid
    & $py metric.py score dense
    & $py metric.py score hybrid
    & $py study.py
    & $py score_study.py
    python figures.py

![Benchmark results](results/benchmark.png)

The four-frame study selects indices 0, 2, 5 and 7 from the eight-view benchmark. It uses Gaussian blur (sigma 3 pixels) and a moving additive Gaussian highlight (peak 320, sigma 75 pixels) as separate stress tests. All runs share the eight-view reference. The blurred hybrid run failed the trajectory check and is marked with a cross. Simulated glare does not reproduce physical specular reflection. Stage runtimes exclude prerequisites and should not be read as end-to-end comparisons.

On the separate castle dataset the two usable stereo pairs yielded just 277 supported points. Fusion selected sparse landmarks instead and produced 121,933 points. No metric truth is available there. This is a useful failure case for wide baselines.

## Installation and individual commands



Python 3.11, Windows PowerShell. On a fresh checkout run:

    python -m venv .venv
    .\.venv\Scripts\python -m pip install -r requirements.txt

## Local CPU example

    $py = ".\.venv\Scripts\python.exe"
    & $py demo.py
    & $py reconstruct.py prepare demo/input runs/frames
    & $py reconstruct.py sfm runs/frames runs/model --baseline 0000.png 0007.png 0.84
    Invoke-Item runs/model/view.html

Use fresh output directories for each command. The demo uses eight synthetic views with a known camera displacement of 0.84 m between endpoints. It tests geometry and software integration only.

## Your own scene

    & $py reconstruct.py prepare photos runs/object --count 12
    & $py reconstruct.py sfm runs/object runs/object-sfm

Replace photos with a video path or a folder of sequentially named JPEG/PNG images. Use one fixed lens, consistent resolution, a stationary textured subject, diffuse light and overlapping views. Move around the subject. Avoid rotating in place. Preparation samples evenly by index and caps the long edge at 1200 px. Use these same frames for both methods.

Each reconstruction writes cloud.npz (xyz and rgb), poses.json (camera-to-world matrices keyed by prepared filename), stats.json and an offline interactive view.html. Timing covers reconstruction including model loading, excluding preparation and export. Cache the checkpoint before timing. SfM keeps the largest registered component.

## Metric evaluation

    & $py reconstruct.py evaluate runs/object-sfm runs/scored --baseline 0000.png 0011.png 0.30 --transform alignment.txt --reference surface.xyz --truth cameras.json --threshold 0.01

Replace 0.30 with the measured straight-line distance in metres between the two registered camera optical centres. Omit all options to preserve arbitrary units. Scale alone does not align coordinate systems. Supply a whitespace-separated rigid 4x4 matrix mapping scaled reconstruction to reference coordinates, estimated from independent landmarks. Omit it only for already aligned frames. Reference and truth are independently optional. Use whitespace XYZ in metres and the same JSON pose convention as poses.json (OpenCV camera axes). Score raw runs separately for each alignment.

Mean error averages nearest reference distances. Precision and completeness measure fractions within threshold in each direction. Pose metrics use shared names only. Crop to the same visible area and sample reference surfaces uniformly before scoring. Report registration failures alongside scores. Compare 5, 10 and 20 views per scene under textured, low-texture, reflective and narrow-baseline conditions. Report sparse results separately from dense coverage.

## Optional backends (CUDA MVS untested)

For MVS use a CUDA-enabled COLMAP CLI on PATH and install plyfile in the environment. Run the sfm command with mvs in its place. See https://colmap.github.io/faq.html

For DUSt3R use a separate environment with the official dependencies and PyTorch from https://github.com/naver/dust3r including its recursive submodules. Install scipy, plotly and opencv-python there. Follow the upstream model and dataset license terms.

    git clone --recursive https://github.com/naver/dust3r.git
    $env:PYTHONPATH = (Resolve-Path dust3r).Path
    python reconstruct.py dust3r runs/object runs/learned --device cuda

Use --device cpu for a small trial with 3 to 5 prepared frames. Without local weights the adapter attempts a Hugging Face download. It uses 224 px inputs, batch size one and local image pairs. No image upload is configured.
## DUSt3R on CPU

The eight-frame CPU run took 538 s and retained 401,278 points. Its intermediate camera position RMSE was 762 mm compared with 0.36 mm for sparse COLMAP. The learned trajectory failed on this synthetic scene. Do not use this cloud for measurements.

The .learn environment uses the system Python 3.11 CPU build of PyTorch. The project automatically discovers the recursive NAVER checkout in dust3r and its local 224.pth checkpoint. Run from the project root using a fresh destination.

    .\.learn\Scripts\python reconstruct.py dust3r runs/frames runs/learned-demo --baseline 0000.png 0007.png 0.84
    Invoke-Item runs/learned-demo/view.html

For new images, use the prepare command above, then:

    .\.learn\Scripts\python reconstruct.py dust3r runs/object runs/object-learned

Never reuse the synthetic baseline for a real capture. Without a measured baseline the output units are arbitrary. The viewer samples up to 80,000 points. cloud.npz keeps all points above the upstream confidence threshold of 3.

For a fresh setup, create a Python 3.11 venv named .learn and install requirements-learn.txt. Clone NAVER recursively as above, check out 4c24a6ebf04809f2cfe59915e51779c8984aaa40 and run git submodule update --init --recursive inside dust3r. Download only the trusted official checkpoint, since upstream PyTorch loading executes serialized code.

    curl.exe -fL -o dust3r/224.pth https://download.europe.naverlabs.com/ComputerVision/DUSt3R/DUSt3R_ViTLarge_BaseDecoder_224_linear.pth

DUSt3R code and weights are subject to upstream noncommercial license terms. See dust3r/LICENSE and the upstream README.

Run python compare_demo.py to check demo/run and demo/learned. The comparison uses the known 840 mm endpoint distance for scale and measures the six intermediate camera centres against evenly spaced positions on the endpoint line. It cannot measure absolute orientation or surface accuracy. Point counts differ by design between sparse feature triangulation and dense per-pixel predictions.

## Real photographs · Château de Sceaux

Source: [openMVG ImageDataset_SceauxCastle](https://github.com/openMVG/ImageDataset_SceauxCastle), photographs © 2012 Pierre Moulon, revision fde7f5faba555e3c54700477c304488613346a19. The local run uses 100_7100.JPG through 100_7110.JPG at intervals of two. Keep the source photos and derived files local. To reproduce in a fresh workspace:

    git clone --depth 1 https://github.com/openMVG/ImageDataset_SceauxCastle.git runs/castle/source
    .\.venv\Scripts\python reconstruct.py prepare runs/castle/source/images runs/castle/frames --count 6
    .\.venv\Scripts\python reconstruct.py sfm runs/castle/frames runs/castle/sfm
    .\.learn\Scripts\python reconstruct.py dust3r runs/castle/frames runs/castle/learned
    .\.venv\Scripts\python compare_castle.py
    Invoke-Item runs/castle/index.html

Both methods estimate their own camera parameters. COLMAP uses images up to 1200 px on the long edge. DUSt3R uses its standard 224 px crop. Times include model loading and reconstruction, excluding preparation and HTML export. The source supplies intrinsics but no metric baseline, reference poses or reference surface. For each method, divide camera-centre distances by the largest separation among shared cameras. Report the mean absolute difference in these fractions as percentage points. For each pair compare relative camera orientations via the rotation angle between them, then take the median. These measures assess agreement only. Dense and sparse point counts cannot establish surface completeness.

## Metric benchmark · TUM Freiburg 1 desk

[Dataset and calibration](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats) · [Sturm et al., IROS 2012](https://www.cvg.cit.tum.de/_media/spezial/bib/sturm12iros.pdf)

Fresh run from PowerShell after installing both environments:

    New-Item -ItemType Directory -Force runs
    curl.exe -fLsS -o runs/desk.tgz https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_desk.tgz
    $py = ".\.venv\Scripts\python.exe"
    & $py metric.py prepare
    & $py reconstruct.py sfm runs/desk8/frames runs/desk8/sfm
    & .\.learn\Scripts\python reconstruct.py dust3r runs/desk8/frames runs/desk8/learned
    & $py metric.py score sfm
    & $py metric.py score learned
    & $py metric.py report
    Invoke-Item runs/desk8/comparison.html

Only RGB frames enter reconstruction. We first tested indices 18 to 67 in steps of 7 (zero-based). COLMAP recovered 2/8 cameras and 9 points, so we could not score its full trajectory. DUSt3R produced 8 poses, 43.2 mm intermediate position RMSE and 47.2% F1. To repeat that trial append --wide to prepare and score, substitute runs/metric for runs/desk8 and skip the paired report.

For the follow-up we chose a higher-overlap clip, indices 58 to 79 in steps of 3. Both methods recovered 8/8 views. These clips overlap and are not independent trials. CPU workloads overlapped, so elapsed times should not be compared.

| Metric | Sparse COLMAP | DUSt3R |
|---|---:|---:|
| Intermediate position RMSE (mm) | 11.7 | 14.0 |
| Mean orientation error (degrees) | 0.745 | 0.661 |
| Mean nearest reference distance (mm) | 31.5 | 15.5 |
| Precision at 50 mm | 91.2% | 96.8% |
| Completeness at 50 mm | 21.1% | 50.8% |
| F1 at 50 mm | 34.3% | 66.6% |

Motion capture is interpolated at image timestamps using linear translation and spherical rotation interpolation. The measured first-to-last distance (220.245 mm) fixes scale. The first pose fixes orientation and origin. Only the six interior poses contribute to trajectory errors. No fit to reference surfaces is performed.

Each nearest Kinect depth frame is back-projected at its own timestamp using Freiburg 1 RGB calibration and 5000 depth units per metre. Zero depths are excluded. The pooled reference retains one sample per occupied 1 cm voxel. Precision counts reconstructed points within 5 cm of a reference sample. Completeness reverses the query. These full-frame scores include depth noise, occlusions, missing returns and the effect of DUSt3R cropping. Raw point density affects both metrics. This compares sparse SfM with learned geometry on one scene, without dense COLMAP MVS. The interactive overlay subsamples clouds for display only.

## Textured surface viewer

After preparing the nine named images as 0000.png through 0008.png and copying annotations/subject.json to datasets/Teddy-Front, open Studio.bat, choose datasets/Teddy-Front, dense, 9 frames, baseline, 0.26442254460577935 metres. This specific sample uses TUM Freiburg 1 teddy RGB indices 1230, 1235, 1240, 1245, 1250, 1260, 1270, 1280 and 1290. The baseline uses motion-capture endpoint positions. The scene was selected manually, and subject.json contains a hand-drawn polygon in original image pixels for 0004.png. Other folders default to the full central registered view. If subsampling skips the annotated view, the outline is unused.

Dense and hybrid Studio jobs now also run surface.py. The updated CPU matcher supports vertical and horizontal rectification, skips of one frame and reverse disparity validation. The historical benchmark numbers above apply to the earlier adjacent horizontal matcher. The surface stage estimates fresh reference-view depth from RGB with plane sweep using COLMAP poses and cloud depth bounds. It rejects inconsistent depths, interpolates small gaps, smooths and triangulates. It is a separate estimate from the PLY, not a watertight mesh of all cloud points. The back is unobserved. Accuracy of the mesh has not been measured. Insufficient depth support falls back to the cloud.

View result/view.html in a WebGL 2 browser. Drag to rotate and use Shape to inspect geometry without the photo. The OBJ is in a centred camera-relative frame, with Y up. Import surface.obj with surface.mtl and texture.png together. The original points remain in points.html and cloud.ply.

## 360° inspection with calibrated silhouettes

For the Teddy example, download the [TUM Freiburg 1 teddy archive](https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_teddy.tgz) as runs/teddy.tgz. Extract its timestamped RGB PNGs and groundtruth.txt directly into runs/teddy. Run prepare_orbit.py with the classical environment. The reference outline is provided in annotations/subject.json.

In Studio select Photos, use datasets/Teddy-Orbit or datasets/dinoSparseRing, choose orbit and leave scale at none. Orbit reads the supplied calibration and uses every selected silhouette regardless of the Frames setting. It does not estimate poses from arbitrary photo folders. The viewer supports rotation, rear inspection and a colour coverage map. The exported GLB stores per-vertex colour.

    .\.venv\Scripts\python workflow.py datasets/Teddy-Orbit runs/new-bear --mode orbit
    .\.venv\Scripts\python workflow.py datasets/dinoSparseRing runs/new-dino --mode orbit

For the TUM Freiburg 1 teddy sample, prepare_orbit.py uses the sorted RGB files and groundtruth.txt in runs/teddy plus the original front contour from annotations/subject.json. It writes the six selected frames, hand-traced outlines and interpolated motion capture calibration. The chair occludes the rear. The hull closes that region by inference. No depth images are used. For the [Middlebury Dino Sparse Ring](https://vision.middlebury.edu/mview/data/) example extract the [dataset archive](https://vision.middlebury.edu/mview/data/data/dinoSparseRing.zip) under datasets. Credit to Seitz, Diebel, Scharstein, Curless and Szeliski. The capture has 16 photos, of which 15 appear on the authors' good silhouette list.

orbit.py projects a 144-cubed voxel grid into the silhouettes, discards conflicting samples, keeps the largest connected component and smooths before marching cubes. View-angle and depth tests select colours. Nearby samples fill gaps. Coverage indicates colour sampling only. Every surface is estimated, with limited support for concavities, occlusions and undersides. The models are centred and reoriented in metres. Watertightness does not establish dimensional accuracy. The monocular benchmark and the calibrated hull demonstration are separate experiments.

## Optional Teddy depth refinement and audit

Run fetch_depth.py with the original runs/teddy.tgz and timestamped RGB files under runs/teddy. Then run .\.venv\Scripts\python refine_teddy.py. The experiment writes runs/orbit/teddy-depth, separate from the RGB-only result. Four measured depth maps carve empty space. Two additional maps check the result, while their RGB outlines are still used in both reconstructions. The pooled scores measure distance from interior depth samples to the nearest mesh vertex. These do not measure error over the full mesh.

The viewer uses a separate per-vertex check. It compares projected depth to the closest agreeing reserved observation. Green indicates agreement within 20 mm, red indicates larger differences and grey indicates no check. The hidden back remains inferred. Dino dimensions are checked against the Middlebury README box along the source axes after undoing the display rotation.
