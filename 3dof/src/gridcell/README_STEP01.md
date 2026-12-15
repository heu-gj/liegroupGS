# Step01 CPU mathematical prototype

This file describes the implemented Step01 package. The adjacent original README.md is the unchanged Step00 design snapshot.

- `grid_cell_3d.py`: reversible TRAIN-only normalization; fixed physical frequencies; cos/sin position features; analytical position derivatives and translation actions/generators. Three scales produce 36 features and have zero learned parameters.
- `rotation_encoding.py`: SO(3) validation, Exp/Log/geodesic/relative rotation and continuous `row_major_vec(R)/sqrt(2)` features (9 dimensions).
- `grid_pose_encoding.py`: independent position/rotation branches, 45-dimensional pose feature and right-local omega-v Jacobians.
- `se3_interface.py`: read-only use of the frozen full SE(3) math; explicit historical twist permutation; complete inverse/compose/relative/Adjoint/right-update operations.

World is Y-up; camera is OpenCV; T is camera-to-world; right update is `T @ Exp([omega,v])`, with meters and radians. A zero local cross block of this independent feature map does not remove finite SE(3) coupling. Fixed finite frequencies are NOT a full SE(3)-equivariant linear representation. The three scales have proportional local metrics; only their finite-distance responses differ. No training result or superiority over ordinary Fourier encoding is claimed.

Load the frozen JSON from `/shares2/zhangqun/LiePoseGS/configs/gridcell_se3/step01_prototype/fixed_frequency.json`, construct `GridCell3D.from_config(config)`, then `GridPoseEncoding(grid)`. Add `/shares2/zhangqun/LiePoseGS/src` to Python's import path. The normalizer is serialized in this config, not separately fitted from validation/test or inferred from a bare PyTorch state_dict. CPU only for this stage; use `-B`/`PYTHONDONTWRITEBYTECODE=1` to preserve historical directories.

Report: `/shares2/zhangqun/LiePoseGS/outputs/GridCell_SE3/step01_prototype/step01_report.md`. No Step2 or training is authorized by the prototype's implementation tests.
