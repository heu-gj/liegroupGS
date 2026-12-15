# LiePoseGS 6DOF workspace

6DOF-1 establishes a complete SE(3) camera and gsplat PO-3DGS pilot on one Replica office_0 scene. All code, generated data, caches and results are independent of the frozen `../3dof/` archive.

- [Formal results](results/replica_6dof_baseline_v1.md)
- [Result CSV](results/replica_6dof_baseline_v1.csv)
- [Configuration](configs/replica_6dof_baseline.yaml)
- [Coordinate conventions](docs/coordinate_conventions.md)
- [Evaluation protocol](docs/evaluation_protocol.md)
- [Reproduction](docs/reproduction.md)

Accepted capture: 300 RGB-D frames / 20 trajectories, split 210/45/45. Camera pose is complete 3D translation plus SO(3); optimization uses six-dimensional right-local Lie increments and full 4x4 transforms. `[x,z,yaw]` is not used.

The formal single-seed E0/E1/E2 pilot uses matched shared RGB-D Gaussian initialization and reports separate training-camera correction and oracle-camera test rendering. It does not solve unknown-pose reconstruction. The first capture is retained as rejected coordinate/clearance evidence; training uses the validated v2 dataset.

No 6DOF Deep Lie, Pose Encoder or confidence-adaptive model has been trained. Future module reuse must respect the full-SE(3) convention and a fresh dataset/model validation contract.
