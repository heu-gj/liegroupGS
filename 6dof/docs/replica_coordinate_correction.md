# Replica coordinate correction and rejected capture

The first 300-frame capture used navmesh coordinates directly as Habitat simulator coordinates. Actual camera previews revealed that the Ptex render scene was rotated relative to the supplied navmesh. Six-direction depth audit also rejected 44/300 positions. This capture is retained as `data/processed/replica_office0_6dof_v1/` and is excluded from every training run.

The initial code attempted `cast_ray` checks; this Habitat build has no Bullet physics implementation, so those calls provided no collision evidence. Their claim is superseded by the retained rejection report. Corrected capture uses actual sensor depth in six world-axis directions and rejects a trajectory if any frame has less than 0.12 m clearance. An independent post-capture audit confirms all accepted v2 positions exceed 0.10 m. These finite-FOV depth checks are not claimed to be an exhaustive swept collision-volume test.

Changing only the local stage up/front attributes did not remove the Ptex loader's rotation. The final correction is an explicit Rx(+90 degrees) registration between canonical navmesh world and Habitat render world. See `coordinate_conventions.md` and the saved registration matrix. No upstream Replica asset, navmesh, or 3DOF file was edited.

The accepted dataset is `data/processed/replica_office0_6dof_v2/`. It is a new capture, not a rewrite of the failed one. The failed audit and gallery are retained under `outputs/replica_6dof_baseline_v1/validation/rejected_dataset_v1/`.
