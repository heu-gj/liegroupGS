# Step5A diagnosis

## Decision: A — RGB-D Pose Graph passed

The RGB-D observations were frozen before train/validation GT poses were loaded. GT was used only for post-hoc scoring and first-frame evaluation alignment; it did not affect matching, PnP, edge acceptance, weights, chain integration, or graph optimization. Test data was not loaded.

### Observation quality

- Accepted edges: 619/663 (train 508, validation 111).
- Validation offset-1 valid fraction: 100.00% (gate: at least 80%).
- Validation largest connected components: [15, 15, 15] frames out of 15.
- All-offset validation relative-pose RMSE: 52.581 mm / 1.231°.

### Chain versus pose graph (validation trajectory macro average)

- Translation ATE RMSE: 0.096809 m → 0.069179 m (+28.54% improvement).
- Rotation ATE RMSE: 2.323321° → 1.742414° (+25.00% improvement).
- Benefit gate: PASS; one metric must improve at least 5% and the other may degrade by at most 2%.

The gain is not uniform: validation `traj_019` has a small translation ATE degradation. Adjacent-frame RPE worsens by 6.43% in translation and 23.28% in rotation, while endpoint drift improves. The graph therefore reduces accumulated global drift but does not improve every local relative motion.

Three training chains are incomplete under the strict offset-1 integration rule: [{'trajectory_id': 'traj_000', 'recovered_frames': 14}, {'trajectory_id': 'traj_004', 'recovered_frames': 9}, {'trajectory_id': 'traj_009', 'recovered_frames': 1}]. They remain reported and are not repaired with GT. The validation decision is unaffected because all three validation chains recover 15/15 frames.

### Interpretation

The physical conclusion is limited to this pre-registered office_0 pilot. Edge measurement quality, graph connectivity, and pose-graph observability are reported separately. A lower optimizer residual alone is not treated as better trajectory accuracy. This result does not establish cross-scene generalization and does not evaluate Deep Lie or 3DGS.

### Next step under the locked decision rule

- A: proceed to Step5B with exactly these frozen RGB-D edges and physical optimizer as P0.
- B: retain the physical baseline and study redundancy/noise structure before any Deep Lie joint experiment.
- C: repair only the failing observation stage before continuing.

The selected outcome is **A**. No next-stage experiment was started.
