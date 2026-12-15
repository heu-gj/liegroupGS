# Geometry and coordinate conventions

All saved research poses are column-vector `T_c2w` matrices in a canonical world with +Y up. OpenCV camera axes are +X right, +Y down, +Z forward. A point is projected as `u_h = K * inverse(T_c2w) * X_world` and `u = u_h.xy / u_h.z`.

The existing Replica Ptex mesh loader introduces a +90 degree X rotation, whereas the shipped navmesh stays in its original frame. The measured render bounding box is `[-2.00562,-3.15369,-1.16887] .. [2.39439,1.85613,1.82299]`; the navmesh bounds are `[-2.00562,-1.16887,-1.85613] .. [2.39439,3.42299,3.15369]`. Setting stage metadata up/front alone does not remove Ptex's rotation in this installation.

The capture script therefore applies an explicit fixed registration:

```text
A = T_sim_from_canonical_world = Rx(+90 degrees)
T_sim_sensor_gl = A * T_canonical_sensor_gl
T_canonical_cv = inverse(A) * T_sim_sensor_gl * diag(1,-1,-1,1)
```

Navmesh sampling, camera height, shortest paths and saved world poses use the canonical frame. Only simulator state uses the registered frame. RGB and depth sensors share a zero extrinsic offset. `T_c2w_habitat_opengl` in the manifest denotes the returned sensor pose after bringing it back to the canonical world, before OpenCV axis conversion. The fixed A is stored as `T_sim_from_canonical_world`.

Habitat depth is camera-forward Z depth. The centre of pixel `(row=v,col=u)` is backprojected using `[u+0.5,v+0.5,1]`. The saved K uses `fx=fy=width/(2*tan(hfov/2))`, `cx=width/2`, `cy=height/2`. Actual successive-view depth consistency validates this convention. Synthetic gsplat tests independently validate projection direction and Gaussian pixel centroid.

Core pose optimization never uses Euler angles. For `xi=[rho_x,rho_y,rho_z,phi_x,phi_y,phi_z]`, rho is in metres and phi is a rotation vector in radians. The retraction is `T_new = T_current * Exp(xi)`: a right-multiplied local-camera increment. A persistent Adam optimizer supplies tangent steps; increments are reset to zero after retraction. Accumulated correction relative to the noisy initialization is clipped in tangent norm to 0.20 m / 20 degrees. No ground-truth camera target appears in this update.

SO(3) Exp uses sinc and small-angle series. Log uses a best-conditioned quaternion branch to handle rotations near pi. Log returns the principal branch; exactly pi has an unavoidable axis-sign ambiguity and is not claimed to be globally smooth. Tests check matrix round trips at pi and gradients away from that discontinuity.
