"""TRAIN RGB-D edges and frozen DeepLie constraints for the Step7A pilot."""

import torch

from common import sha
from src.cameras.se3 import inverse, se3_log, update_pose
from step6C3_2_c2_paired_baseline_v1.shared import read, require


class Observations:
    def __init__(self, folder, train, device):
        path = folder / "observations/rgbd_edge_manifest.json"
        lock = read(path.with_name("observation_lock.json"))
        manifest = read(path)
        require(sha(path) == lock["manifest_sha256"] and lock["frozen_before_GT_evaluation"]
                and not manifest["GT_loaded"] and not manifest["test_loaded"], "Unexpected Step5A edge archive")
        edges = [e for e in manifest["edges"] if e["split"] == "train" and e["accepted"]]
        self.set_edges(train, device, edges, sha(path), "Step5A frozen RGB-D feature matching and PnP",
                       sum(row["split"] == "train" for row in manifest["attempts"]))

    def set_edges(self, train, device, edges, manifest_sha, source, candidates):
        lookup = {frame["frame_id"]: n for n, frame in enumerate(train.frames)}
        require(edges and all(not e["GT_used"] and e["edge_weight"] == 1.0 for e in edges),
                "TRAIN edges must be uniformly weighted RGB-D observations")
        require(len({edge["edge_id"] for edge in edges}) == len(edges), "Duplicate TRAIN edges")
        for edge in edges:
            for field in ("frame_i", "frame_j"):
                frame = train.frames[lookup[edge[field]]]
                require(frame["trajectory_id"] == edge["trajectory_id"], "Edge trajectory mismatch")
        self.i = torch.tensor([lookup[e["frame_i"]] for e in edges], device=device)
        self.j = torch.tensor([lookup[e["frame_j"]] for e in edges], device=device)
        self.z = torch.tensor([e["T_ij_obs"] for e in edges], device=device, dtype=torch.float32)
        self.z_inverse = inverse(self.z)
        self.scale = self.z.new_tensor([0.05] * 3 + [torch.pi / 36] * 3)
        self.provenance = {
            "source": source,
            "manifest_sha256": manifest_sha,
            "train_candidates": candidates,
            "train_valid_edges": len(edges),
            "accepted_offsets": {str(k): sum(e["temporal_offset"] == k for e in edges)
                                 for k in sorted({e["temporal_offset"] for e in edges})},
            "cameras_with_edges": len(set(self.i.tolist()) | set(self.j.tolist())),
            "GT_used_for_edges": False,
            "edge_ids": [edge["edge_id"] for edge in edges],
        }
        self.provenance["train_rejected"] = self.provenance["train_candidates"] - len(edges)

    def geo(self, poses):
        observed_error = self.z_inverse @ inverse(poses[self.i]) @ poses[self.j]
        residual = se3_log(observed_error) / self.scale
        return torch.nn.functional.smooth_l1_loss(residual, torch.zeros_like(residual))

    def latent(self, poses, model, rms):
        return latent_loss(poses[self.i], poses[self.j], self.z, model, rms)

    def latent_at_observed_endpoints(self, ti, tj, model, rms):
        return latent_loss(ti, tj, self.z, model, rms)


def deeplie_residual(ti, tj, z, model):
    left = ti @ z @ inverse(ti)
    return model(tj) - model.action(left, model(ti))


def latent_loss(ti, tj, z, model, rms):
    residual = deeplie_residual(ti, tj, z, model)
    return residual.square().sum(dim=-1).mean() / (rms ** 2 + 1e-8)


class PoseConstraints:
    def __init__(self, edges, geo_weight=0., model=None, latent_rms=None, latent_weight=0.):
        self.edges = edges
        self.geo_weight = geo_weight
        self.model = model
        self.latent_rms = latent_rms
        self.latent_weight = latent_weight

    def description(self):
        return {
            "photo": "Historical E2 L1 and DSSIM",
            "geo": "Huber (unit threshold) of Log(Z^-1 T_i^-1 T_j) scaled by 0.05 m and 5 degrees",
            "latent": "Mean per-edge squared Euclidean DeepLie residual divided by TRAIN latent RMS squared + 1e-8",
            "lambda_geo": self.geo_weight, "lambda_latent": self.latent_weight,
            "train_latent_rms": self.latent_rms,
            "edge_manifest_sha256": self.edges.provenance["manifest_sha256"] if self.geo_weight else None,
            "GT_pose_used_in_loss": False,
        }

    def loss(self, photo, poses, delta):
        if self.geo_weight == 0:
            return photo, {}
        updated_poses = update_pose(poses, delta)
        geo = self.edges.geo(updated_poses)
        total = photo + self.geo_weight * geo
        terms = {"geo_loss": geo}
        if self.model is not None:
            latent = self.edges.latent(updated_poses, self.model, self.latent_rms)
            total = total + self.latent_weight * latent
            terms["latent_loss"] = latent
        return total, terms
