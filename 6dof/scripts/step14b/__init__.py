"""Step14A-S post-Pilot review and a separate, opt-in matched Pilot."""
from pathlib import Path

from step14a.assets import require, sha
from step14as import NAME as PREVIOUS

NAME = "step14B_matched_pose_correction_v1"
ROOT = Path(__file__).resolve().parents[2]
SOURCE = "2d11daac6731a8227c893be8f98bb4e3f3b4b9cd"
OLD = ROOT/"results"/PREVIOUS/"pilot"


def verify_archive():
    for name, expected in LOCKS.items():
        require(sha(OLD/name) == expected, f"Step14A-S record changed: {name}")


LOCKS = {
    "../radius_ablation/frozen_scales.json": "abb26e4b0e71cc93f2631994d1f3d2ee5020cbab000c236935547e9a19a16545",
    "B1_pilot_training.csv": "cb041af41aa620021ec1481863636d7a865ce407432e555e67f06ef4a2d7f447",
    "B1_smoke_training.csv": "a8f5020eaa0526893957899b7f93af4f9f7322aca228a194890f7aa1b87f1575",
    "B2_pilot_training.csv": "10ad2026a880f23a6ac6227c2520ad4f8b741eee093886ad5acd797ef702d4f7",
    "B2_smoke_training.csv": "7958c5af5de2e61fdba10807e80c93ac74b23b21c5b002fa92178deeb73cdc16",
    "B3_pilot_training.csv": "863e99eaeaf1a671bfa4586637e727c5616102088aa42e922df7ab9129c4536f",
    "B3_smoke_training.csv": "dd130a20fe61a433604f9b62759bbe611a83fa7404e93a9eedf0db8a1e264b26",
    "cache_train.json": "6e01bdcfe9725fbf3494d636db4d861f90f4b5ed2413da464e7b3021e6bb49ff",
    "cache_val.json": "e96446c043cb5c397e34dc20061026371fafc8569a100dc325a78a291c75887a",
    "correction_checkpoint_manifest.json": "ed07b73381421de2ad577bd13d9be40f9fa5302e27e2ebe94c96c5c779e730d9",
    "correction_protocol.json": "2c18dd0493cbac3856cfb96953c089eab40ffd01549dc91775de5e948a0d2f5d",
    "d1_receipt.json": "ba6790404b3e1faa5a1f5ffdaed644b5ef93607366cb64767c51e78d23c391bb",
    "decision.json": "1db5255c909b22fc9b9794811296a44f29c8f30e01a3ca53cadaecd7e625ca68",
    "diagnosis.md": "d41d6bded26c4d07aca093f12b657ed5e4bd7e02d2f1c383c48be94c95ab54f5",
    "equivariance_audit.json": "32b999b8a5781acf59f39d0f005edaffceabbeeb21aab1153c8f490f4681b7ee",
    "frozen_pose_manifest.json": "e5622c0f9ff42c2f257b50fe36f2af872f305b4e3568a495c30fddcd5e706c4d",
    "frozen_scale_model.json": "1613cdbd7be0077575ae8abb98a6d7562b515fe93882b1d1b7735a20224f2fc7",
    "multihorizon_rpe.csv": "3c78aea1c5da7d58edd4e4909278a6bcf497c664012e91ffdf28259de6c13f29",
    "nested_cv.json": "f90b6a5be42cf8a1a771fe8cbfddb4078a10a7bcb1d619c76c00b4414f6a86f4",
    "paired_comparison.csv": "fbacbb77fa6967413e2223da3bd58b1eca7a1eab26daf327faefcbc2444c39d7",
    "paired_rpe.csv": "f5542607c1701ab8bb45fbf789fd60e5a8a3415f40455fc8193f0a0e069c8384",
    "per_frame_radius_replay.json": "64017f741717bba3c3ca5d2798aa5b8305ca1ecec12943460ec060cd8df85725",
    "pilot_metrics.json": "232ee9917827bd36e13e05697451249540e8bfd690495e3283f3f9051285bb03",
    "protocol.json": "b89df54dff7908b504c8f0af8c68a8260fbce7bf91492a22317881f976415bb8",
    "radius_val_frames.csv": "24512fb626491695532d1b1b9cfcb86337a7a2dc91bcef909a732ae5befca29e",
    "scale_oof.csv": "14d63dd53dc201da08c55d875015840d36c187dba76ffd31820a69b833905944",
    "scale_predictions.json": "31968eaa915dc85ee5a19168e57929160bcc98063bd5672fc077177268a5579e",
    "scoring_summary.json": "c9e847e06ecff82447850d1c9f955708b98afa064929199c5f2ad831071b92ea",
    "smoke_metrics.json": "5c4b5d4ba472438ed36c85405e30631dbb748e63177fa387b924c905a1b852d5",
    "train_pose_metrics.csv": "eed762315b74f31d3bd7fbbe12a7cd80a2ee96613f0eb806c760bff3c5de3823",
    "train_scale_gate.json": "69cc8f1fee8ecdb7ac1acedd4b7d49d9d37a6db7034a5abcd3a6c0d7d8f634c7",
    "trajectory_stability.csv": "9ef3420559d49c71865f35dde5bd7aa8725536f1d8baf386d69b17f9862d772a",
    "val_pose_metrics.csv": "1450a1b83c0052d49bac897d12617ec1b5d5efcde3a22fbaf8d823f4eb0129a3",
    "vggt_features.csv": "888a1ae1dea038a9bb23ce61c7e1c9888dbe58a78e6f8901348b61cd92b5ce83",
}
