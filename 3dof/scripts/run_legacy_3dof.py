"""Read-only checks for the moved 3DOF tree."""
from pathlib import Path
def check(root):
    required=[root/"src",root/"configs",root/"data/raw/mp3d/data/output/pose_test.txt",root/"data/processed/mp3d_dev500/split.json",root/"outputs/LiePoseGS/step13/core_v1/experiments/noise0_seed0_E3/best_val.pt",root/"outputs/PoseEncoder_Pretrain/step12/step12_frozen_interface.pt"]
    failed=[str(p) for p in required if not p.exists()]
    link=root/"data/processed/deep_lie_single_scene/layout_placeholder/scene_single"
    print("ROOT",root);print("REQUIRED",len(required)-len(failed),"/",len(required));print("MP3D_IMAGES",sum(1 for _ in (root/"data/raw/mp3d/data/output").glob("*.jpg")))
    if link.is_symlink(): print("LAYOUT_LINK",link,"->",link.resolve())
    for p in failed: print("MISSING",p)
    return not failed
