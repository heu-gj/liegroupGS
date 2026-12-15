"""Reader for the flat MP3D image and pose export used by LiePoseGS."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Dict, Iterable, Iterator, Optional, Tuple, Union

from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_ROOT = PROJECT_ROOT / "data" / "raw" / "mp3d" / "data" / "output"


@dataclass(frozen=True)
class CameraMetadata:
    width: int = 128
    height: int = 128
    fx: float = 64.0
    fy: float = 64.0
    cx: float = 64.0
    cy: float = 64.0
    camera_height: float = 1.8244

    def to_dict(self) -> Dict[str, Union[int, float]]:
        return asdict(self)


@dataclass
class MP3DFrame:
    image_id: int
    image_path: Path
    image: Optional[Image.Image]
    x: float
    z: float
    yaw_degree: float

    @property
    def pose(self) -> Tuple[float, float, float]:
        return self.x, self.z, self.yaw_degree


class MP3DDataset:
    """Read image ``i.jpg`` and pose row ``i`` as one indexed frame.

    The dataset is one-based: ``image_id=1`` maps to the first row of
    ``pose_test.txt`` and ``image_id=30000`` maps to the last row.
    """

    def __init__(
        self,
        raw_root: Union[str, Path] = DEFAULT_RAW_ROOT,
        pose_filename: str = "pose_test.txt",
        validate_images: bool = False,
    ) -> None:
        self.raw_root = Path(raw_root).expanduser().resolve()
        self.pose_path = self.raw_root / pose_filename
        self.camera = CameraMetadata()
        self._processed_frames: Optional[Dict[int, Dict[str, object]]] = None

        if not self.raw_root.is_dir():
            raise FileNotFoundError(f"MP3D raw directory does not exist: {self.raw_root}")
        metadata_path = self.raw_root / "metadata.json"
        if metadata_path.is_file():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            frames = metadata.get("frames")
            if not isinstance(frames, list) or not frames:
                raise ValueError(f"Processed MP3D metadata has no frames: {metadata_path}")
            self._processed_frames = {int(frame["image_id"]): frame for frame in frames}
            self._poses = tuple(
                (
                    float(frame["x"]),
                    float(frame["z"]),
                    float(frame["yaw_degree"]),
                )
                for frame in sorted(frames, key=lambda item: int(item["image_id"]))
            )
        elif not self.pose_path.is_file():
            raise FileNotFoundError(f"Pose file does not exist: {self.pose_path}")
        else:
            self._poses = self._load_poses()
        if validate_images:
            self.validate_mapping(check_images=True)

    def _load_poses(self) -> Tuple[Tuple[float, float, float], ...]:
        poses = []
        with self.pose_path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                fields = line.split()
                if len(fields) != 3:
                    raise ValueError(
                        f"{self.pose_path}:{line_number} must contain x z yaw"
                    )
                try:
                    pose = tuple(float(value) for value in fields)
                except ValueError as exc:
                    raise ValueError(
                        f"{self.pose_path}:{line_number} contains a non-numeric value"
                    ) from exc
                if not all(math.isfinite(value) for value in pose):
                    raise ValueError(f"{self.pose_path}:{line_number} contains a non-finite pose")
                poses.append(pose)
        if not poses:
            raise ValueError(f"Pose file is empty: {self.pose_path}")
        return tuple(poses)

    def __len__(self) -> int:
        return len(self._poses)

    def _validate_image_id(self, image_id: int) -> int:
        if isinstance(image_id, bool) or not isinstance(image_id, int):
            raise TypeError("image_id must be an integer")
        if self._processed_frames is not None:
            if image_id not in self._processed_frames:
                raise IndexError(f"image_id is not present in processed metadata: {image_id}")
            return image_id
        if image_id < 1 or image_id > len(self):
            raise IndexError(f"image_id must be in [1, {len(self)}], got {image_id}")
        return image_id

    def image_path(self, image_id: int) -> Path:
        image_id = self._validate_image_id(image_id)
        if self._processed_frames is not None:
            return Path(str(self._processed_frames[image_id]["image_path"])).expanduser().resolve()
        return self.raw_root / f"{image_id}.jpg"

    def pose(self, image_id: int) -> Tuple[float, float, float]:
        """Return ``(x, z, yaw_degree)`` for the corresponding pose row."""
        image_id = self._validate_image_id(image_id)
        if self._processed_frames is not None:
            frame = self._processed_frames[image_id]
            return float(frame["x"]), float(frame["z"]), float(frame["yaw_degree"])
        return self._poses[image_id - 1]

    def load_image(self, image_id: int) -> Image.Image:
        """Load one RGB image and fully detach it from the file handle."""
        image_path = self.image_path(image_id)
        if not image_path.is_file():
            raise FileNotFoundError(f"Image does not exist: {image_path}")
        with Image.open(image_path) as source:
            image = source.convert("RGB")
            image.load()
        if image.size != (self.camera.width, self.camera.height):
            raise ValueError(
                f"Unexpected image size for {image_path}: {image.size}; "
                f"expected {(self.camera.width, self.camera.height)}"
            )
        return image

    def get_frame(self, image_id: int, load_image: bool = True) -> MP3DFrame:
        """Return path, RGB image, and pose for one image id."""
        image_id = self._validate_image_id(image_id)
        x, z, yaw_degree = self.pose(image_id)
        image_path = self.image_path(image_id)
        image = self.load_image(image_id) if load_image else None
        return MP3DFrame(
            image_id=image_id,
            image_path=image_path,
            image=image,
            x=x,
            z=z,
            yaw_degree=yaw_degree,
        )

    def __getitem__(self, image_id: int) -> MP3DFrame:
        return self.get_frame(image_id, load_image=True)

    def iter_frames(
        self,
        image_ids: Optional[Iterable[int]] = None,
        load_image: bool = True,
    ) -> Iterator[MP3DFrame]:
        if image_ids is None:
            ids = (
                sorted(self._processed_frames)
                if self._processed_frames is not None
                else range(1, len(self) + 1)
            )
        else:
            ids = image_ids
        for image_id in ids:
            yield self.get_frame(image_id, load_image=load_image)

    def validate_mapping(self, check_images: bool = True) -> None:
        """Validate the one-based ``image_id <-> pose row`` convention."""
        missing = []
        image_ids = (
            sorted(self._processed_frames)
            if self._processed_frames is not None
            else range(1, len(self) + 1)
        )
        for image_id in image_ids:
            if check_images and not self.image_path(image_id).is_file():
                missing.append(image_id)
        if missing:
            preview = ", ".join(str(value) for value in missing[:10])
            raise FileNotFoundError(f"Missing image files ({len(missing)}): {preview}")

    def camera_metadata(self) -> Dict[str, Union[int, float]]:
        # fx/fy/cx/cy and camera_height come from the legacy NeRF code;
        # they are not GT parameters directly stored in the MP3D zip archive.
        return self.camera.to_dict()
