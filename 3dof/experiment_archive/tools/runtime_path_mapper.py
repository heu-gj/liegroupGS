"""Runtime-only mapping for absolute paths embedded in legacy JSON metadata."""
from pathlib import Path
OLD = "/shares2/zhangqun/LiePoseGS"
NEW = str(Path(__file__).resolve().parents[2])
def map_value(value):
    if isinstance(value, str): return value.replace(OLD, NEW).replace("/shares2/zhangqun/LiepodeGS", NEW)
    if isinstance(value, list): return [map_value(v) for v in value]
    if isinstance(value, dict): return {k: map_value(v) for k,v in value.items()}
    return value
def patch_json():
    import json
    original = json.load
    def load(fp, *args, **kwargs): return map_value(original(fp, *args, **kwargs))
    json.load = load
