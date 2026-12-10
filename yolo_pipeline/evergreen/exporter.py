from __future__ import annotations
from pathlib import Path
import zipfile
from datetime import datetime

from .constants import PROJECT_DIR, ZIP_PACKAGES_DIR, ensure_dirs


def build_export_zip(include_videos: bool = True, tag: str = "complete") -> Path:
    ensure_dirs()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_tag = f"_{tag}" if tag else ""
    out = ZIP_PACKAGES_DIR / f"evergreen_model_package{safe_tag}_{stamp}.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in PROJECT_DIR.rglob("*"):
            if not p.is_file():
                continue
            if not include_videos and "raw_videos" in p.parts:
                continue
            if p == out:
                continue
            rel = p.relative_to(PROJECT_DIR.parent)
            z.write(p, rel)
    return out


def get_zip_size_mb(path: str | Path) -> float:
    return Path(path).stat().st_size / (1024 * 1024)
