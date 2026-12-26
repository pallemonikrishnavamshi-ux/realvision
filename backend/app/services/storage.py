"""Private object storage abstraction (local filesystem by default)."""

import shutil
from pathlib import Path
from typing import Optional

from app.core.config import get_settings
from app.core.security import resolve_safe_path


class LocalStorageService:
    def __init__(self) -> None:
        settings = get_settings()
        self.base_dir = Path(settings.storage_local_dir).resolve()
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def save_bytes(self, key: str, data: bytes) -> str:
        target = resolve_safe_path(self.base_dir, key)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return key

    def save_file(self, key: str, source_path: Path) -> str:
        target = resolve_safe_path(self.base_dir, key)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, target)
        return key

    def get_path(self, key: str) -> Optional[Path]:
        if not key:
            return None
        target = resolve_safe_path(self.base_dir, key)
        return target if target.exists() and target.is_file() else None

    def read_bytes(self, key: str) -> Optional[bytes]:
        path = self.get_path(key)
        return path.read_bytes() if path else None

    def delete_prefix(self, prefix: str) -> None:
        target = resolve_safe_path(self.base_dir, prefix)
        if target.exists() and target.is_dir():
            shutil.rmtree(target, ignore_errors=True)
        elif target.exists() and target.is_file():
            target.unlink(missing_ok=True)


storage_service = LocalStorageService()
