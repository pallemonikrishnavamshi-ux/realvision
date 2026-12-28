"""Private object storage abstraction (Local filesystem or Supabase Storage REST API)."""

import logging
import shutil
from pathlib import Path
from typing import Optional

import httpx

from app.core.config import get_settings
from app.core.security import resolve_safe_path

logger = logging.getLogger(__name__)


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

    def exists(self, key: str) -> bool:
        return self.get_path(key) is not None

    def read_bytes(self, key: str) -> Optional[bytes]:
        path = self.get_path(key)
        return path.read_bytes() if path else None

    def create_signed_url(self, key: str, expires_in_s: int = 600) -> Optional[str]:
        return None  # Local backend serves files directly through FastAPI FileResponse

    def delete_prefix(self, prefix: str) -> None:
        target = resolve_safe_path(self.base_dir, prefix)
        if target.exists() and target.is_dir():
            shutil.rmtree(target, ignore_errors=True)
        elif target.exists() and target.is_file():
            target.unlink(missing_ok=True)


class SupabaseStorageService:
    """
    Lightweight private Supabase Storage client using pure `httpx`.
    Uses service_role key strictly on the backend (never exposed to frontend).
    """

    def __init__(self) -> None:
        settings = get_settings()
        self.base_url = settings.supabase_url.rstrip("/")
        self.service_key = settings.supabase_service_role_key
        self.bucket = settings.supabase_storage_bucket
        self.cache_dir = (Path(settings.tmp_dir) / "supabase_cache").resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        if not self.base_url or not self.service_key:
            raise ValueError(
                "STORAGE_BACKEND=supabase requires SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY."
            )

    def _headers(self, content_type: Optional[str] = None) -> dict:
        h = {
            "Authorization": f"Bearer {self.service_key}",
            "apikey": self.service_key,
        }
        if content_type:
            h["Content-Type"] = content_type
        return h

    def _clean_key(self, key: str) -> str:
        return key.lstrip("/").replace("..", "_")

    def save_bytes(self, key: str, data: bytes) -> str:
        clean = self._clean_key(key)
        url = f"{self.base_url}/storage/v1/object/{self.bucket}/{clean}"
        with httpx.Client(timeout=60.0) as client:
            resp = client.post(
                url,
                headers={**self._headers("application/octet-stream"), "x-upsert": "true"},
                content=data,
            )
            resp.raise_for_status()
        # Keep small warm local copy for fast immediate PDF/media reads
        try:
            cached = resolve_safe_path(self.cache_dir, clean)
            cached.parent.mkdir(parents=True, exist_ok=True)
            cached.write_bytes(data)
        except Exception:
            pass
        return clean

    def save_file(self, key: str, source_path: Path) -> str:
        return self.save_bytes(key, source_path.read_bytes())

    def exists(self, key: str) -> bool:
        return bool(key)  # Avoid per-row HTTP HEAD storms on history list calls

    def read_bytes(self, key: str) -> Optional[bytes]:
        if not key:
            return None
        clean = self._clean_key(key)
        cached = resolve_safe_path(self.cache_dir, clean)
        if cached.exists() and cached.is_file():
            return cached.read_bytes()
        url = f"{self.base_url}/storage/v1/object/authenticated/{self.bucket}/{clean}"
        try:
            with httpx.Client(timeout=60.0) as client:
                resp = client.get(url, headers=self._headers())
                if resp.status_code == 404:
                    return None
                resp.raise_for_status()
                cached.parent.mkdir(parents=True, exist_ok=True)
                cached.write_bytes(resp.content)
                return resp.content
        except Exception as exc:
            logger.warning("Supabase read_bytes failed for %s: %s", clean, exc)
            return None

    def get_path(self, key: str) -> Optional[Path]:
        if not key:
            return None
        clean = self._clean_key(key)
        cached = resolve_safe_path(self.cache_dir, clean)
        if cached.exists() and cached.is_file():
            return cached
        data = self.read_bytes(clean)
        if data is None:
            return None
        cached.parent.mkdir(parents=True, exist_ok=True)
        cached.write_bytes(data)
        return cached

    def create_signed_url(self, key: str, expires_in_s: int = 600) -> Optional[str]:
        if not key:
            return None
        clean = self._clean_key(key)
        url = f"{self.base_url}/storage/v1/object/sign/{self.bucket}/{clean}"
        try:
            with httpx.Client(timeout=15.0) as client:
                resp = client.post(url, headers=self._headers("application/json"), json={"expiresIn": expires_in_s})
                if resp.status_code != 200:
                    return None
                signed_path = resp.json().get("signedURL")
                if not signed_path:
                    return None
                return f"{self.base_url}/storage/v1{signed_path}" if signed_path.startswith("/") else signed_path
        except Exception as exc:
            logger.warning("Supabase signed URL failed for %s: %s", clean, exc)
            return None

    def delete_prefix(self, prefix: str) -> None:
        clean = self._clean_key(prefix).rstrip("/")
        # Clear local cache
        try:
            cached = resolve_safe_path(self.cache_dir, clean)
            if cached.exists() and cached.is_dir():
                shutil.rmtree(cached, ignore_errors=True)
        except Exception:
            pass
        # Recursively list and delete objects under prefix in Supabase
        try:
            with httpx.Client(timeout=30.0) as client:
                list_url = f"{self.base_url}/storage/v1/object/list/{self.bucket}"
                del_url = f"{self.base_url}/storage/v1/object/{self.bucket}"
                keys_to_delete: list[str] = []
                stack = [clean]
                while stack:
                    cur = stack.pop()
                    resp = client.post(
                        list_url,
                        headers=self._headers("application/json"),
                        json={"prefix": cur, "limit": 1000},
                    )
                    if resp.status_code != 200:
                        continue
                    for obj in resp.json() or []:
                        name = obj.get("name")
                        if not name:
                            continue
                        full_key = f"{cur}/{name}"
                        if obj.get("id") is None and obj.get("metadata") is None:
                            stack.append(full_key)
                        else:
                            keys_to_delete.append(full_key)
                if keys_to_delete:
                    client.request(
                        "DELETE",
                        del_url,
                        headers=self._headers("application/json"),
                        json={"prefixes": keys_to_delete},
                    )
        except Exception as exc:
            logger.warning("Supabase delete_prefix failed for %s: %s", clean, exc)


def _create_storage_service():
    settings = get_settings()
    if settings.storage_backend.lower() == "supabase":
        logger.info("Using SupabaseStorageService (bucket=%s)", settings.supabase_storage_bucket)
        return SupabaseStorageService()
    return LocalStorageService()


storage_service = _create_storage_service()
