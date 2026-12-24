"""Shared Supabase Storage REST helper using the caller's JWT under Storage RLS."""

from __future__ import annotations

import logging
from typing import Optional
from urllib.parse import quote

import httpx

from app.core.config import settings

logger = logging.getLogger(__name__)


class StorageClientError(Exception):
    """HTTP or configuration error while talking to Supabase Storage."""

    def __init__(self, action: str, message: str, status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.action = action
        self.status_code = status_code


class SupabaseStorageClient:
    """Thin Storage REST client authenticated with the user's Supabase access token."""

    def __init__(self, transport: Optional[httpx.BaseTransport] = None) -> None:
        self._transport = transport

    @staticmethod
    def is_configured() -> bool:
        base = (settings.SUPABASE_URL or "").rstrip("/")
        key = settings.SUPABASE_KEY.get_secret_value().strip() if settings.SUPABASE_KEY else ""
        return bool(base and key)

    def _client(self, access_token: str) -> httpx.Client:
        base = (settings.SUPABASE_URL or "").rstrip("/")
        key = settings.SUPABASE_KEY.get_secret_value().strip() if settings.SUPABASE_KEY else ""
        if not base or not key:
            raise StorageClientError("config", "Supabase is not configured")
        return httpx.Client(
            base_url=f"{base}/storage/v1",
            headers={"apikey": key, "Authorization": f"Bearer {access_token}"},
            timeout=60.0,
            transport=self._transport,
        )

    @staticmethod
    def _check(response: httpx.Response, action: str) -> None:
        if response.status_code >= 400:
            logger.error("Storage %s failed (%s): %s", action, response.status_code, response.text[:200])
            raise StorageClientError(action, f"Storage {action} failed ({response.status_code})", response.status_code)

    def upload_file(
        self,
        bucket: str,
        path: str,
        data: bytes,
        content_type: str,
        *,
        access_token: str,
        upsert: bool = False,
    ) -> None:
        try:
            with self._client(access_token) as client:
                response = client.post(
                    f"/object/{bucket}/{quote(path)}",
                    content=data,
                    headers={"Content-Type": content_type, "x-upsert": "true" if upsert else "false"},
                )
        except httpx.HTTPError as exc:
            raise StorageClientError("upload", "Storage upload failed") from exc
        self._check(response, "upload")

    def delete_file(self, bucket: str, path: str, *, access_token: str) -> None:
        try:
            with self._client(access_token) as client:
                response = client.request("DELETE", f"/object/{bucket}", json={"prefixes": [path]})
        except httpx.HTTPError as exc:
            raise StorageClientError("delete", "Storage delete failed") from exc
        self._check(response, "delete")

    def signed_urls(
        self,
        bucket: str,
        paths: list[str],
        *,
        access_token: str,
        expires_in: int = 15 * 60,
    ) -> dict[str, str]:
        if not paths:
            return {}
        try:
            with self._client(access_token) as client:
                response = client.post(
                    f"/object/sign/{bucket}", json={"expiresIn": expires_in, "paths": paths}
                )
        except httpx.HTTPError as exc:
            raise StorageClientError("sign", "Storage signing failed") from exc
        self._check(response, "sign")
        base = f"{(settings.SUPABASE_URL or '').rstrip('/')}/storage/v1"
        urls: dict[str, str] = {}
        for item in response.json() or []:
            signed = item.get("signedURL") or item.get("signedUrl")
            if item.get("path") and signed and not item.get("error"):
                urls[item["path"]] = signed if signed.startswith("http") else f"{base}{signed}"
        return urls

    def signed_url(
        self,
        bucket: str,
        path: str,
        *,
        access_token: str,
        expires_in: int = 15 * 60,
    ) -> Optional[str]:
        return self.signed_urls(bucket, [path], access_token=access_token, expires_in=expires_in).get(path)

    def download_file(self, bucket: str, path: str, *, access_token: str) -> bytes:
        try:
            with self._client(access_token) as client:
                response = client.get(f"/object/authenticated/{bucket}/{quote(path)}")
        except httpx.HTTPError as exc:
            raise StorageClientError("download", "Storage download failed") from exc
        self._check(response, "download")
        return response.content
