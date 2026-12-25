"""Thin HTTP client for the Reality Fabricator API."""

from __future__ import annotations

import os
from typing import Any, Optional

import httpx

from .blobcache import expand_body as _expand_body

BASE_URL = os.environ.get("RFAB_BASE_URL", "https://api.rfab.ai").rstrip("/")
DEFAULT_TIMEOUT = float(os.environ.get("RFAB_TIMEOUT", "120"))


class RfabError(Exception):
    def __init__(self, message: str, status: Optional[int] = None, body: Any = None):
        super().__init__(message)
        self.status = status
        self.body = body


def _usable_key(value: Optional[str]) -> str:
    """The trimmed key, or "" when it is missing, the sample key, or a variable
    reference the host did not expand (${RFAB_API_KEY}, %RFAB_API_KEY%, ...)."""
    v = (value or "").strip()
    return "" if v == "rfab_your_key_here" or v.startswith(("$", "%")) else v


def resolve_api_key() -> str:
    """RFAB_API_KEY from the process environment, else from the variables saved in
    Windows (user, then system). Some MCP hosts, such as Claude Desktop, start
    servers without the user's own variables, so the saved ones are read directly."""
    key = _usable_key(os.environ.get("RFAB_API_KEY"))
    if key:
        return key
    try:
        import winreg
    except ImportError:  # not Windows
        return ""
    for root, path in (
        (winreg.HKEY_CURRENT_USER, "Environment"),
        (winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"),
    ):
        try:
            with winreg.OpenKey(root, path) as k:
                key = _usable_key(str(winreg.QueryValueEx(k, "RFAB_API_KEY")[0]))
        except OSError:  # not set there
            continue
        if key:
            return key
    return ""


class RfabClient:
    def __init__(self, api_key: Optional[str] = None, base_url: str = BASE_URL):
        self.api_key = api_key or resolve_api_key()
        if not self.api_key:
            raise RfabError(
                "RFAB_API_KEY is not set (or is still a placeholder). Set it in the "
                "environment, as a Windows user variable, or pass api_key=..."
            )
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(
            base_url=self.base_url,
            headers={
                "X-API-Key": self.api_key,
                "Accept": "application/json",
            },
            timeout=DEFAULT_TIMEOUT,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "RfabClient":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _handle(self, r: httpx.Response) -> Any:
        try:
            data = r.json()
        except Exception:
            data = r.text
        if r.status_code >= 400:
            msg = data.get("message") or data.get("error") if isinstance(data, dict) else str(data)
            raise RfabError(
                f"RFAB {r.status_code}: {msg}",
                status=r.status_code,
                body=data,
            )
        return data

    def get(self, path: str, params: Optional[dict] = None) -> Any:
        r = self._client.get(path, params=params)
        return self._handle(r)

    def post_json(self, path: str, body: Optional[dict] = None) -> Any:
        # Expands "blob:<id>" refs / local file paths back into the full
        # payloads before sending (see blobcache.py).
        r = self._client.post(path, json=_expand_body(body or {}))
        return self._handle(r)

    def post_multipart(
        self,
        path: str,
        data: Optional[dict] = None,
        files: Optional[dict] = None,
    ) -> Any:
        r = self._client.post(path, data=_expand_body(data) if data else None, files=files)
        return self._handle(r)

    def delete(self, path: str) -> Any:
        r = self._client.delete(path)
        return self._handle(r)

    def patch_json(self, path: str, body: Optional[dict] = None) -> Any:
        r = self._client.patch(path, json=_expand_body(body or {}))
        return self._handle(r)
