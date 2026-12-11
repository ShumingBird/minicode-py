"""Secure API credential storage.

The desktop client never writes provider secrets to project files.  On Windows
this module talks directly to Credential Manager through the standard Win32 API;
on other platforms it exposes an in-memory store so callers can safely fall back
to session-only credentials.
"""

from __future__ import annotations

import ctypes
import hashlib
import sys
from ctypes import wintypes
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Protocol


class CredentialStoreError(RuntimeError):
    """Raised when secure credential storage is unavailable or fails."""


@dataclass(frozen=True)
class CredentialStatus:
    provider: str
    profile: str
    configured: bool
    backend: str
    last4: str = ""


class CredentialStore(Protocol):
    def get(self, provider: str, base_url: str, profile: str = "default") -> str | None: ...

    def set(self, provider: str, base_url: str, secret: str, profile: str = "default") -> None: ...

    def delete(self, provider: str, base_url: str, profile: str = "default") -> None: ...

    def status(
        self, provider: str, base_url: str, profile: str = "default"
    ) -> CredentialStatus: ...


def credential_target(provider: str, base_url: str, profile: str) -> str:
    """Build a stable non-secret Credential Manager target name."""
    digest = hashlib.sha256(base_url.strip().encode("utf-8")).hexdigest()[:16]
    safe_provider = "".join(ch for ch in provider if ch.isalnum() or ch in "-_.") or "provider"
    safe_profile = "".join(ch for ch in profile if ch.isalnum() or ch in "-_.") or "default"
    return f"MiniCode-Py/{safe_provider}/{digest}/{safe_profile}"


class InMemoryCredentialStore:
    """Deterministic store used by tests and session-only desktop fallback."""

    backend = "memory"

    def __init__(self) -> None:
        self._values: dict[str, str] = {}
        self.updated_at: dict[str, datetime] = {}

    def _key(self, provider: str, base_url: str, profile: str) -> str:
        return credential_target(provider, base_url, profile)

    def get(self, provider: str, base_url: str, profile: str = "default") -> str | None:
        return self._values.get(self._key(provider, base_url, profile))

    def set(self, provider: str, base_url: str, secret: str, profile: str = "default") -> None:
        if not secret or len(secret) > 16_384:
            raise CredentialStoreError("API Key cannot be empty or exceed 16,384 characters")
        key = self._key(provider, base_url, profile)
        self._values[key] = secret
        self.updated_at[key] = datetime.now(UTC)

    def delete(self, provider: str, base_url: str, profile: str = "default") -> None:
        key = self._key(provider, base_url, profile)
        self._values.pop(key, None)
        self.updated_at.pop(key, None)

    def status(self, provider: str, base_url: str, profile: str = "default") -> CredentialStatus:
        value = self.get(provider, base_url, profile)
        return CredentialStatus(
            provider=provider,
            profile=profile,
            configured=value is not None,
            backend=self.backend,
            last4=value[-4:] if value else "",
        )


if sys.platform == "win32":

    class _FILETIME(ctypes.Structure):
        _fields_ = [("dwLowDateTime", wintypes.DWORD), ("dwHighDateTime", wintypes.DWORD)]

    class _CREDENTIAL(ctypes.Structure):
        _fields_ = [
            ("Flags", wintypes.DWORD),
            ("Type", wintypes.DWORD),
            ("TargetName", wintypes.LPWSTR),
            ("Comment", wintypes.LPWSTR),
            ("LastWritten", _FILETIME),
            ("CredentialBlobSize", wintypes.DWORD),
            ("CredentialBlob", ctypes.c_void_p),
            ("Persist", wintypes.DWORD),
            ("AttributeCount", wintypes.DWORD),
            ("Attributes", ctypes.c_void_p),
            ("TargetAlias", wintypes.LPWSTR),
            ("UserName", wintypes.LPWSTR),
        ]

    class WindowsCredentialStore:
        """Generic credentials protected by the current Windows user profile."""

        backend = "windows-credential-manager"
        _CRED_TYPE_GENERIC = 1
        _CRED_PERSIST_LOCAL_MACHINE = 2
        _ERROR_NOT_FOUND = 1168

        def __init__(self) -> None:
            self._api = ctypes.WinDLL("advapi32", use_last_error=True)
            self._api.CredWriteW.argtypes = [ctypes.POINTER(_CREDENTIAL), wintypes.DWORD]
            self._api.CredWriteW.restype = wintypes.BOOL
            self._api.CredReadW.argtypes = [
                wintypes.LPWSTR,
                wintypes.DWORD,
                wintypes.DWORD,
                ctypes.POINTER(ctypes.POINTER(_CREDENTIAL)),
            ]
            self._api.CredReadW.restype = wintypes.BOOL
            self._api.CredDeleteW.argtypes = [wintypes.LPWSTR, wintypes.DWORD, wintypes.DWORD]
            self._api.CredDeleteW.restype = wintypes.BOOL
            self._api.CredFree.argtypes = [ctypes.c_void_p]
            self._api.CredFree.restype = None

        def _target(self, provider: str, base_url: str, profile: str) -> str:
            return credential_target(provider, base_url, profile)

        def get(self, provider: str, base_url: str, profile: str = "default") -> str | None:
            pointer = ctypes.POINTER(_CREDENTIAL)()
            target = self._target(provider, base_url, profile)
            if not self._api.CredReadW(target, self._CRED_TYPE_GENERIC, 0, ctypes.byref(pointer)):
                if ctypes.get_last_error() == self._ERROR_NOT_FOUND:
                    return None
                raise CredentialStoreError("Windows Credential Manager read failed")
            try:
                record = pointer.contents
                raw = ctypes.string_at(record.CredentialBlob, record.CredentialBlobSize)
                return raw.decode("utf-16-le")
            finally:
                self._api.CredFree(pointer)

        def set(self, provider: str, base_url: str, secret: str, profile: str = "default") -> None:
            if not secret or len(secret) > 16_384:
                raise CredentialStoreError("API Key cannot be empty or exceed 16,384 characters")
            target = self._target(provider, base_url, profile)
            blob = secret.encode("utf-16-le")
            blob_buffer = ctypes.create_string_buffer(blob)
            record = _CREDENTIAL(
                Type=self._CRED_TYPE_GENERIC,
                TargetName=target,
                CredentialBlobSize=len(blob),
                CredentialBlob=ctypes.cast(blob_buffer, ctypes.c_void_p),
                Persist=self._CRED_PERSIST_LOCAL_MACHINE,
                UserName=profile,
            )
            if not self._api.CredWriteW(ctypes.byref(record), 0):
                raise CredentialStoreError("Windows Credential Manager write failed")

        def delete(self, provider: str, base_url: str, profile: str = "default") -> None:
            target = self._target(provider, base_url, profile)
            if (
                not self._api.CredDeleteW(target, self._CRED_TYPE_GENERIC, 0)
                and ctypes.get_last_error() != self._ERROR_NOT_FOUND
            ):
                raise CredentialStoreError("Windows Credential Manager delete failed")

        def status(
            self, provider: str, base_url: str, profile: str = "default"
        ) -> CredentialStatus:
            value = self.get(provider, base_url, profile)
            return CredentialStatus(
                provider=provider,
                profile=profile,
                configured=value is not None,
                backend=self.backend,
                last4=value[-4:] if value else "",
            )

else:

    class WindowsCredentialStore:  # pragma: no cover - platform guard
        backend = "unavailable"

        def __init__(self) -> None:
            raise CredentialStoreError("Windows Credential Manager is only available on Windows")


def default_credential_store() -> CredentialStore:
    """Return the secure OS store, or a non-persistent fallback off Windows."""
    if sys.platform == "win32":
        try:
            return WindowsCredentialStore()
        except (CredentialStoreError, OSError):
            return InMemoryCredentialStore()
    return InMemoryCredentialStore()


__all__ = [
    "CredentialStatus",
    "CredentialStore",
    "CredentialStoreError",
    "InMemoryCredentialStore",
    "WindowsCredentialStore",
    "credential_target",
    "default_credential_store",
]
