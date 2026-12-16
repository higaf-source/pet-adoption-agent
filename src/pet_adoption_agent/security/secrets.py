"""Secure secret management with Google Cloud Secret Manager and env fallback.

Supports:
1. Explicit Secret Manager references via ``sm://projects/<project>/secrets/<name>/versions/<ver>``.
2. Companion ``<ENV_VAR>_SECRET`` environment variables holding a secret name or resource path.
3. Automatic Secret Manager lookup when ``enable_secret_manager=True`` and ``project_id`` is set.
4. Standard environment variables (including Cloud Run Secret Manager mounts or local ``.env``).

Secret values are wrapped in ``SecretValue`` so ``repr()``/``str()`` cannot accidentally
expose credentials in logs, tracebacks, or debug output.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any

_SM_PREFIX = "sm://"


class SecretResolutionError(RuntimeError):
    """Raised when a configured secret cannot be retrieved."""


class SecretValue:
    """Minimal immutable wrapper that masks secret material in ``str()`` and ``repr()``."""

    __slots__ = ("_value",)

    def __init__(self, value: str) -> None:
        self._value = value

    def get_secret_value(self) -> str:
        """Return the underlying raw secret string."""
        return self._value

    def __repr__(self) -> str:
        return "SecretValue('***')"

    def __str__(self) -> str:
        return "***"

    def __bool__(self) -> bool:
        return bool(self._value)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, SecretValue):
            return self._value == other._value
        return False


@dataclass(frozen=True)
class _CachedSecret:
    value: SecretValue
    expires_at: float


class SecretResolver:
    """Resolves application secrets from Google Cloud Secret Manager or environment vars."""

    def __init__(
        self,
        *,
        project_id: str | None = None,
        enable_secret_manager: bool = False,
        cache_ttl_seconds: float = 300.0,
        sm_client: Any | None = None,
    ) -> None:
        self.project_id = project_id
        self.enable_secret_manager = enable_secret_manager
        self.cache_ttl_seconds = max(0.0, cache_ttl_seconds)
        self._sm_client = sm_client
        self._cache: dict[str, _CachedSecret] = {}

    def _get_client(self) -> Any:
        if self._sm_client is None:
            try:
                from google.cloud import secretmanager
            except ImportError as exc:
                raise SecretResolutionError(
                    "google-cloud-secret-manager is required to access Secret Manager. "
                    "Install optional GCP extras with `uv sync --extra gcp`."
                ) from exc
            self._sm_client = secretmanager.SecretManagerServiceClient()
        return self._sm_client

    def _normalize_resource_name(self, reference: str) -> str:
        ref = reference.strip()
        if ref.startswith(_SM_PREFIX):
            ref = ref[len(_SM_PREFIX) :]
        if ref.startswith("projects/"):
            if "/versions/" not in ref:
                return f"{ref.rstrip('/')}/versions/latest"
            return ref
        if not self.project_id:
            raise SecretResolutionError(
                f"Cannot resolve short secret name '{ref}' without GOOGLE_CLOUD_PROJECT."
            )
        if "/versions/" in ref:
            return f"projects/{self.project_id}/secrets/{ref}"
        return f"projects/{self.project_id}/secrets/{ref}/versions/latest"

    def access_secret(self, reference: str) -> SecretValue:
        """Fetch a secret version from Google Cloud Secret Manager with TTL caching."""
        resource_name = self._normalize_resource_name(reference)
        now = time.monotonic()
        cached = self._cache.get(resource_name)
        if cached and cached.expires_at > now:
            return cached.value

        client = self._get_client()
        try:
            response = client.access_secret_version(request={"name": resource_name})
            raw_bytes = response.payload.data
            decoded = raw_bytes.decode("utf-8").strip() if isinstance(raw_bytes, (bytes, bytearray)) else str(raw_bytes).strip()
        except Exception as exc:  # noqa: BLE001 - wrap SDK/network errors cleanly
            raise SecretResolutionError(f"Failed to access secret '{resource_name}': {exc}") from exc

        secret = SecretValue(decoded)
        if self.cache_ttl_seconds > 0:
            self._cache[resource_name] = _CachedSecret(value=secret, expires_at=now + self.cache_ttl_seconds)
        return secret

    def resolve(
        self,
        env_var: str,
        *,
        secret_name: str | None = None,
        secret_ref_env_var: str | None = None,
        strict: bool = False,
    ) -> SecretValue | None:
        """Resolve a secret by env var, ``*_SECRET`` pointer, or Secret Manager default name."""
        ref_var = secret_ref_env_var or f"{env_var}_SECRET"
        explicit_ref = (os.getenv(ref_var) or "").strip()
        if explicit_ref:
            return self.access_secret(explicit_ref)

        env_value = (os.getenv(env_var) or "").strip()
        if env_value.startswith(_SM_PREFIX):
            return self.access_secret(env_value)
        if env_value:
            return SecretValue(env_value)

        if self.enable_secret_manager and secret_name and self.project_id:
            try:
                return self.access_secret(secret_name)
            except SecretResolutionError:
                if strict:
                    raise
                return None

        return None

    def clear_cache(self) -> None:
        """Evict all cached secrets (for rotation or testing)."""
        self._cache.clear()
