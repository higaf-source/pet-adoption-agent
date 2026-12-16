"""Active PII and secret redaction for logs, traces, and persistent memory.

Provides:
- ``RegexPiiScrubber``: deterministic offline scrubbing covering emails, phone numbers,
  SSNs, Luhn-validated payment cards, street addresses, IPv4 addresses, and common API tokens
  while preserving coarse location metadata (city/state and 5-digit ZIP codes) needed for
  pet adoption searches.
- ``CloudDlpPiiScrubber``: optional Google Cloud Sensitive Data Protection (Cloud DLP)
  backend with fail-safe fallback to ``RegexPiiScrubber`` so sensitive data is never persisted
  unscrubbed if the DLP API is unavailable.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

# Keys holding domain identifiers or coarse geo metadata that must remain intact.
SAFE_NON_PII_KEYS = frozenset(
    {
        "postal_code",
        "postalcode",
        "radius_miles",
        "species",
        "breed",
        "age_group",
        "size_group",
        "pet_id",
        "pet_name",
        "shelter_name",
        "trace_id",
        "span_id",
        "action_id",
        "session_id",
        "invocation_id",
        "confirmation_id",
        "draft_id",
        "error_code",
        "status",
        "source",
        "model",
        "agent_name",
    }
)

# Keys whose entire value is considered sensitive regardless of regex pattern.
ALWAYS_REDACT_KEYS = frozenset(
    {
        "api_key",
        "gemini_api_key",
        "rescuegroups_api_key",
        "password",
        "secret",
        "token",
        "authorization",
        "access_token",
        "refresh_token",
        "ssn",
        "credit_card",
        "adopter_email",
        "adopter_phone",
        "email",
        "phone",
        "street_address",
    }
)

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?1[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]\d{3}[\s.-]\d{4}(?!\w)"
)
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_CC_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
_STREET_RE = re.compile(
    r"\b\d{1,6}\s+(?:[NSEW]\.?\s+)?[A-Za-z0-9][A-Za-z0-9.'-]*(?:\s+[A-Za-z0-9.'-]+){0,4}\s+"
    r"(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr|Court|Ct|Way|Circle|Cir|Parkway|Pkwy|Trail|Trl|Place|Pl|Terrace|Ter)\.?"
    r"(?:\s+(?:Apt|Apartment|Suite|Ste|Unit|#)\s*[A-Za-z0-9-]+)?\b",
    re.IGNORECASE,
)
_IPV4_RE = re.compile(
    r"\b(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\b"
)
_API_TOKEN_RE = re.compile(
    r"\b(?:AIza[0-9A-Za-z\-_]{20,}|sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,}|ya29\.[0-9A-Za-z\-_]+)\b"
)
_BEARER_RE = re.compile(r"\bBearer\s+[A-Za-z0-9\-._~+/]+=*\b", re.IGNORECASE)


def _passes_luhn(digits: str) -> bool:
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    total = 0
    reverse = digits[::-1]
    for idx, ch in enumerate(reverse):
        num = int(ch)
        if idx % 2 == 1:
            num *= 2
            if num > 9:
                num -= 9
        total += num
    return total % 10 == 0


@dataclass(frozen=True)
class PiiRedactionResult:
    """Result of scrubbing a string, including counts of each redacted category."""

    text: str
    findings: dict[str, int] = field(default_factory=dict)

    @property
    def had_pii(self) -> bool:
        return bool(self.findings)


class PiiScrubber(ABC):
    """Abstract interface for PII redaction backends."""

    @abstractmethod
    def scrub_text(self, text: str) -> PiiRedactionResult:
        """Return scrubbed text and counts of redacted entity types."""

    def redact_text(self, text: str) -> str:
        """Convenience wrapper returning only the scrubbed text."""
        return self.scrub_text(text).text

    def redact_structure(self, value: Any, *, _depth: int = 0) -> Any:
        """Deep-copy and recursively redact strings inside dicts, lists, and tuples."""
        if _depth > 16:
            return "[TRUNCATED]"
        if isinstance(value, str):
            return self.redact_text(value)
        if isinstance(value, dict):
            cleaned: dict[Any, Any] = {}
            for key, item in value.items():
                key_str = str(key).lower()
                if key_str in ALWAYS_REDACT_KEYS and item not in (None, ""):
                    cleaned[key] = f"[REDACTED_{key_str.upper()}]"
                elif key_str in SAFE_NON_PII_KEYS:
                    cleaned[key] = item
                else:
                    cleaned[key] = self.redact_structure(item, _depth=_depth + 1)
            return cleaned
        if isinstance(value, list):
            return [self.redact_structure(item, _depth=_depth + 1) for item in value]
        if isinstance(value, tuple):
            return tuple(self.redact_structure(item, _depth=_depth + 1) for item in value)
        return value


class RegexPiiScrubber(PiiScrubber):
    """Fast, deterministic local PII scrubber (safe to run on every log/memory write)."""

    def scrub_text(self, text: str) -> PiiRedactionResult:
        if not text:
            return PiiRedactionResult(text=text)

        findings: dict[str, int] = {}
        current = text

        def _replace(pattern: re.Pattern[str], label: str) -> None:
            nonlocal current
            current, count = pattern.subn(f"[REDACTED_{label}]", current)
            if count:
                findings[label] = findings.get(label, 0) + count

        def _replace_cc(match: re.Match[str]) -> str:
            digits = re.sub(r"\D", "", match.group(0))
            if _passes_luhn(digits):
                findings["CREDIT_CARD"] = findings.get("CREDIT_CARD", 0) + 1
                return "[REDACTED_CREDIT_CARD]"
            return match.group(0)

        _replace(_API_TOKEN_RE, "CREDENTIAL")
        _replace(_BEARER_RE, "CREDENTIAL")
        _replace(_EMAIL_RE, "EMAIL")
        _replace(_SSN_RE, "SSN")
        current = _CC_CANDIDATE_RE.sub(_replace_cc, current)
        _replace(_PHONE_RE, "PHONE")
        _replace(_STREET_RE, "STREET_ADDRESS")
        _replace(_IPV4_RE, "IP_ADDRESS")

        return PiiRedactionResult(text=current, findings=findings)


DEFAULT_DLP_INFO_TYPES = (
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "US_SOCIAL_SECURITY_NUMBER",
    "CREDIT_CARD_NUMBER",
    "STREET_ADDRESS",
    "IP_ADDRESS",
)


class CloudDlpPiiScrubber(PiiScrubber):
    """Google Cloud Sensitive Data Protection (DLP) scrubber with local regex fallback."""

    def __init__(
        self,
        project_id: str,
        *,
        info_types: tuple[str, ...] = DEFAULT_DLP_INFO_TYPES,
        dlp_client: Any | None = None,
        fallback: PiiScrubber | None = None,
    ) -> None:
        self.project_id = project_id
        self.info_types = info_types
        self._dlp_client = dlp_client
        self._fallback = fallback or RegexPiiScrubber()

    def _get_client(self) -> Any:
        if self._dlp_client is None:
            from google.cloud import dlp_v2

            self._dlp_client = dlp_v2.DlpServiceClient()
        return self._dlp_client

    def scrub_text(self, text: str) -> PiiRedactionResult:
        if not text:
            return PiiRedactionResult(text=text)

        # Always scrub API tokens/credentials locally first so secrets never leave the process.
        pre = self._fallback.scrub_text(text)
        try:
            client = self._get_client()
            response = client.deidentify_content(
                request={
                    "parent": f"projects/{self.project_id}/locations/global",
                    "deidentify_config": {
                        "info_type_transformations": {
                            "transformations": [
                                {"primitive_transformation": {"replace_with_info_type_config": {}}}
                            ]
                        }
                    },
                    "inspect_config": {
                        "info_types": [{"name": name} for name in self.info_types],
                    },
                    "item": {"value": pre.text},
                }
            )
            findings = dict(pre.findings)
            deidentified = response.item.value
            if deidentified != pre.text:
                findings["CLOUD_DLP"] = findings.get("CLOUD_DLP", 0) + 1
            return PiiRedactionResult(text=deidentified, findings=findings)
        except Exception:  # noqa: BLE001 - fail-safe fallback keeps data scrubbed
            return pre


def build_pii_scrubber(
    *,
    enable_cloud_dlp: bool = False,
    project_id: str | None = None,
) -> PiiScrubber:
    """Create the configured PII scrubber (Cloud DLP when enabled, else local regex)."""
    if enable_cloud_dlp and project_id:
        return CloudDlpPiiScrubber(project_id=project_id)
    return RegexPiiScrubber()
