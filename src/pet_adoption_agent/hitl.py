"""Human-in-the-Loop (HITL) confirmation gate for high-stakes agent actions.

Provides a deterministic, code-enforced pause mechanism so the LLM can never execute
external outreach or destructive deletion without explicit human approval:
1. First invocation without approval creates a pending ``ConfirmationRequest`` bound to
   the exact action name, session, and payload fingerprint (SHA-256), and triggers
   ADK's native ``tool_context.request_confirmation(...)`` when running inside ADK.
2. Only a caller outside the LLM (the CLI prompt, API endpoint, or ADK UI resume event)
   may call ``approve(confirmation_id)`` or ``reject(confirmation_id)``.
3. Second invocation verifies the single-use token is approved, unexpired, matches the
   exact session/action/payload fingerprint, and immediately consumes it (preventing replay
   or parameter tampering).
"""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal

ConfirmationStatus = Literal["pending", "approved", "rejected", "consumed", "expired"]


def _payload_fingerprint(action_name: str, payload: dict[str, Any]) -> str:
    canonical = json.dumps({"action": action_name, "payload": payload}, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]


@dataclass
class ConfirmationRequest:
    """Represents a paused high-stakes action awaiting explicit human decision."""

    confirmation_id: str
    session_id: str
    action_name: str
    summary: str
    preview: dict[str, Any]
    fingerprint: str
    created_at: float
    expires_at: float
    status: ConfirmationStatus = "pending"
    decision_note: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def is_expired(self, now: float | None = None) -> bool:
        return (now if now is not None else time.time()) > self.expires_at

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "confirmation_id": self.confirmation_id,
            "action_name": self.action_name,
            "summary": self.summary,
            "preview": self.preview,
            "status": self.status,
            "decision_note": self.decision_note,
        }


@dataclass(frozen=True)
class GateCheckResult:
    """Outcome of checking a confirmation gate before running a high-stakes tool."""

    allowed: bool
    status: Literal["approved", "awaiting_confirmation", "rejected_by_human", "error"]
    request: ConfirmationRequest | None = None
    message: str = ""


class HumanConfirmationGate:
    """Single-use, tamper-evident confirmation registry for high-stakes tool calls."""

    def __init__(self, *, ttl_seconds: float = 600.0) -> None:
        self.ttl_seconds = max(30.0, ttl_seconds)
        self._requests: dict[str, ConfirmationRequest] = {}

    def pending_for_session(self, session_id: str) -> list[ConfirmationRequest]:
        now = time.time()
        items: list[ConfirmationRequest] = []
        for req in self._requests.values():
            if req.session_id != session_id:
                continue
            if req.status == "pending" and req.is_expired(now):
                req.status = "expired"
                continue
            if req.status == "pending":
                items.append(req)
        return items

    def get(self, confirmation_id: str) -> ConfirmationRequest | None:
        return self._requests.get(confirmation_id)

    def approve(self, confirmation_id: str, *, note: str | None = None) -> ConfirmationRequest:
        """Mark a pending confirmation request as approved by the human user."""
        req = self._requests.get(confirmation_id)
        if req is None:
            raise KeyError(f"Unknown confirmation_id: {confirmation_id}")
        if req.is_expired():
            req.status = "expired"
            raise ValueError(f"Confirmation request '{confirmation_id}' has expired.")
        if req.status != "pending":
            raise ValueError(f"Confirmation request '{confirmation_id}' is already '{req.status}'.")
        req.status = "approved"
        req.decision_note = note
        return req

    def reject(self, confirmation_id: str, *, note: str | None = None) -> ConfirmationRequest:
        """Mark a pending confirmation request as rejected by the human user."""
        req = self._requests.get(confirmation_id)
        if req is None:
            raise KeyError(f"Unknown confirmation_id: {confirmation_id}")
        if req.status not in {"pending", "approved"}:
            raise ValueError(f"Confirmation request '{confirmation_id}' is already '{req.status}'.")
        req.status = "rejected"
        req.decision_note = note or "Declined by user."
        return req

    def require_or_consume(
        self,
        *,
        session_id: str,
        action_name: str,
        summary: str,
        payload: dict[str, Any],
        preview: dict[str, Any],
        confirmation_id: str | None = None,
        tool_context: Any | None = None,
    ) -> GateCheckResult:
        """Enforce human approval using either ADK ``tool_confirmation`` or a confirmation token."""
        # 1. Check ADK native ToolConfirmation when resumed via ADK runner/UI.
        adk_confirmation = getattr(tool_context, "tool_confirmation", None) if tool_context else None
        if adk_confirmation is not None:
            if getattr(adk_confirmation, "confirmed", False):
                return GateCheckResult(allowed=True, status="approved", message="Confirmed via ADK HITL.")
            return GateCheckResult(
                allowed=False,
                status="rejected_by_human",
                message="The user declined this action in the confirmation prompt.",
            )

        fingerprint = _payload_fingerprint(action_name, payload)
        now = time.time()

        # 2. Verify an explicit confirmation token issued on a previous paused turn.
        if confirmation_id:
            req = self._requests.get(confirmation_id)
            if req is None:
                return GateCheckResult(
                    allowed=False,
                    status="error",
                    message=f"Confirmation ID '{confirmation_id}' was not found.",
                )
            if req.session_id != session_id:
                return GateCheckResult(
                    allowed=False,
                    status="error",
                    message="Confirmation ID does not belong to the active session.",
                )
            if req.fingerprint != fingerprint:
                return GateCheckResult(
                    allowed=False,
                    status="error",
                    message=(
                        "Action details changed after the confirmation request was issued. "
                        "A new human confirmation is required."
                    ),
                )
            if req.is_expired(now):
                req.status = "expired"
                return GateCheckResult(
                    allowed=False,
                    status="error",
                    message="Confirmation request expired before execution. Please ask the user again.",
                )
            if req.status == "rejected":
                return GateCheckResult(
                    allowed=False,
                    status="rejected_by_human",
                    request=req,
                    message="The user declined this action.",
                )
            if req.status == "consumed":
                return GateCheckResult(
                    allowed=False,
                    status="error",
                    message="This confirmation token has already been used.",
                )
            if req.status == "approved":
                req.status = "consumed"
                return GateCheckResult(allowed=True, status="approved", request=req)
            return GateCheckResult(
                allowed=False,
                status="awaiting_confirmation",
                request=req,
                message="Waiting for explicit human approval.",
            )

        # 3. No confirmation yet -> create a fresh pending request and trigger ADK pause if present.
        req = ConfirmationRequest(
            confirmation_id=f"conf_{uuid.uuid4().hex[:10]}",
            session_id=session_id,
            action_name=action_name,
            summary=summary,
            preview=preview,
            fingerprint=fingerprint,
            created_at=now,
            expires_at=now + self.ttl_seconds,
        )
        self._requests[req.confirmation_id] = req

        request_fn = getattr(tool_context, "request_confirmation", None) if tool_context else None
        if callable(request_fn):
            try:
                request_fn(hint=summary, payload=preview)
            except TypeError:
                request_fn(hint=summary)

        return GateCheckResult(
            allowed=False,
            status="awaiting_confirmation",
            request=req,
            message=f"Paused awaiting explicit human confirmation ({req.confirmation_id}).",
        )
