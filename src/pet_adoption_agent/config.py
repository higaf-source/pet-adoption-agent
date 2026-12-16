"""Configuration loading with Secret Manager support, ADC defaults, and masked secrets."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

from .routing import (
    DEFAULT_BALANCED_MODEL,
    DEFAULT_FAST_MODEL,
    DEFAULT_REASONING_MODEL,
    ModelRouter,
)
from .security.secrets import SecretResolver, SecretValue

DEFAULT_GOOGLE_CLOUD_LOCATION = "global"
DEFAULT_MODEL = DEFAULT_BALANCED_MODEL

SessionBackend = Literal["sqlite", "vertex_ai", "in_memory"]
MemoryBackend = Literal["sqlite_vector", "vertex_memory_bank", "in_memory"]


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None or not value.strip():
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _parse_int(value: str | None, default: int, *, minimum: int, maximum: int) -> int:
    if value is None or not value.strip():
        return default
    try:
        parsed = int(value.strip())
    except ValueError:
        return default
    return max(minimum, min(maximum, parsed))


def _coerce_secret(value: SecretValue | str | None) -> SecretValue | None:
    if value is None:
        return None
    if isinstance(value, SecretValue):
        return value if value else None
    cleaned = value.strip()
    return SecretValue(cleaned) if cleaned else None


@dataclass(frozen=True)
class Settings:
    """Runtime settings for the ADK pet adoption agent.

    All credential fields are wrapped in ``SecretValue`` so ``repr(settings)`` and
    structured logs can never expose raw API keys or database passwords.
    """

    # Authentication & secrets
    gemini_api_key: SecretValue | None = field(default=None)
    rescuegroups_api_key: SecretValue | None = field(default=None)
    session_db_url: SecretValue | None = field(default=None)
    use_google_cloud: bool = False
    google_cloud_project: str | None = None
    google_cloud_location: str = DEFAULT_GOOGLE_CLOUD_LOCATION
    enable_secret_manager: bool = False

    # Strategic model routing tiers (current Gemini 3.x models)
    fast_model: str = DEFAULT_FAST_MODEL
    balanced_model: str = DEFAULT_BALANCED_MODEL
    reasoning_model: str = DEFAULT_REASONING_MODEL
    use_interactions_api: bool = False

    # Sessions & long-term memory
    app_name: str = "pet_adoption_agent"
    session_backend: SessionBackend = "sqlite"
    memory_backend: MemoryBackend = "sqlite_vector"
    data_dir: str = ".pet_adoption_data"
    agent_engine_id: str | None = None

    # Context compaction & caching
    compaction_interval: int = 4
    compaction_overlap_size: int = 1
    compaction_token_threshold: int = 12000
    compaction_event_retention_size: int = 2
    enable_context_cache: bool = True
    context_cache_min_tokens: int = 2048
    context_cache_ttl_seconds: int = 600

    # Guardrails, self-eval & HITL
    enable_cloud_dlp: bool = False
    model_armor_template: str | None = None
    enable_self_eval_loop: bool = True
    self_eval_max_iterations: int = 2
    hitl_ttl_seconds: int = 600

    # Observability
    log_level: str = "WARNING"
    otel_otlp_endpoint: str | None = None
    otel_export_cloud_trace: bool = False
    otel_console_export: bool = False

    # Search behavior
    enable_web_search: bool = True
    use_sample_data: bool = False
    default_radius_miles: int = 25
    max_results: int = 8
    request_timeout_seconds: float = 15.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "gemini_api_key", _coerce_secret(self.gemini_api_key))
        object.__setattr__(self, "rescuegroups_api_key", _coerce_secret(self.rescuegroups_api_key))
        object.__setattr__(self, "session_db_url", _coerce_secret(self.session_db_url))

    @property
    def gemini_model(self) -> str:
        """Backward-compatible alias for the primary balanced model."""
        return self.balanced_model

    @property
    def auth_mode(self) -> Literal["google_cloud_adc", "api_key", "unconfigured"]:
        """Return the active Gemini authentication backend."""
        if self.use_google_cloud:
            return "google_cloud_adc"
        if self.gemini_api_key:
            return "api_key"
        return "unconfigured"

    @property
    def resolved_memory_db_path(self) -> Path:
        """Path to the local SQLite database for semantic memory, shortlists, and inquiries."""
        return Path(self.data_dir) / "memory.sqlite3"

    @property
    def resolved_session_db_url(self) -> str:
        """Async SQLAlchemy URL for ADK ``DatabaseSessionService``."""
        if self.session_db_url:
            return self.session_db_url.get_secret_value()
        db_path = (Path(self.data_dir) / "sessions.sqlite3").resolve()
        return f"sqlite+aiosqlite:///{db_path}"

    def build_model_router(self) -> ModelRouter:
        """Build a ``ModelRouter`` configured with this instance's model tiers."""
        return ModelRouter(
            fast_model=self.fast_model,
            balanced_model=self.balanced_model,
            reasoning_model=self.reasoning_model,
        )

    def apply_genai_env_defaults(self) -> None:
        """Export non-empty auth settings for ADK's internal ``google-genai`` client."""
        if self.use_google_cloud:
            os.environ["GOOGLE_GENAI_USE_ENTERPRISE"] = "true"
            os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "true"
            if self.google_cloud_project:
                os.environ["GOOGLE_CLOUD_PROJECT"] = self.google_cloud_project
            os.environ["GOOGLE_CLOUD_LOCATION"] = self.google_cloud_location
        elif self.gemini_api_key:
            os.environ["GOOGLE_GENAI_USE_ENTERPRISE"] = "false"
            os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "false"
            os.environ["GEMINI_API_KEY"] = self.gemini_api_key.get_secret_value()

    @classmethod
    def from_env(
        cls,
        *,
        dotenv_path: str | None = None,
        use_sample_data: bool = False,
        enable_web_search: bool | None = None,
        use_google_cloud: bool | None = None,
        load_env_file: bool = True,
        secret_resolver: SecretResolver | None = None,
    ) -> Settings:
        """Load settings from ``.env``, environment variables, and Secret Manager (if enabled)."""
        if load_env_file:
            load_dotenv(dotenv_path=dotenv_path, override=False)

        project = (os.getenv("GOOGLE_CLOUD_PROJECT") or "").strip() or None
        location = (os.getenv("GOOGLE_CLOUD_LOCATION") or DEFAULT_GOOGLE_CLOUD_LOCATION).strip()
        enable_sm = _parse_bool(os.getenv("ENABLE_SECRET_MANAGER"), default=False)

        resolver = secret_resolver or SecretResolver(
            project_id=project,
            enable_secret_manager=enable_sm,
        )

        gemini_key = resolver.resolve("GEMINI_API_KEY", secret_name="gemini-api-key")
        rescuegroups_key = resolver.resolve("RESCUEGROUPS_API_KEY", secret_name="rescuegroups-api-key")
        session_db_url = resolver.resolve("SESSION_DB_URL", secret_name="session-db-url")

        if use_google_cloud is not None:
            resolved_use_gcp = use_google_cloud
        else:
            raw_enterprise = (os.getenv("GOOGLE_GENAI_USE_ENTERPRISE") or "").strip()
            raw_vertex = (os.getenv("GOOGLE_GENAI_USE_VERTEXAI") or "").strip()
            if raw_enterprise or raw_vertex:
                resolved_use_gcp = _parse_bool(raw_enterprise, False) or _parse_bool(raw_vertex, False)
            else:
                resolved_use_gcp = project is not None and gemini_key is None

        raw_session_backend = (os.getenv("SESSION_BACKEND") or "sqlite").strip().lower()
        session_backend: SessionBackend = (
            raw_session_backend if raw_session_backend in {"sqlite", "vertex_ai", "in_memory"} else "sqlite"  # type: ignore[assignment]
        )

        raw_memory_backend = (os.getenv("MEMORY_BACKEND") or "sqlite_vector").strip().lower()
        memory_backend: MemoryBackend = (
            raw_memory_backend
            if raw_memory_backend in {"sqlite_vector", "vertex_memory_bank", "in_memory"}
            else "sqlite_vector"  # type: ignore[assignment]
        )

        balanced_override = (os.getenv("GEMINI_MODEL_BALANCED") or os.getenv("GEMINI_MODEL") or DEFAULT_BALANCED_MODEL).strip()

        web_search = (
            enable_web_search
            if enable_web_search is not None
            else _parse_bool(os.getenv("ENABLE_WEB_SEARCH"), default=True)
        )

        return cls(
            gemini_api_key=gemini_key,
            rescuegroups_api_key=rescuegroups_key,
            session_db_url=session_db_url,
            use_google_cloud=resolved_use_gcp,
            google_cloud_project=project,
            google_cloud_location=location or DEFAULT_GOOGLE_CLOUD_LOCATION,
            enable_secret_manager=enable_sm,
            fast_model=(os.getenv("GEMINI_MODEL_FAST") or DEFAULT_FAST_MODEL).strip(),
            balanced_model=balanced_override or DEFAULT_BALANCED_MODEL,
            reasoning_model=(os.getenv("GEMINI_MODEL_REASONING") or DEFAULT_REASONING_MODEL).strip(),
            use_interactions_api=_parse_bool(os.getenv("GEMINI_USE_INTERACTIONS_API"), default=False),
            session_backend=session_backend,
            memory_backend=memory_backend,
            data_dir=(os.getenv("PET_ADOPTION_DATA_DIR") or ".pet_adoption_data").strip(),
            agent_engine_id=(os.getenv("AGENT_ENGINE_ID") or "").strip() or None,
            compaction_interval=_parse_int(os.getenv("COMPACTION_INTERVAL"), 4, minimum=2, maximum=50),
            compaction_overlap_size=_parse_int(os.getenv("COMPACTION_OVERLAP_SIZE"), 1, minimum=0, maximum=10),
            compaction_token_threshold=_parse_int(
                os.getenv("COMPACTION_TOKEN_THRESHOLD"), 12000, minimum=1000, maximum=500000
            ),
            compaction_event_retention_size=_parse_int(
                os.getenv("COMPACTION_EVENT_RETENTION_SIZE"), 2, minimum=1, maximum=20
            ),
            enable_context_cache=_parse_bool(os.getenv("ENABLE_CONTEXT_CACHE"), default=True),
            context_cache_min_tokens=_parse_int(
                os.getenv("CONTEXT_CACHE_MIN_TOKENS"), 2048, minimum=512, maximum=100000
            ),
            context_cache_ttl_seconds=_parse_int(
                os.getenv("CONTEXT_CACHE_TTL_SECONDS"), 600, minimum=60, maximum=86400
            ),
            enable_cloud_dlp=_parse_bool(os.getenv("ENABLE_CLOUD_DLP"), default=False),
            model_armor_template=(os.getenv("MODEL_ARMOR_TEMPLATE") or "").strip() or None,
            enable_self_eval_loop=_parse_bool(os.getenv("ENABLE_SELF_EVAL_LOOP"), default=True),
            self_eval_max_iterations=_parse_int(
                os.getenv("SELF_EVAL_MAX_ITERATIONS"), 2, minimum=1, maximum=4
            ),
            hitl_ttl_seconds=_parse_int(os.getenv("HITL_TTL_SECONDS"), 600, minimum=60, maximum=3600),
            log_level=(os.getenv("LOG_LEVEL") or "WARNING").strip().upper(),
            otel_otlp_endpoint=(os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT") or "").strip() or None,
            otel_export_cloud_trace=_parse_bool(os.getenv("OTEL_EXPORT_CLOUD_TRACE"), default=False),
            otel_console_export=_parse_bool(os.getenv("OTEL_CONSOLE_EXPORT"), default=False),
            enable_web_search=web_search,
            use_sample_data=use_sample_data,
            default_radius_miles=_parse_int(os.getenv("DEFAULT_RADIUS_MILES"), 25, minimum=1, maximum=500),
            max_results=_parse_int(os.getenv("MAX_RESULTS"), 8, minimum=1, maximum=25),
        )
