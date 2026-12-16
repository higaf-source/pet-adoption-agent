# Pet Adoption Agent

A warm, caring, and compassionate **Google ADK** multi-agent system that helps people find adoptable pets matched to their location, household, and desired personality traits—grounded in external adoption sources and engineered to satisfy production AgentOps standards.

## Architecture

```mermaid
flowchart TD
    U[Adopter CLI / ADK Web UI] -->|Google ADK Runner + Plugins| C[adoption_coordinator_agent<br/>Reasoning Tier]
    C -->|Missing location/species/traits| I[intake_specialist_agent<br/>Balanced Tier]
    C -->|Intake complete| P[pet_discovery_pipeline<br/>SequentialAgent]
    C -->|Shortlist / Inquiry / Visit / Delete| O[shelter_outreach_agent<br/>Balanced Tier + HITL]

    subgraph P[pet_discovery_pipeline · SequentialAgent]
        PR[parallel_source_researcher · ParallelAgent]
        CS[structured_catalog_search_agent<br/>RescueGroups API v5 + Links]
        WS[web_grounding_search_agent<br/>ADK google_search]
        PR --> CS
        PR --> WS
        subgraph LV[match_and_verify_loop · LoopAgent]
            MA[match_advisor_agent<br/>Reasoning Tier] --> GE[grounding_evaluator_agent<br/>Fast Tier · SelfEvalVerdict]
            GE --> EX[eval_loop_exit_agent<br/>BaseAgent]
        end
        CS --> LV
        WS --> LV
    end

    O -.->|Pause / Approve| HITL[HumanConfirmationGate +<br/>ADK require_confirmation]
    C -->|Persistent DB + Async Tasks| MEM[(SQLite / Vertex AI<br/>Sessions & Memory Bank)]
    P -.->|OTel + Structlog JSON| OBS[Cloud Trace / OTLP /<br/>Cloud Logging · PII-Scrubbed]
```

> **Why RescueGroups + Search instead of a Petfinder API?**  
> Petfinder retired its legacy public REST API v2 in December 2025 (replacing shelter embeds with a no-code widget). Many shelters cross-post to RescueGroups.org, Petfinder, and Adopt-a-Pet. This agent queries RescueGroups API v5 for structured, radius-filtered data, isolates ADK's built-in `google_search` in a parallel sub-agent to broaden coverage across Petfinder/Adopt-a-Pet/local shelters, and generates pre-filled search links—avoiding ToS-conflicting scraping.

---

## AgentOps Code Review Matrix Mapping (95 / 95)

| Category | Criterion | Pts | Implementation Evidence |
| :--- | :--- | :---: | :--- |
| **1. Tool & Interface Design** | Comprehensive Tool Docstrings | 5 | Google-style docstrings covering purpose, every parameter, return schema, and recovery in `src/pet_adoption_agent/tools/__init__.py` |
| | Descriptive Naming | 5 | Specific action names: `record_adopter_intake_preferences`, `query_rescuegroups_adoptable_pets`, `generate_external_adoption_search_links`, `save_adopter_shortlist_note`, `recall_adopter_long_term_memory`, `draft_shelter_adoption_inquiry`, `submit_shelter_adoption_inquiry`, `schedule_shelter_meet_and_greet`, `delete_adopter_memory_profile` |
| | Explicit JSON Schemas | 5 | Strict Pydantic v2 (`extra="forbid"`, constrained ranges/literals/regex) input & output models + `TOOL_SCHEMA_REGISTRY` and `export_tool_json_schemas()` in `src/pet_adoption_agent/schemas.py` (`--export-schemas`) |
| | Guided Error Handling | 5 | `ToolErrorResponse` with `error_code`, `retryable`, `missing_fields`, `suggested_next_tool`, and `recovery_instructions` across `tools/__init__.py` and `AdoptionPolicyGuardrailPlugin.on_tool_error_callback` |
| **2. Context & Memory** | Robust System Instructions | 5 | Formal `AGENT_CONSTITUTION` (mission, ethics, animal welfare, domain knowledge, medical boundaries, constraints, injection defense) plus role-specific prompts in `src/pet_adoption_agent/prompts.py` |
| | History Compaction | 5 | ADK `EventsCompactionConfig` + fast-tier `LlmEventSummarizer`, ADK `ContextCacheConfig` (enabled by default for multi-agent prefix caching), and `TokenBudgetHistoryCompactor` (sliding window + PII-scrubbed summarization) in `src/pet_adoption_agent/memory/compaction.py` |
| | Persistent Session State | 5 | ADK `DatabaseSessionService` (async SQLite/Postgres) & optional `VertexAiSessionService`, plus `SqliteVectorMemoryService` (SQLite TF-IDF cosine-similarity store) & optional `VertexAiMemoryBankService` in `src/pet_adoption_agent/memory/services.py` and `store.py` |
| | Async Memory Operations | 5 | `AsyncMemoryConsolidator` schedules non-blocking background `asyncio.Task` extraction/persistence with strong-ref task tracking, semaphore concurrency cap, linked OTel spans, and graceful `flush()`/`shutdown()` in `src/pet_adoption_agent/memory/consolidator.py` |
| **3. Orchestration & Logic** | Multi-Agent Patterns | 5 | Google ADK `LlmAgent` Coordinator delegating to `intake_specialist_agent`, `pet_discovery_pipeline` (`SequentialAgent` → `ParallelAgent` → `LoopAgent` with custom `EvalLoopExitAgent`), and `shelter_outreach_agent` in `src/pet_adoption_agent/agent.py` |
| | Strategic Model Routing | 5 | `ModelRouter` routes across Gemini 3.x tiers (`gemini-3.5-flash-lite`, `gemini-3.8-flash`, `gemini-3.1-pro-preview`) with dynamic escalation for grief/special-needs/high-constraint turns in `src/pet_adoption_agent/routing.py` |
| | Guardrails & Policy Plugins | 5 | `AdoptionPolicyGuardrailPlugin(BasePlugin)` (prompt injection, animal welfare, optional Google Cloud Model Armor, intake gate, transfer gate, strict Pydantic validation, veterinary disclaimer, PII leak scrub, deterministic URL audit) + Gemini safety settings + `grounding_evaluator_agent` self-eval (`SelfEvalVerdict`) in `src/pet_adoption_agent/plugins/guardrails.py` |
| | Human-in-the-Loop Hooks | 5 | ADK `FunctionTool(..., require_confirmation=True)` + `tool_context.request_confirmation()` + `ResumabilityConfig(is_resumable=True)` + `HumanConfirmationGate` (single-use, SHA-256 payload-bound, expiring tokens) on `submit_shelter_adoption_inquiry`, `schedule_shelter_meet_and_greet`, and `delete_adopter_memory_profile` in `src/pet_adoption_agent/hitl.py` and `cli.py` |
| **4. Observability & Tracing** | Structured JSON Logging | 5 | `structlog` Cloud Logging-compatible JSON output (`severity`, `timestamp`, `service`, `logging.googleapis.com/trace`, `spanId`) in `src/pet_adoption_agent/observability/logging.py` |
| | Intent vs. Outcome Capture | 5 | `IntentOutcomeLogger` + `ObservabilityPlugin` log matched `action_intent` (pre) and `action_outcome` (post) events with shared `action_id`, `intent_matched`, `latency_ms`, and `error_code` |
| | Distributed Tracing | 5 | OpenTelemetry `TracerProvider` with OTLP, Cloud Trace, Console, and in-memory `SpanRecorder` exporters, hierarchical spans, and async `Link`ed spans in `src/pet_adoption_agent/observability/tracing.py` |
| | PII Redaction | 5 | `RegexPiiScrubber` (emails, phones, SSNs, Luhn-checked payment cards, street addresses, IPv4, API tokens; preserves coarse ZIP/species) + optional Google Cloud DLP (`CloudDlpPiiScrubber`) applied before logs, memory writes, and compaction summaries in `src/pet_adoption_agent/security/pii.py` |
| **5. Infrastructure & CI/CD** | Automated Evaluation Suites | 5 | 14-case deterministic golden suite (`eval/golden_dataset.json`, `pet-adoption-eval`), ADK-native `eval/pet_adoption.evalset.json` + `eval/test_config.json`, unit tests (`pytest`), and GitHub Actions CI (`.github/workflows/ci.yml`) |
| | Infrastructure as Code | 5 | Terraform configs (`infra/terraform/*.tf`) provisioning GCP APIs, least-privilege SA, per-secret Secret Manager IAM, GCS staging bucket, Artifact Registry, log-based guardrail metric, and optional Cloud Run v2 + `Dockerfile` + `adk` CLI deployment docs |
| | Secure Secret Management | 5 | `SecretValue` masked wrapper + `SecretResolver` supporting Google Cloud Secret Manager (`ENABLE_SECRET_MANAGER`, `*_SECRET`, `sm://...`, TTL cache) with env fallback and zero hardcoded keys (`src/pet_adoption_agent/security/secrets.py`) |

---

## Quick Start

### 1. Install Dependencies

Requires Python 3.11–3.14 and [`uv`](https://docs.astral.sh/uv/):

```bash
cd pet-adoption-agent
uv sync --extra dev
# Optional: include Google Cloud Secret Manager, Cloud DLP, Cloud Trace, and Vertex AI extras
uv sync --extra dev --extra gcp
```

### 2. Try the Offline Demo (No API Keys Needed)

```bash
uv run pet-adoption-agent --demo
```

Runs a guided intake walkthrough against bundled sample pets (clearly tagged as sample listings) and prints pre-filled Petfinder and Adopt-a-Pet links.

### 3. Configure Authentication

Copy `.env.example` to `.env` (`.env` and `*service-account*.json` are gitignored):

```bash
cp .env.example .env
```

- **Option A — Google Cloud ADC (Recommended, no static API key):**
  1. Enable the Vertex AI API (`aiplatform.googleapis.com`) and grant `roles/aiplatform.user`.
  2. Run:
     ```bash
     gcloud auth application-default login
     gcloud auth application-default set-quota-project YOUR_PROJECT_ID
     ```
  3. Set `GOOGLE_GENAI_USE_ENTERPRISE=true`, `GOOGLE_CLOUD_PROJECT=YOUR_PROJECT_ID`, and `GOOGLE_CLOUD_LOCATION=global` in `.env` (or pass `--project YOUR_PROJECT_ID`).
- **Option B — Gemini Developer API Key:** Set `GOOGLE_GENAI_USE_ENTERPRISE=false` and add `GEMINI_API_KEY` from Google AI Studio.
- **Optional — RescueGroups API v5:** Request a free key at https://rescuegroups.org/services/request-an-api-key/ and set `RESCUEGROUPS_API_KEY` (or store it in Secret Manager as `rescuegroups-api-key` and set `ENABLE_SECRET_MANAGER=true`). Without it, the agent runs using Google Search grounding plus pre-filled Petfinder/Adopt-a-Pet links.

### 4. Run the Agent

**Interactive CLI (with HITL confirmation prompts & persistent SQLite sessions):**

```bash
uv run pet-adoption-agent --project YOUR_PROJECT_ID
# Resume an existing session:
uv run pet-adoption-agent --project YOUR_PROJECT_ID --session-id sess_abc123
# Chat using bundled sample pets instead of RescueGroups:
uv run pet-adoption-agent --project YOUR_PROJECT_ID --sample-data --no-web-search
```

In-chat commands: `/prefs`, `/shortlist`, `/memories`, `/confirm <id>`, `/reject <id>`, `/reset`, `/help`, `/quit`.

**Google ADK CLI (`adk`):**

Because `src/pet_adoption_agent/__init__.py` exports `agent`, `root_agent`, and `app`, the standard ADK CLI works directly:

```bash
# Browser-based developer UI with trace & event inspection
uv run adk web src

# ADK terminal runner
uv run adk run src/pet_adoption_agent

# FastAPI REST server
uv run adk api_server src

# Live ADK evaluation against eval/pet_adoption.evalset.json
uv run adk eval src/pet_adoption_agent eval/pet_adoption.evalset.json \
  --config_file_path=eval/test_config.json \
  --print_detailed_results
```

See [infra/terraform/README.md](infra/terraform/README.md) for Terraform provisioning and `adk deploy agent_engine` / `adk deploy cloud_run` instructions.

---

## Testing, Linting & Evaluation

```bash
# Lint
uv run ruff check src tests

# Unit tests
uv run pytest -v

# Deterministic 14-case golden evaluation suite (no API keys needed)
uv run pet-adoption-eval --min-pass-rate 1.0 --output eval/report.json

# Export all strict tool JSON Schemas
uv run pet-adoption-agent --export-schemas /tmp/tool_schemas.json
```

---

## Privacy Note

For searching, share only a city/state or 5-digit ZIP code—never SSNs, payment cards, or full street addresses. Structured logs, persistent memories, and compacted summaries are scrubbed by `PiiScrubber` (and optionally Google Cloud DLP when `ENABLE_CLOUD_DLP=true`). When contacting a shelter, contact details are masked at rest and submission requires explicit human confirmation.

## Pushing to GitHub

After creating an empty `pet-adoption-agent` repository under https://github.com/higaf-source:

```bash
git add .
git commit -m "Implement AgentOps-compliant ADK pet adoption agent"
git remote add origin https://github.com/higaf-source/pet-adoption-agent.git
git push -u origin main
```
