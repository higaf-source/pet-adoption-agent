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
