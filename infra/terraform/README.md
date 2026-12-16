# Infrastructure as Code (Terraform) & ADK CLI Deployment

Provisions the Google Cloud foundation for `pet-adoption-agent`:
- Required APIs (`aiplatform`, `secretmanager`, `cloudtrace`, `logging`, `monitoring`, `artifactregistry`, plus optional `dlp`, `modelarmor`, `run`).
- Least-privilege runtime service account (`roles/aiplatform.user`, `roles/cloudtrace.agent`, `roles/logging.logWriter`, optional `roles/dlp.user`).
- **Secret Manager** containers (`rescuegroups-api-key`, `gemini-api-key`, `session-db-url`) with **per-secret** `roles/secretmanager.secretAccessor` bindings (no plaintext values stored in Terraform state).
- GCS staging bucket (uniform access, public access prevention, versioning, 30-day lifecycle) and Artifact Registry Docker repo.
- Cloud Logging metric tracking `guardrail_blocked_input` events.
- Optional Cloud Run v2 service running `adk api_server`.

## 1. Provision Resources

```bash
cd infra/terraform
cp terraform.tfvars.example terraform.tfvars
# Edit terraform.tfvars with your project_id
terraform init
terraform fmt -check
terraform validate
terraform plan -out=tfplan
terraform apply tfplan
```

## 2. Populate Secrets Safely (Out-of-Band)

Never commit secret values or paste them into `.tfvars`:

```bash
printf '%s' 'YOUR_RESCUEGROUPS_KEY' | gcloud secrets versions add rescuegroups-api-key --data-file=-
# Optional (only needed if using Cloud SQL/Postgres instead of local SQLite or VertexAiSessionService):
# printf '%s' 'postgresql+asyncpg://...' | gcloud secrets versions add session-db-url --data-file=-
```

## 3. Deploy with the Google ADK CLI (`adk`)

### Option A: Deploy to Vertex AI Agent Engine
```bash
adk deploy agent_engine \
  --project=YOUR_PROJECT_ID \
  --region=us-central1 \
  --display_name="Pet Adoption Agent" \
  --service_account=pet-adoption-agent-dev@YOUR_PROJECT_ID.iam.gserviceaccount.com \
  --otel_to_cloud \
  --artifact_service_uri=gs://YOUR_PROJECT_ID-pet-adoption-agent-dev-staging \
  src/pet_adoption_agent
```

### Option B: Deploy to Cloud Run
```bash
adk deploy cloud_run \
  --project=YOUR_PROJECT_ID \
  --region=us-central1 \
  --service_name=pet-adoption-agent-dev \
  --python_version=3.12 \
  --otel_to_cloud \
  --with_ui \
  --env GOOGLE_GENAI_USE_ENTERPRISE=true \
  --env ENABLE_SECRET_MANAGER=true \
  src/pet_adoption_agent \
  -- --service-account=pet-adoption-agent-dev@YOUR_PROJECT_ID.iam.gserviceaccount.com --no-allow-unauthenticated
```
