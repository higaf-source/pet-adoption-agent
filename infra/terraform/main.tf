locals {
  name_prefix = "${var.service_name}-${var.environment}"
  common_labels = {
    app         = var.service_name
    environment = var.environment
    managed_by  = "terraform"
  }

  required_apis = toset(compact([
    "aiplatform.googleapis.com",
    "secretmanager.googleapis.com",
    "cloudtrace.googleapis.com",
    "logging.googleapis.com",
    "monitoring.googleapis.com",
    "artifactregistry.googleapis.com",
    var.enable_cloud_dlp ? "dlp.googleapis.com" : "",
    var.enable_model_armor ? "modelarmor.googleapis.com" : "",
    var.deploy_cloud_run ? "run.googleapis.com" : "",
  ]))

  # Secret containers only — secret versions are populated out-of-band via
  # `gcloud secrets versions add` so plaintext keys never enter Terraform state.
  secret_ids = toset([
    "rescuegroups-api-key",
    "gemini-api-key",
    "session-db-url",
  ])
}

resource "google_project_service" "enabled" {
  for_each           = local.required_apis
  project            = var.project_id
  service            = each.value
  disable_on_destroy = false
}

# Least-privilege runtime identity (no static JSON keys created).
resource "google_service_account" "agent" {
  account_id   = "${var.service_name}-${var.environment}"
  display_name = "Pet Adoption Agent (${var.environment})"
  description  = "Least-privilege service account for the ADK Pet Adoption Agent runtime."
  depends_on   = [google_project_service.enabled]
}

resource "google_project_iam_member" "aiplatform_user" {
  project = var.project_id
  role    = "roles/aiplatform.user"
  member  = "serviceAccount:${google_service_account.agent.email}"
}

resource "google_project_iam_member" "cloud_trace_agent" {
  project = var.project_id
  role    = "roles/cloudtrace.agent"
  member  = "serviceAccount:${google_service_account.agent.email}"
}

resource "google_project_iam_member" "log_writer" {
  project = var.project_id
  role    = "roles/logging.logWriter"
  member  = "serviceAccount:${google_service_account.agent.email}"
}

resource "google_project_iam_member" "dlp_user" {
  count   = var.enable_cloud_dlp ? 1 : 0
  project = var.project_id
  role    = "roles/dlp.user"
  member  = "serviceAccount:${google_service_account.agent.email}"
}

# Secret Manager containers with per-secret IAM bindings (never project-wide accessor).
resource "google_secret_manager_secret" "app_secrets" {
  for_each  = local.secret_ids
  secret_id = each.value
  labels    = local.common_labels

  replication {
    auto {}
  }

  depends_on = [google_project_service.enabled]
}

resource "google_secret_manager_secret_iam_member" "agent_accessor" {
  for_each  = google_secret_manager_secret.app_secrets
  secret_id = each.value.secret_id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.agent.email}"
}

# Staging bucket for `adk deploy agent_engine` and ADK artifacts.
resource "google_storage_bucket" "staging" {
  name                        = "${var.project_id}-${local.name_prefix}-staging"
  location                    = var.region
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"
  labels                      = local.common_labels

  versioning {
    enabled = true
  }

  lifecycle_rule {
    condition {
      age = 30
    }
    action {
      type = "Delete"
    }
  }
}

resource "google_storage_bucket_iam_member" "staging_object_admin" {
  bucket = google_storage_bucket.staging.name
  role   = "roles/storage.objectAdmin"
  member = "serviceAccount:${google_service_account.agent.email}"
}

# Artifact Registry repository for container builds (`Dockerfile` / `adk deploy cloud_run`).
resource "google_artifact_registry_repository" "containers" {
  location      = var.region
  repository_id = local.name_prefix
  format        = "DOCKER"
  description   = "Container images for the Pet Adoption Agent."
  labels        = local.common_labels
  depends_on    = [google_project_service.enabled]
}

# Log-based metric tracking policy guardrail blocks and unhandled tool errors.
resource "google_logging_metric" "guardrail_blocks" {
  name        = "${replace(local.name_prefix, "-", "_")}_guardrail_blocks"
  description = "Count of user inputs blocked by AdoptionPolicyGuardrailPlugin."
  filter      = "jsonPayload.service=\"${var.service_name}\" AND jsonPayload.event=\"guardrail_blocked_input\""

  metric_descriptor {
    metric_kind = "DELTA"
    value_type  = "INT64"
  }

  depends_on = [google_project_service.enabled]
}

# Optional Cloud Run v2 deployment hosting the ADK API server.
resource "google_cloud_run_v2_service" "agent" {
  count    = var.deploy_cloud_run ? 1 : 0
  name     = local.name_prefix
  location = var.region
  labels   = local.common_labels

  template {
    service_account = google_service_account.agent.email

    scaling {
      min_instance_count = 0
      max_instance_count = 5
    }

    containers {
      image = var.container_image

      ports {
        container_port = 8080
      }

      env {
        name  = "GOOGLE_GENAI_USE_ENTERPRISE"
        value = "true"
      }
      env {
        name  = "GOOGLE_CLOUD_PROJECT"
        value = var.project_id
      }
      env {
        name  = "GOOGLE_CLOUD_LOCATION"
        value = var.gemini_location
      }
      env {
        name  = "ENABLE_SECRET_MANAGER"
        value = "true"
      }
      env {
        name  = "ENABLE_CLOUD_DLP"
        value = tostring(var.enable_cloud_dlp)
      }
      env {
        name  = "OTEL_EXPORT_CLOUD_TRACE"
        value = "true"
      }
      env {
        name  = "LOG_LEVEL"
        value = "INFO"
      }
      env {
        name  = "AGENT_ENGINE_ID"
        value = var.agent_engine_id
      }
      env {
        name  = "SESSION_BACKEND"
        value = var.agent_engine_id != "" ? "vertex_ai" : "sqlite"
      }
      env {
        name  = "MEMORY_BACKEND"
        value = var.agent_engine_id != "" ? "vertex_memory_bank" : "sqlite_vector"
      }

      resources {
        limits = {
          cpu    = "1"
          memory = "1Gi"
        }
      }
    }
  }

  depends_on = [
    google_project_service.enabled,
    google_secret_manager_secret_iam_member.agent_accessor,
  ]
}
