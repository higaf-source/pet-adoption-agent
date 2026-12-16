output "service_account_email" {
  description = "Least-privilege runtime service account email."
  value       = google_service_account.agent.email
}

output "secret_resource_names" {
  description = "Secret Manager resource names created (populate versions via gcloud)."
  value       = { for k, s in google_secret_manager_secret.app_secrets : k => s.name }
}

output "staging_bucket" {
  description = "GCS bucket for `adk deploy agent_engine` staging."
  value       = google_storage_bucket.staging.url
}

output "artifact_registry_repo" {
  description = "Docker repository URI prefix for container builds."
  value       = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.containers.repository_id}"
}

output "cloud_run_uri" {
  description = "Deployed Cloud Run service URI (null when deploy_cloud_run = false)."
  value       = var.deploy_cloud_run ? google_cloud_run_v2_service.agent[0].uri : null
}
