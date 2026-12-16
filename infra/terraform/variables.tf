variable "project_id" {
  description = "Google Cloud project ID where Pet Adoption Agent resources will be provisioned."
  type        = string
}

variable "region" {
  description = "Primary Google Cloud region (e.g., us-central1)."
  type        = string
  default     = "us-central1"
}

variable "gemini_location" {
  description = "Gemini endpoint location (recommended: global for gemini-3.8-flash and ADK)."
  type        = string
  default     = "global"
}

variable "environment" {
  description = "Deployment environment label (dev, staging, prod)."
  type        = string
  default     = "dev"

  validation {
    condition     = contains(["dev", "staging", "prod"], var.environment)
    error_message = "environment must be one of: dev, staging, prod."
  }
}

variable "service_name" {
  description = "Base resource name prefix for the agent service."
  type        = string
  default     = "pet-adoption-agent"
}

variable "enable_cloud_dlp" {
  description = "Enable Google Cloud Sensitive Data Protection (DLP) API and IAM role for PII redaction."
  type        = bool
  default     = false
}

variable "enable_model_armor" {
  description = "Enable Google Cloud Model Armor API for additional prompt-injection guardrails."
  type        = bool
  default     = false
}

variable "deploy_cloud_run" {
  description = "Provision a Cloud Run v2 service hosting `adk api_server` using container_image."
  type        = bool
  default     = false
}

variable "container_image" {
  description = "Fully qualified container image URI in Artifact Registry (required when deploy_cloud_run = true)."
  type        = string
  default     = ""
}

variable "agent_engine_id" {
  description = "Optional Vertex AI Agent Engine ID for managed VertexAiSessionService and VertexAiMemoryBankService."
  type        = string
  default     = ""
}
