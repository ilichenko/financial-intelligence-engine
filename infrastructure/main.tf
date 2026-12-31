terraform {
  required_version = ">= 1.5"
  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 7.4"
    }
  }
}

variable "project" { type = string }
variable "region" { type = string }
variable "image" { type = string }
variable "bucket" { type = string }
variable "sql_instance" { type = string }
variable "service_account" { type = string }
variable "ai_provider" {
  type    = string
  default = "extractive"
  validation {
    condition     = contains(["extractive", "vertex"], var.ai_provider)
    error_message = "Use extractive or vertex for Cloud Run."
  }
}
variable "vertex_model" {
  type    = string
  default = ""
}

provider "google" {
  project = var.project
  region  = var.region
}

# Existing Cloud SQL instance, bucket, service account and secret versions are supplied
# by the operator. Secret payloads remain outside Terraform state.
resource "google_cloud_run_v2_service" "engine" {
  name                = "financial-intelligence-engine"
  location            = var.region
  deletion_protection = true
  ingress             = "INGRESS_TRAFFIC_ALL"

  lifecycle {
    precondition {
      condition     = var.ai_provider != "vertex" || length(trimspace(var.vertex_model)) > 0
      error_message = "Set vertex_model when using Vertex AI."
    }
  }

  template {
    service_account       = var.service_account
    execution_environment = "EXECUTION_ENVIRONMENT_GEN2"
    containers {
      image = var.image
      ports { container_port = 8080 }
      env {
        name  = "APP_ENV"
        value = "staging"
      }
      env {
        name  = "REPORT_UPLOAD_DIR"
        value = "/reports"
      }
      env {
        name  = "AI_PROVIDER"
        value = var.ai_provider
      }
      env {
        name  = "GOOGLE_CLOUD_PROJECT"
        value = var.project
      }
      env {
        name  = "GOOGLE_CLOUD_LOCATION"
        value = var.region
      }
      env {
        name  = "VERTEX_MODEL"
        value = var.vertex_model
      }
      env {
        name = "DATABASE_URL"
        value_source {
          secret_key_ref {
            secret  = "fie-database-url"
            version = "latest"
          }
        }
      }
      env {
        name = "APP_USERNAME"
        value_source {
          secret_key_ref {
            secret  = "fie-username"
            version = "latest"
          }
        }
      }
      env {
        name = "APP_PASSWORD"
        value_source {
          secret_key_ref {
            secret  = "fie-password"
            version = "latest"
          }
        }
      }
      volume_mounts {
        name       = "reports"
        mount_path = "/reports"
      }
      volume_mounts {
        name       = "cloudsql"
        mount_path = "/cloudsql"
      }
    }
    volumes {
      name = "reports"
      gcs {
        bucket        = var.bucket
        mount_options = ["uid=10001", "gid=10001"]
      }
    }
    volumes {
      name = "cloudsql"
      cloud_sql_instance { instances = [var.sql_instance] }
    }
  }
}

output "url" { value = google_cloud_run_v2_service.engine.uri }
