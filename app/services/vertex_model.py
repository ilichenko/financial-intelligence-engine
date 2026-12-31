"""Vertex AI chat client using Application Default Credentials."""

import os

import google.auth
from google.auth.exceptions import GoogleAuthError
from google.auth.transport.requests import Request
from openai import OpenAI


def vertex_client(timeout: float = 180.0) -> tuple[OpenAI, str]:
    """Create a client with a freshly obtained access token."""
    project = os.getenv("GOOGLE_CLOUD_PROJECT", "").strip()
    location = os.getenv("GOOGLE_CLOUD_LOCATION", "global").strip()
    model = os.getenv("VERTEX_MODEL", "").strip()
    if not project or not location or not model:
        raise RuntimeError("Set GOOGLE_CLOUD_PROJECT, GOOGLE_CLOUD_LOCATION and VERTEX_MODEL.")
    try:
        credentials, _ = google.auth.default(
            scopes=["https://www.googleapis.com/auth/cloud-platform"]
        )
        credentials.refresh(Request())  # type: ignore[no-untyped-call]  # google-auth is untyped
    except GoogleAuthError as exc:
        raise RuntimeError("Vertex AI credentials are unavailable.") from exc
    if not credentials.token:
        raise RuntimeError("Vertex AI credentials did not supply an access token.")
    return (
        OpenAI(
            base_url=f"https://aiplatform.googleapis.com/v1/projects/{project}/locations/{location}/endpoints/openapi",
            api_key=credentials.token,
            timeout=timeout,
            max_retries=0,
        ),
        model,
    )
