"""Bounded supervisor decisions for the checkpointed research specialists."""

import os
from typing import Literal, Protocol

from openai import OpenAI, OpenAIError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.services.model_usage import record_model_usage

SupervisorRoute = Literal["financial", "narrative", "parallel", "verify", "finish"]
MAX_SUPERVISOR_DECISIONS = 4


class SupervisorDecision(BaseModel):
    """One proposed next step and its purpose."""

    model_config = ConfigDict(extra="forbid")
    next_agent: SupervisorRoute
    objective: str = Field(min_length=1, max_length=400)


class Supervisor(Protocol):
    def decide(self, question: str, available: list[SupervisorRoute]) -> SupervisorDecision:
        """Choose from the routes currently permitted by Python."""
        ...


class ModelSupervisor:
    """Ask the configured chat model for a structured routing decision."""

    def decide(self, question: str, available: list[SupervisorRoute]) -> SupervisorDecision:
        provider = os.getenv("AI_PROVIDER", "extractive").strip().lower()
        if provider == "local":
            client = OpenAI(
                base_url=os.getenv("LOCAL_BASE_URL", "http://localhost:11434/v1"),
                api_key=os.getenv("LOCAL_API_KEY", "local-model"),
                timeout=30,
                max_retries=0,
            )
            model = os.getenv("LOCAL_MODEL", "gpt-oss:20b")
        elif provider == "openai" and os.getenv("OPENAI_API_KEY"):
            client = OpenAI(timeout=30, max_retries=0)
            model = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
        elif provider == "vertex":
            from app.services.vertex_model import vertex_client

            client, model = vertex_client(timeout=30)
        else:
            raise RuntimeError("Supervisor model is not configured.")
        try:
            response = client.chat.completions.create(
                model=model,
                temperature=0,
                response_format={"type": "json_object"},
                messages=[
                    {
                        "role": "system",
                        "content": "Coordinate financial research. Return JSON with next_agent and objective. Choose only an available route. parallel runs financial and narrative evidence search together; verify checks the gathered evidence and prepares the answer; finish ends the workflow.",
                    },
                    {
                        "role": "user",
                        "content": f"Question: {question}\nAvailable routes: {', '.join(available)}",
                    },
                ],
            )
            record_model_usage(response)
            return SupervisorDecision.model_validate_json(response.choices[0].message.content or "")
        except (OpenAIError, ValidationError, IndexError) as exc:
            raise RuntimeError("Supervisor model did not return a usable decision.") from exc


def fallback_decision(available: list[SupervisorRoute]) -> SupervisorDecision:
    """Choose a deterministic route when a model decision cannot be used."""
    for route in ("parallel", "financial", "narrative", "verify", "finish"):
        if route in available:
            return SupervisorDecision(
                next_agent=route, objective="Continue the available research workflow."
            )
    raise ValueError("No supervisor routes are available.")
