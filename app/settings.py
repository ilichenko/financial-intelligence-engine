"""Environment checks for the shared application."""

import os
from typing import Literal

from pydantic import BaseModel, ConfigDict


class EnvironmentSettings(BaseModel):
    """Validate deployment settings before accepting requests."""

    model_config = ConfigDict(frozen=True)
    environment: Literal["development", "staging", "production"]
    database_configured: bool
    credentials_configured: bool

    @classmethod
    def from_environment(cls) -> "EnvironmentSettings":
        return cls.model_validate(
            {
                "environment": os.getenv("APP_ENV", "development"),
                "database_configured": bool(os.getenv("DATABASE_URL")),
                "credentials_configured": bool(
                    os.getenv("APP_USERNAME") and os.getenv("APP_PASSWORD")
                ),
            }
        )

    def validate_deployment(self) -> None:
        if self.environment != "development" and not (
            self.database_configured and self.credentials_configured
        ):
            raise RuntimeError("Staging and production require DATABASE_URL and app credentials.")
