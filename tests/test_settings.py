import pytest
from pydantic import ValidationError

from app.settings import EnvironmentSettings


def test_staging_requires_persistent_storage_and_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("APP_ENV", "staging")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("APP_PASSWORD", raising=False)
    with pytest.raises(RuntimeError):
        EnvironmentSettings.from_environment().validate_deployment()


def test_invalid_environment_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_ENV", "prodution")
    with pytest.raises(ValidationError):
        EnvironmentSettings.from_environment()
