"""Single-user HTTP Basic authentication for the local prototype."""

import os
import secrets

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBasic, HTTPBasicCredentials

basic_auth = HTTPBasic(auto_error=False)


def require_auth(credentials: HTTPBasicCredentials | None = Depends(basic_auth)) -> None:
    """Require configured credentials before serving protected endpoints."""
    expected_username = os.getenv("APP_USERNAME", "")
    expected_password = os.getenv("APP_PASSWORD", "")
    if not expected_username or not expected_password:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Set APP_USERNAME and APP_PASSWORD in .env to enable access.",
        )
    username_matches = credentials is not None and secrets.compare_digest(
        credentials.username.encode(), expected_username.encode()
    )
    password_matches = credentials is not None and secrets.compare_digest(
        credentials.password.encode(), expected_password.encode()
    )
    if not (username_matches and password_matches):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password.",
            headers={"WWW-Authenticate": "Basic"},
        )
