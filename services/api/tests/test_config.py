"""Tests for application configuration validation."""

from __future__ import annotations

import pytest


class TestSettingsLoading:
    """Test that settings load correctly from environment variables."""

    def test_settings_load_with_valid_env(self) -> None:
        """Settings load successfully when all required vars are set."""
        from aegisai.config import get_settings

        settings = get_settings()
        assert settings.app_env == "development"
        assert settings.log_level == "DEBUG"
        assert settings.api_port == 8000

    def test_secret_key_is_secret_str(self) -> None:
        """SECRET_KEY must be a SecretStr and not expose its value in repr."""
        from aegisai.config import get_settings

        settings = get_settings()
        secret_repr = repr(settings.secret_key)
        # SecretStr hides the value
        assert "test-secret" not in secret_repr
        assert "**" in secret_repr or "SecretStr" in secret_repr

    def test_openrouter_api_key_is_secret_str(self) -> None:
        """OPENROUTER_API_KEY must be a SecretStr."""
        from aegisai.config import get_settings

        settings = get_settings()
        key_repr = repr(settings.openrouter_api_key)
        assert "test-key" not in key_repr

    def test_database_url_contains_expected_host(self) -> None:
        """DATABASE_URL is parsed and accessible."""
        from aegisai.config import get_settings

        settings = get_settings()
        db_url = settings.database_url_str
        assert "localhost" in db_url or "postgres" in db_url

    def test_is_development_flag(self) -> None:
        """is_development property returns True in development env."""
        from aegisai.config import get_settings

        settings = get_settings()
        assert settings.is_development is True
        assert settings.is_production is False

    def test_allowed_origins_is_list(self) -> None:
        """allowed_origins is parsed as a list."""
        from aegisai.config import get_settings

        settings = get_settings()
        assert isinstance(settings.allowed_origins, list)
        assert len(settings.allowed_origins) >= 1


class TestSettingsMissingRequired:
    """Test that missing required settings produce clear errors."""

    def test_missing_openrouter_key_raises_validation_error(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """ValidationError is raised when OPENROUTER_API_KEY is absent."""
        from pydantic import ValidationError as PydanticValidationError

        from aegisai.config import get_settings

        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        get_settings.cache_clear()

        with pytest.raises(PydanticValidationError) as exc_info:
            get_settings()

        errors = exc_info.value.errors()
        field_names = [e["loc"][0] for e in errors]
        assert "openrouter_api_key" in field_names

    def test_missing_secret_key_raises_validation_error(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """ValidationError is raised when SECRET_KEY is absent."""
        from pydantic import ValidationError as PydanticValidationError

        from aegisai.config import get_settings

        monkeypatch.delenv("SECRET_KEY", raising=False)
        get_settings.cache_clear()

        with pytest.raises(PydanticValidationError) as exc_info:
            get_settings()

        errors = exc_info.value.errors()
        field_names = [e["loc"][0] for e in errors]
        assert "secret_key" in field_names

    def test_invalid_app_env_raises_validation_error(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Invalid APP_ENV value raises a validation error."""
        from pydantic import ValidationError as PydanticValidationError

        from aegisai.config import get_settings

        monkeypatch.setenv("APP_ENV", "invalid_environment")
        get_settings.cache_clear()

        with pytest.raises(PydanticValidationError):
            get_settings()

    def test_invalid_log_level_raises_validation_error(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Invalid LOG_LEVEL raises a validation error."""
        from pydantic import ValidationError as PydanticValidationError

        from aegisai.config import get_settings

        monkeypatch.setenv("LOG_LEVEL", "VERBOSE")  # Not a valid level
        get_settings.cache_clear()

        with pytest.raises(PydanticValidationError):
            get_settings()


class TestSettingsCaching:
    """Test that settings are cached correctly."""

    def test_settings_are_cached(self) -> None:
        """get_settings() returns the same object on repeated calls."""
        from aegisai.config import get_settings

        settings1 = get_settings()
        settings2 = get_settings()
        assert settings1 is settings2

    def test_cache_clear_reloads_settings(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """After cache_clear(), new env values are picked up."""
        from aegisai.config import get_settings

        monkeypatch.setenv("LOG_LEVEL", "WARNING")
        get_settings.cache_clear()

        settings = get_settings()
        assert settings.log_level == "WARNING"
