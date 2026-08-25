"""AegisAI — Database package."""

from aegisai.database.connection import (
    check_database_health,
    close_db,
    get_db,
    get_db_session,
    get_engine,
    get_session_factory,
    init_db,
)
from aegisai.database.models import (
    Base,
    Document,
    DocumentChunk,
    RequestTrace,
    SchemaMetadata,
    Tenant,
    User,
)

__all__ = [
    "Base",
    "Document",
    "DocumentChunk",
    "RequestTrace",
    "SchemaMetadata",
    "Tenant",
    "User",
    "check_database_health",
    "close_db",
    "get_db",
    "get_db_session",
    "get_engine",
    "get_session_factory",
    "init_db",
]
