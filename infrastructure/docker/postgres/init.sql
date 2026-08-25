-- =============================================================================
-- AegisAI PostgreSQL Initialization Script
-- Runs once when the container is first created.
-- =============================================================================

-- Enable pgvector extension on primary db (required for Phase 3: RAG)
CREATE EXTENSION IF NOT EXISTS vector;

-- Enable UUID generation on primary db
CREATE EXTENSION IF NOT EXISTS "pgcrypto";

-- Create test database for integration testing
CREATE DATABASE aegisai_test OWNER aegisai;

-- Connect to test db and enable extensions
\c aegisai_test
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS "pgcrypto";

-- Reconnect to primary db
\c aegisai

-- Verify extensions are available
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector') THEN
        RAISE EXCEPTION 'pgvector extension failed to install';
    END IF;
    RAISE NOTICE 'pgvector extension: OK';
    RAISE NOTICE 'AegisAI database initialization complete';
END $$;

