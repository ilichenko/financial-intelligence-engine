CREATE TABLE IF NOT EXISTS fie.reconciliation_jobs (
    id UUID PRIMARY KEY,
    document_id UUID NOT NULL REFERENCES fie.reports(id) ON DELETE CASCADE,
    status TEXT NOT NULL DEFAULT 'queued' CHECK (status IN ('queued','running','completed','failed')),
    attempts INTEGER NOT NULL DEFAULT 0,
    lease_until TIMESTAMPTZ,
    result JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (document_id)
);
