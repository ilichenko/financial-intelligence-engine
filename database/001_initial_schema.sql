CREATE SCHEMA IF NOT EXISTS fie;

CREATE TABLE fie.reports (
    id UUID PRIMARY KEY,
    filename TEXT NOT NULL,
    file_path TEXT NOT NULL,
    company_name TEXT,
    filing_type TEXT,
    fiscal_year TEXT,
    source_url TEXT,
    metadata_confirmed BOOLEAN NOT NULL DEFAULT FALSE,
    page_count INTEGER NOT NULL CHECK (page_count > 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE fie.report_pages (
    document_id UUID NOT NULL REFERENCES fie.reports(id) ON DELETE CASCADE,
    page_number INTEGER NOT NULL CHECK (page_number > 0),
    text TEXT NOT NULL,
    year_tables JSONB NOT NULL DEFAULT '[]'::jsonb,
    PRIMARY KEY (document_id, page_number)
);
