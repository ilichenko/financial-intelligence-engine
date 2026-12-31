CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE fie.report_chunks (
    document_id UUID NOT NULL,
    page_number INTEGER NOT NULL CHECK (page_number > 0),
    chunk_index INTEGER NOT NULL CHECK (chunk_index >= 0),
    chunk_text TEXT NOT NULL,
    embedding_model TEXT NOT NULL,
    embedding vector NOT NULL,
    PRIMARY KEY (document_id, embedding_model, page_number, chunk_index),
    FOREIGN KEY (document_id, page_number)
        REFERENCES fie.report_pages (document_id, page_number)
        ON DELETE CASCADE
);
