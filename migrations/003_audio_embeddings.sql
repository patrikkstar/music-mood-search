-- Эмбеддинги полных треков хранятся отдельно от разметки и описаний.
CREATE TABLE IF NOT EXISTS track_embeddings (
    track_id UUID NOT NULL REFERENCES tracks(id) ON DELETE CASCADE,
    embedding_model TEXT NOT NULL,
    graph_sha256 TEXT NOT NULL,
    audio_sha256 TEXT NOT NULL,
    embedding_contract JSONB NOT NULL,
    embedding REAL[] NOT NULL CHECK (
        array_ndims(embedding) = 1 AND cardinality(embedding) = 1280
    ),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (track_id, embedding_model, graph_sha256)
);
