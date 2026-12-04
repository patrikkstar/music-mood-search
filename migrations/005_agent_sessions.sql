-- История хранится целыми завершёнными запусками, чтобы не разрывать tool calling.
CREATE TABLE IF NOT EXISTS agent_sessions (
    id UUID PRIMARY KEY,
    turns JSONB NOT NULL DEFAULT '[]'::jsonb
        CHECK (jsonb_typeof(turns) = 'array'),
    selected_track_ids UUID[] NOT NULL DEFAULT '{}'
        CHECK (cardinality(selected_track_ids) <= 10),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Повтор того же request_id возвращает ответ без повторного вызова модели.
CREATE TABLE IF NOT EXISTS agent_turns (
    request_id UUID PRIMARY KEY,
    session_id UUID NOT NULL REFERENCES agent_sessions(id) ON DELETE CASCADE,
    request_sha256 TEXT NOT NULL,
    response JSONB NOT NULL CHECK (jsonb_typeof(response) = 'object'),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS agent_turns_session ON agent_turns(session_id);
