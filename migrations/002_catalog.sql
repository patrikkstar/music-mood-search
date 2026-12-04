-- Миграция применяется вручную перед импортом Song Describer.
-- Каталог хранится отдельно от существующей таблицы inference_tasks.
CREATE TABLE IF NOT EXISTS tracks (
    id UUID PRIMARY KEY,
    source TEXT NOT NULL,
    external_id TEXT NOT NULL,
    title TEXT,
    artist_name TEXT,
    artist_external_id TEXT,
    album_external_id TEXT,
    duration DOUBLE PRECISION NOT NULL CHECK (duration > 0 AND duration < 'Infinity'),
    source_url TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending', 'ready', 'failed')),
    annotation_source TEXT NOT NULL,
    annotation_version TEXT NOT NULL,
    -- Исходная разметка до преобразования mood/theme в группы словаря модели.
    source_tags JSONB NOT NULL CHECK (jsonb_typeof(source_tags) = 'object'),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (source, external_id)
);

CREATE TABLE IF NOT EXISTS track_tags (
    track_id UUID NOT NULL REFERENCES tracks(id) ON DELETE CASCADE,
    category TEXT NOT NULL CHECK (category IN ('genre', 'instrument', 'mood', 'theme')),
    tag TEXT NOT NULL,
    score DOUBLE PRECISION CHECK (score >= 0 AND score <= 1),
    annotation_source TEXT NOT NULL,
    annotation_version TEXT NOT NULL,
    PRIMARY KEY (track_id, category, tag, annotation_source, annotation_version)
);
CREATE INDEX IF NOT EXISTS track_tags_lookup ON track_tags(category, tag);

CREATE TABLE IF NOT EXISTS track_descriptions (
    track_id UUID NOT NULL REFERENCES tracks(id) ON DELETE CASCADE,
    source TEXT NOT NULL,
    external_id TEXT NOT NULL,
    description TEXT NOT NULL CHECK (length(trim(description)) > 0),
    -- NULL означает, что описание не проверялось; FALSE — не прошло проверку.
    is_valid_subset BOOLEAN,
    source_version TEXT NOT NULL,
    PRIMARY KEY (track_id, source, external_id)
);
