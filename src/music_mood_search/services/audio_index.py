"""Сохранение аудиоэмбеддингов и предсказаний без замены исходной разметки."""

import json
import re
from typing import Any

import asyncpg
import numpy as np

from music_mood_search.schemas import TrackPrediction
from music_mood_search.song_describer import normalize_id


def validate_embedding(values: list[float]) -> np.ndarray:
    with np.errstate(over="ignore"):
        vector = np.asarray(values, dtype=np.float32)
    if vector.shape != (1280,) or not np.isfinite(vector).all():
        raise ValueError("Ожидается 1280 конечных чисел float32")
    if not np.any(vector):
        raise ValueError("Нулевой эмбеддинг нельзя использовать для поиска похожих")
    return vector


def validate_prediction(values: dict) -> dict:
    categories = ("genre", "instrument", "mood", "theme")
    if set(values) != set(categories):
        raise ValueError("Модель должна возвращать все четыре категории тегов")
    prediction = TrackPrediction.model_validate(values)
    for category in categories:
        tags = getattr(prediction, category)
        if not 1 <= len(tags) <= 3 or len({item.tag for item in tags}) != len(tags):
            raise ValueError("В категории должно быть от одного до трёх разных тегов")
        if any(not item.tag.strip() or not 0 <= item.score <= 1 for item in tags):
            raise ValueError("Теги должны быть непустыми, оценки — от 0 до 1")
    return prediction.model_dump()


async def save_audio_index(pool: asyncpg.Pool, entries: list[dict[str, Any]]) -> int:
    """Сохраняет пакет одной транзакцией, сохраняя человеческие теги.

    Треки должны уже существовать в каталоге. При повторной записи обновляются
    эмбеддинг и предсказания только указанной версии MLflow-модели.
    """
    validated = []
    for entry in entries:
        external_id = normalize_id(entry["external_id"], "track")
        vector = validate_embedding(entry["embedding"])
        prediction = validate_prediction(entry["prediction"])
        for field in ("graph_sha256", "audio_sha256"):
            if not re.fullmatch(r"[0-9a-f]{64}", entry[field]):
                raise ValueError(f"Некорректная контрольная сумма: {field}")
        if not re.fullmatch(r"models:/[^/@\s]+/[1-9][0-9]*", entry["model_uri"]):
            raise ValueError("Нужен URI конкретной версии MLflow-модели")
        contract = entry["embedding_contract"]
        expected = {
            "model": "discogs-effnet-bs64-1",
            "output": "PartitionedCall:1",
            "sample_rate": 16000,
            "channels": "mono",
            "dim": 1280,
            "pooling": "mean over patches of the full track",
        }
        if contract != expected:
            raise ValueError("Нужен контракт эмбеддинга полного трека")
        validated.append((entry, external_id, vector.tolist(), prediction))

    if len({item[1] for item in validated}) != len(validated):
        raise ValueError("В пакете повторяются идентификаторы треков")
    validated.sort(key=lambda item: int(item[1]))

    async with pool.acquire() as connection:
        async with connection.transaction():
            for entry, external_id, vector, prediction in validated:
                # Блокировка строки согласует повторную запись и импорт CSV.
                track_id = await connection.fetchval(
                    "SELECT id FROM tracks WHERE source = 'jamendo' "
                    "AND external_id = $1 FOR UPDATE",
                    external_id,
                )
                if track_id is None:
                    raise ValueError(
                        f"Трек {external_id} ещё не импортирован в каталог"
                    )
                await connection.execute(
                    """
                    INSERT INTO track_embeddings (
                        track_id, embedding_model, graph_sha256, audio_sha256,
                        embedding_contract, embedding
                    ) VALUES ($1, $2, $3, $4, $5::jsonb, $6::real[])
                    ON CONFLICT (track_id, embedding_model, graph_sha256)
                    DO UPDATE SET audio_sha256 = EXCLUDED.audio_sha256,
                        embedding_contract = EXCLUDED.embedding_contract,
                        embedding = EXCLUDED.embedding, updated_at = NOW()
                    """,
                    track_id,
                    entry["embedding_contract"]["model"],
                    entry["graph_sha256"],
                    entry["audio_sha256"],
                    json.dumps(entry["embedding_contract"]),
                    vector,
                )
                await connection.execute(
                    "DELETE FROM track_tags WHERE track_id = $1 "
                    "AND annotation_source = 'mlflow' AND annotation_version = $2",
                    track_id,
                    entry["model_uri"],
                )
                await connection.executemany(
                    """
                    INSERT INTO track_tags (
                        track_id, category, tag, score,
                        annotation_source, annotation_version
                    ) VALUES ($1, $2, $3, $4, 'mlflow', $5)
                    """,
                    [
                        (
                            track_id,
                            category,
                            item["tag"],
                            item["score"],
                            entry["model_uri"],
                        )
                        for category, tags in prediction.items()
                        for item in tags
                    ],
                )
    return len(validated)
