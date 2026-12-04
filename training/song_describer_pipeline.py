"""Пакетная обработка полных треков Song Describer с сохранением прогресса.

Запуск из корня проекта:
    PYTHONPATH=src python -m training.song_describer_pipeline --help

EffNet запускается в окружении training/data/.venv; классификатор и запись в БД —
в основном окружении. Между этапами передаются файлы, поэтому пересчитывать
эмбеддинги при смене классификатора не требуется.
"""

import argparse
import asyncio
import csv
import fcntl
import hashlib
import json
import logging
import math
import os
import tarfile
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path, PurePosixPath

import numpy as np

from music_mood_search.song_describer import normalize_id
from training.common import EMBEDDING_CONTRACT
from training.data.extract_embeddings import (
    MIRRORS,
    Embedder,
    download,
    read_sha256,
    sha256_file,
)

log = logging.getLogger("song_describer_pipeline")
GRAPH_SHA256 = "3ed9af50d5367c0b9c795b294b00e7599e4943244f4cbd376869f3bfc87721b1"
CHECKSUM_ROOT = (
    "https://raw.githubusercontent.com/MTG/mtg-jamendo-dataset/master/data/download"
)


@dataclass(frozen=True)
class AudioTrack:
    external_id: str
    path: str
    duration: float

    @property
    def member(self) -> str:
        return self.path.removesuffix(".mp3") + ".low.mp3"


def read_tracks(path: Path, limit: int | None = None) -> list[AudioTrack]:
    tracks = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            external_id = normalize_id(row["track_id"], "track")
            relative = PurePosixPath(row["path"])
            if (
                len(relative.parts) != 2
                or not relative.parts[0].isdigit()
                or not 0 <= int(relative.parts[0]) <= 99
                or relative.name != f"{external_id}.mp3"
            ):
                raise ValueError(f"Некорректный путь аудио: {relative}")
            duration = float(row["duration"])
            if not math.isfinite(duration) or duration <= 0:
                raise ValueError(f"Некорректная длительность трека {external_id}")
            track = AudioTrack(external_id, str(relative), duration)
            if external_id in tracks and tracks[external_id] != track:
                raise ValueError(f"Противоречивые метаданные трека {external_id}")
            tracks[external_id] = track
    if not tracks:
        raise ValueError("CSV не содержит треков")
    ordered = sorted(tracks.values(), key=lambda item: int(item.external_id))
    return ordered[:limit] if limit is not None else ordered


def canonical_json(value: dict) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")


def fingerprint(value: dict) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        stream.write(canonical_json(value))
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Ожидается JSON-объект: {path}")
    return value


def ensure_manifest(path: Path, expected: dict) -> None:
    if path.exists():
        if read_json(path) != expected:
            raise ValueError(
                f"Изменились входные данные или модель: {path}. "
                "Используйте отдельную выходную папку."
            )
    else:
        write_json(path, expected)


@contextmanager
def output_lock(folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".pipeline.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("В этой папке уже запущена обработка") from exc
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def audio_path(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Путь аудио выходит за пределы указанной папки")
    return path


def fetch_audio(
    tracks: list[AudioTrack], audio_dir: Path, out_dir: Path, mirror: str
) -> dict:
    """Получает полные audio-low из raw_30s, оставляя только нужные треки.

    Архивы проверяются по официальным SHA-256. Одновременно хранится один TAR;
    после извлечения и проверки нужных файлов этот TAR удаляется.
    """
    cache = out_dir / "downloads"
    cache.mkdir(parents=True, exist_ok=True)
    checksums = {}
    for kind in ("tars", "tracks"):
        name = f"raw_30s_audio-low_sha256_{kind}.txt"
        target = cache / name
        if not target.exists():
            download(f"{CHECKSUM_ROOT}/{name}", target, expected_sha=None)
        checksums[kind] = read_sha256(target)
    parts = defaultdict(list)
    cached = 0
    for track in tracks:
        if audio_path(audio_dir, track.path).is_file():
            # Полное аудио в исходном качестве проверит Embedder по длительности.
            cached += 1
            continue
        expected = checksums["tracks"][track.member]
        target = audio_path(audio_dir, track.member)
        if target.is_file() and sha256_file(target) == expected:
            cached += 1
        else:
            parts[int(PurePosixPath(track.member).parts[0])].append(track)
    for part, selected in sorted(parts.items()):
        name = f"raw_30s_audio-low-{part:02d}.tar"
        archive = cache / name
        log.info("Архив %02d: требуется %d треков", part, len(selected))
        download(
            f"{MIRRORS[mirror]}/raw_30s/audio-low/{name}",
            archive,
            expected_sha=checksums["tars"][name],
        )
        with tarfile.open(archive) as tar:
            for track in selected:
                member = tar.getmember(track.member)
                if not member.isfile():
                    raise ValueError(f"В архиве нет обычного файла {track.member}")
                target = audio_path(audio_dir, track.member)
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = target.with_suffix(".mp3.tmp")
                source = tar.extractfile(member)
                if source is None:
                    raise ValueError(f"Не удалось прочитать {track.member}")
                with source, temporary.open("wb") as stream:
                    while chunk := source.read(1024 * 1024):
                        stream.write(chunk)
                if sha256_file(temporary) != checksums["tracks"][track.member]:
                    raise ValueError(f"Не совпадает SHA-256 {track.member}")
                temporary.replace(target)
        archive.unlink()
    return {
        "requested": len(tracks),
        "cached": cached,
        "downloaded": len(tracks) - cached,
    }


def validate_vector(values: list[float]) -> np.ndarray:
    # Эта проверка доступна и в отдельном окружении EffNet без asyncpg и MLflow.
    with np.errstate(over="ignore"):
        vector = np.asarray(values, dtype=np.float32)
    if vector.shape != (1280,) or not np.isfinite(vector).all() or not np.any(vector):
        raise ValueError("Нужен ненулевой эмбеддинг из 1280 конечных чисел float32")
    return vector


def embedding_file(out_dir: Path, external_id: str) -> Path:
    return out_dir / "embeddings" / f"{external_id}.json"


def read_embedding(out_dir: Path, track: AudioTrack, manifest: dict) -> dict:
    record = read_json(embedding_file(out_dir, track.external_id))
    if (
        record["external_id"] != track.external_id
        or record["manifest_sha256"] != fingerprint(manifest)
        or record["duration"] != track.duration
        or record["path"] != track.path
    ):
        raise ValueError(f"Не совпадают метаданные эмбеддинга {track.external_id}")
    validate_vector(record["embedding"])
    payload = {key: value for key, value in record.items() if key != "sha256"}
    if record["sha256"] != fingerprint(payload):
        raise ValueError(f"Повреждён эмбеддинг {track.external_id}")
    return record


def extract(
    tracks: list[AudioTrack],
    captions: Path,
    audio_dir: Path,
    out_dir: Path,
    model_path: Path,
    *,
    expected_graph_sha256: str = GRAPH_SHA256,
    embedder_factory=Embedder,
) -> dict:
    graph_sha256 = sha256_file(model_path)
    if graph_sha256 != expected_graph_sha256:
        raise ValueError("Граф EffNet отличается от графа обучающего датасета")
    try:
        essentia_version = version("essentia-tensorflow")
    except PackageNotFoundError:
        essentia_version = None
    manifest = {
        "format_version": 1,
        "captions_sha256": sha256_file(captions),
        "graph_sha256": graph_sha256,
        "embedding_contract": EMBEDDING_CONTRACT,
        "essentia_version": essentia_version,
        "numpy_version": np.__version__,
        "resample_quality": 4,
    }
    ensure_manifest(out_dir / "embeddings_manifest.json", manifest)
    embedder = None
    processed = cached = 0
    errors = {}
    for position, track in enumerate(tracks, 1):
        try:
            low = audio_path(audio_dir, track.member)
            full = audio_path(audio_dir, track.path)
            source = low if low.is_file() else full
            if embedding_file(out_dir, track.external_id).exists():
                record = read_embedding(out_dir, track, manifest)
                if source.is_file() and sha256_file(source) != record["audio_sha256"]:
                    raise ValueError("Аудиофайл изменился после вычисления эмбеддинга")
                cached += 1
                continue
            if not source.is_file():
                raise FileNotFoundError(f"Нет полного аудио: {low} или {full}")
            if embedder is None:
                embedder = embedder_factory(model_path, max_seconds=None)
            audio_sha256 = sha256_file(source)
            vector = validate_vector(embedder(source, expected_duration=track.duration))
            if sha256_file(source) != audio_sha256:
                raise ValueError("Аудиофайл изменился во время обработки")
            record = {
                "external_id": track.external_id,
                "path": track.path,
                "duration": track.duration,
                "audio_sha256": audio_sha256,
                "manifest_sha256": fingerprint(manifest),
                "embedding": vector.tolist(),
            }
            record["sha256"] = fingerprint(record)
            write_json(embedding_file(out_dir, track.external_id), record)
            processed += 1
            log.info(
                "[%d/%d] %s: эмбеддинг сохранён",
                position,
                len(tracks),
                track.external_id,
            )
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            errors[track.external_id] = str(exc)
            log.error("%s: %s", track.external_id, exc)
    write_json(out_dir / "extraction_errors.json", errors)
    return {
        "requested": len(tracks),
        "processed": processed,
        "cached": cached,
        "failed": len(errors),
    }


def prediction_file(folder: Path, external_id: str) -> Path:
    return folder / f"{external_id}.json"


def read_prediction(folder: Path, record: dict, manifest: dict) -> dict:
    from music_mood_search.services.audio_index import validate_prediction

    result = read_json(prediction_file(folder, record["external_id"]))
    if (
        result["external_id"] != record["external_id"]
        or result["embedding_sha256"] != record["sha256"]
        or result["manifest_sha256"] != fingerprint(manifest)
    ):
        raise ValueError(
            f"Не совпадают метаданные предсказаний {record['external_id']}"
        )
    payload = {key: value for key, value in result.items() if key != "sha256"}
    if result["sha256"] != fingerprint(payload):
        raise ValueError("Повреждён файл предсказаний")
    validate_prediction(result["prediction"])
    return result


def classify(
    tracks: list[AudioTrack],
    out_dir: Path,
    predictions_dir: Path,
    *,
    model_version: str | None = None,
    model_service=None,
) -> dict:
    from music_mood_search.config import get_settings
    from music_mood_search.services.audio_index import validate_prediction
    from music_mood_search.services.model import ModelService

    manifest = read_json(out_dir / "embeddings_manifest.json")
    if manifest["embedding_contract"] != EMBEDDING_CONTRACT:
        raise ValueError("Эмбеддинги не соответствуют контракту полных треков")
    records = [read_embedding(out_dir, track, manifest) for track in tracks]
    manifest_path = predictions_dir / "manifest.json"
    previous = read_json(manifest_path) if manifest_path.exists() else None
    if previous:
        pinned = previous["model"]["version"]
        if model_version is not None and model_version != pinned:
            raise ValueError(
                "Для другой версии модели укажите другую --predictions-dir"
            )
        model_version = pinned
    service = model_service or ModelService(get_settings())
    info = service.load(version=model_version)
    if info.embedding != EMBEDDING_CONTRACT:
        raise ValueError("Контракт классификатора не совпадает с контрактом EffNet")
    prediction_manifest = {
        "format_version": 1,
        "embedding_manifest_sha256": fingerprint(manifest),
        "model": {
            "name": info.name,
            "version": info.version,
            "run_id": info.run_id,
            "uri": info.uri,
        },
    }
    ensure_manifest(manifest_path, prediction_manifest)
    processed = cached = 0
    for record in records:
        target = prediction_file(predictions_dir, record["external_id"])
        if target.exists():
            read_prediction(predictions_dir, record, prediction_manifest)
            cached += 1
            continue
        predictions = service.predict([record["embedding"]])
        if len(predictions) != 1:
            raise ValueError("Классификатор вернул неверное число предсказаний")
        result = {
            "external_id": record["external_id"],
            "embedding_sha256": record["sha256"],
            "manifest_sha256": fingerprint(prediction_manifest),
            "prediction": validate_prediction(predictions[0]),
        }
        result["sha256"] = fingerprint(result)
        write_json(target, result)
        processed += 1
        log.info("%s: предсказания сохранены (%s)", record["external_id"], info.uri)
    return {
        "requested": len(tracks),
        "processed": processed,
        "cached": cached,
        "model_uri": info.uri,
    }


def build_index_entries(
    tracks: list[AudioTrack],
    out_dir: Path,
    predictions_dir: Path,
) -> list[dict]:
    manifest = read_json(out_dir / "embeddings_manifest.json")
    if manifest["embedding_contract"] != EMBEDDING_CONTRACT:
        raise ValueError("Некорректный контракт эмбеддингов")
    prediction_manifest = read_json(predictions_dir / "manifest.json")
    if prediction_manifest["embedding_manifest_sha256"] != fingerprint(manifest):
        raise ValueError("Предсказания относятся к другим эмбеддингам")
    entries = []
    for track in tracks:
        record = read_embedding(out_dir, track, manifest)
        prediction = read_prediction(predictions_dir, record, prediction_manifest)
        entries.append(
            {
                "external_id": track.external_id,
                "embedding": record["embedding"],
                "embedding_contract": manifest["embedding_contract"],
                "graph_sha256": manifest["graph_sha256"],
                "audio_sha256": record["audio_sha256"],
                "model_uri": prediction_manifest["model"]["uri"],
                "prediction": prediction["prediction"],
            }
        )
    return entries


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Значение должно быть положительным")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("plan", "fetch-audio", "extract", "classify", "index")
    )
    parser.add_argument(
        "--captions",
        type=Path,
        default=Path("training/data/song_describer/song_describer.csv"),
    )
    parser.add_argument(
        "--out-dir", type=Path, default=Path("training/data/out/song_describer")
    )
    parser.add_argument(
        "--audio-dir",
        type=Path,
        default=Path("training/data/song_describer/audio-full"),
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("training/data/models/discogs-effnet-bs64-1.pb"),
    )
    parser.add_argument("--model-version")
    parser.add_argument("--predictions-dir", type=Path)
    parser.add_argument("--mirror", choices=tuple(MIRRORS), default="mtg-fast")
    parser.add_argument("--limit", type=positive_int, help="Проверить первые N треков")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    try:
        tracks = read_tracks(args.captions, args.limit)
        predictions_dir = args.predictions_dir or args.out_dir / "predictions"
        if args.stage == "plan":
            missing = [
                t
                for t in tracks
                if not any(
                    audio_path(args.audio_dir, name).is_file()
                    for name in (t.member, t.path)
                )
            ]
            print(
                json.dumps(
                    {
                        "tracks": len(tracks),
                        "audio_present": len(tracks) - len(missing),
                        "archives_needed": len(
                            {PurePosixPath(t.member).parts[0] for t in missing}
                        ),
                        "first_missing": [t.member for t in missing[:5]],
                    },
                    ensure_ascii=False,
                )
            )
            return
        with ExitStack() as locks:
            locks.enter_context(output_lock(args.out_dir))
            if args.stage in {"classify", "index"} and (
                predictions_dir.resolve() != args.out_dir.resolve()
            ):
                locks.enter_context(output_lock(predictions_dir))
            if args.stage == "fetch-audio":
                result = fetch_audio(tracks, args.audio_dir, args.out_dir, args.mirror)
            elif args.stage == "extract":
                result = extract(
                    tracks, args.captions, args.audio_dir, args.out_dir, args.model_path
                )
            elif args.stage == "classify":
                result = classify(
                    tracks,
                    args.out_dir,
                    predictions_dir,
                    model_version=args.model_version,
                )
            else:
                from music_mood_search.db import close_db_pool, create_db_pool
                from music_mood_search.services.audio_index import save_audio_index

                entries = build_index_entries(tracks, args.out_dir, predictions_dir)

                async def save():
                    pool = await create_db_pool()
                    try:
                        return await save_audio_index(pool, entries)
                    finally:
                        await close_db_pool(pool)

                result = {"indexed": asyncio.run(save())}
            print(json.dumps(result, ensure_ascii=False))
            if result.get("failed"):
                raise SystemExit(1)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.exit(1, f"Ошибка: {exc}\n")


if __name__ == "__main__":
    main()
