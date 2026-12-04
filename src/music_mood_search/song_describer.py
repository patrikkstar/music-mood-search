"""Чтение локальных файлов Song Describer и подготовка разметки для каталога."""

import csv
import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

SOURCE = "song_describer"
TAG_CATEGORIES = ("genre", "instrument", "mood", "theme")


@dataclass
class ImportedCaption:
    external_id: str
    text: str
    is_valid_subset: bool | None


@dataclass
class ImportedTrack:
    external_id: str
    artist_external_id: str
    album_external_id: str
    duration: float
    source_tags: dict[str, list[str]]
    tags: dict[str, list[str]]
    descriptions: list[ImportedCaption] = field(default_factory=list)


@dataclass
class SongDescriberDataset:
    tracks: list[ImportedTrack]
    version: str

    @property
    def caption_count(self) -> int:
        return sum(len(track.descriptions) for track in self.tracks)


def normalize_id(value: str, prefix: str) -> str:
    match = re.fullmatch(rf"(?:{re.escape(prefix)}_)?([0-9]+)", value.strip())
    if match is None or int(match[1]) < 1:
        raise ValueError(f"Invalid {prefix} identifier: {value!r}")
    return str(int(match[1]))


def _duration(value: str) -> float:
    duration = float(value)
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Duration must be finite and positive")
    return duration


def _group_mapping(path: Path) -> dict[str, tuple[str, str]]:
    groups = json.loads(path.read_text(encoding="utf-8-sig"))
    mapping = {}
    for category in ("mood", "theme"):
        for name, tags in groups[category].items():
            if not isinstance(name, str) or not name or not isinstance(tags, list):
                raise ValueError("Invalid tag group")
            for tag in tags:
                if not isinstance(tag, str) or not tag or tag in mapping:
                    raise ValueError(f"Invalid or duplicate grouped tag: {tag!r}")
                mapping[tag] = (category, name)
    return mapping


def load_song_describer(
    captions_path: Path, tags_path: Path, groups_path: Path
) -> SongDescriberDataset:
    """Читает и проверяет исходные файлы перед записью в БД.

    Официальный TSV не содержит заголовка. В CSV идентификаторы числовые,
    а в TSV содержат префиксы. Исходные теги mood/theme сохраняются, даже если
    для них нет соответствующей группы в словаре модели.
    """
    mapping = _group_mapping(groups_path)
    tracks = {}
    with tags_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.reader(stream, delimiter="\t"):
            if not row:
                continue
            if len(row) < 5:
                raise ValueError("Tag TSV must contain at least five metadata columns")
            track_id = normalize_id(row[0], "track")
            if track_id in tracks:
                raise ValueError(f"Duplicate TSV track: {track_id}")
            raw = {key: set() for key in ("genre", "instrument", "mood/theme")}
            canonical = {key: set() for key in TAG_CATEGORIES}
            for value in row[5:]:
                category, separator, tag = value.partition("---")
                if not separator or category not in raw or not tag:
                    raise ValueError(f"Invalid source tag: {value!r}")
                raw[category].add(tag)
                if category == "mood/theme":
                    if tag in mapping:
                        target, group = mapping[tag]
                        canonical[target].add(group)
                else:
                    canonical[category].add(tag)
            tracks[track_id] = ImportedTrack(
                external_id=track_id,
                artist_external_id=normalize_id(row[1], "artist"),
                album_external_id=normalize_id(row[2], "album"),
                duration=_duration(row[4]),
                source_tags={key: sorted(values) for key, values in raw.items()},
                tags={key: sorted(values) for key, values in canonical.items()},
            )

    seen_captions = set()
    with captions_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {
            "caption_id",
            "track_id",
            "caption",
            "is_valid_subset",
            "artist_id",
            "album_id",
            "duration",
        }
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Song Describer CSV is missing required columns")
        for row in reader:
            track_id = normalize_id(row["track_id"], "track")
            caption_id = normalize_id(row["caption_id"], "caption")
            if caption_id in seen_captions:
                raise ValueError(f"Duplicate caption: {caption_id}")
            seen_captions.add(caption_id)
            if track_id not in tracks:
                raise ValueError(f"No TSV metadata for track {track_id}")
            track = tracks[track_id]
            if (
                track.artist_external_id != normalize_id(row["artist_id"], "artist")
                or track.album_external_id != normalize_id(row["album_id"], "album")
                or not math.isclose(
                    track.duration, _duration(row["duration"]), abs_tol=0.1
                )
            ):
                raise ValueError(f"CSV/TSV metadata mismatch for track {track_id}")
            text = row["caption"].strip()
            valid = row["is_valid_subset"].strip().lower()
            if not text or valid not in {"true", "false", ""}:
                raise ValueError(f"Invalid caption: {caption_id}")
            track.descriptions.append(
                ImportedCaption(
                    caption_id, text, None if not valid else valid == "true"
                )
            )
    selected = [track for track in tracks.values() if track.descriptions]
    if not selected:
        raise ValueError("Dataset contains no captions")
    digest = hashlib.sha256()
    for path in (captions_path, tags_path, groups_path):
        content = path.read_bytes()
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return SongDescriberDataset(
        sorted(selected, key=lambda track: int(track.external_id)),
        digest.hexdigest(),
    )
