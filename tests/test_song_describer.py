import csv
import json
from pathlib import Path

import pytest

from music_mood_search import catalog_import
from music_mood_search.song_describer import load_song_describer, normalize_id


@pytest.fixture
def song_files(tmp_path):
    captions = tmp_path / "captions.csv"
    with captions.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "caption_id",
                "track_id",
                "caption",
                "is_valid_subset",
                "artist_id",
                "album_id",
                "duration",
            ]
        )
        writer.writerows(
            [
                [1, 226, "Quiet piano", "True", 14, 31, 222.8],
                [2, 226, "A soft melody", "", 14, 31, 222.8],
                [3, 3112, "Energetic guitar", "False", 286, 485, 341.0],
            ]
        )
    tags = tmp_path / "tags.tsv"
    tags.write_text(
        "track_0000226\tartist_000014\talbum_000031\t26/226.mp3\t222.8"
        "\tgenre---ambient\tinstrument---piano\tmood/theme---hopeful"
        "\tmood/theme---unmapped\n"
        "track_0003112\tartist_000286\talbum_000485\t12/3112.mp3\t341.0"
        "\tgenre---rock\tmood/theme---film\n"
    )
    groups = tmp_path / "groups.json"
    groups.write_text(
        json.dumps(
            {
                "mood": {"calm": ["hopeful"]},
                "theme": {"cinematic": ["film"]},
            }
        )
    )
    return captions, tags, groups


def test_official_formats_preserve_all_captions_and_raw_labels(song_files):
    dataset = load_song_describer(*song_files)
    assert len(dataset.tracks) == 2
    assert dataset.caption_count == 3
    assert dataset.tracks[0].external_id == "226"
    assert dataset.tracks[0].tags["mood"] == ["calm"]
    assert dataset.tracks[0].source_tags["mood/theme"] == ["hopeful", "unmapped"]
    assert dataset.tracks[0].descriptions[1].is_valid_subset is None
    assert dataset.tracks[1].tags["theme"] == ["cinematic"]
    assert dataset.tracks[1].descriptions[0].is_valid_subset is False


@pytest.mark.parametrize("value", ["0", "-1", "1.5", "artist_123", "https://x/1"])
def test_invalid_track_ids(value):
    with pytest.raises(ValueError):
        normalize_id(value, "track")


@pytest.mark.parametrize(
    ("filename", "before", "after", "message"),
    [
        (0, "1,226", "1,999", "No TSV metadata"),
        (0, "3,3112", "1,3112", "Duplicate caption"),
        (0, "Quiet piano", "", "Invalid caption"),
        (0, "True", "yes", "Invalid caption"),
        (0, "222.8", "200", "metadata mismatch"),
        (0, "caption_id", "wrong_id", "missing required columns"),
        (1, "222.8", "nan", "finite and positive"),
        (1, "genre---ambient", "unknown---ambient", "Invalid source tag"),
        (1, "track_0003112", "track_0000226", "Duplicate TSV track"),
    ],
)
def test_invalid_input_is_rejected(song_files, filename, before, after, message):
    path = song_files[filename]
    path.write_text(path.read_text().replace(before, after))
    with pytest.raises(ValueError, match=message):
        load_song_describer(*song_files)


def test_version_includes_group_mapping(song_files):
    original = load_song_describer(*song_files).version
    groups = song_files[2]
    groups.write_text(groups.read_text().replace("calm", "relaxed"))
    assert load_song_describer(*song_files).version != original


def test_duplicate_group_members_are_rejected(song_files):
    song_files[2].write_text(
        json.dumps(
            {
                "mood": {"calm": ["hopeful"]},
                "theme": {"cinematic": ["hopeful"]},
            }
        )
    )
    with pytest.raises(ValueError, match="duplicate grouped tag"):
        load_song_describer(*song_files)


def test_cli_dry_run_does_not_connect_to_database(song_files, monkeypatch, capsys):
    def forbidden():
        pytest.fail("dry-run must not connect to PostgreSQL")

    monkeypatch.setattr(catalog_import, "create_db_pool", forbidden)
    monkeypatch.setattr(
        "sys.argv",
        [
            "catalog_import",
            "--captions",
            str(song_files[0]),
            "--tags",
            str(song_files[1]),
            "--tag-groups",
            str(song_files[2]),
            "--dry-run",
        ],
    )
    catalog_import.main()
    result = json.loads(capsys.readouterr().out)
    assert result["dry_run"] is True
    assert result["tracks"] == 2
    assert result["descriptions"] == 3


def test_cli_validation_error(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(
        "sys.argv",
        [
            "catalog_import",
            "--captions",
            str(tmp_path / "missing"),
            "--tags",
            "missing",
            "--tag-groups",
            "missing",
        ],
    )
    with pytest.raises(SystemExit) as error:
        catalog_import.main()
    assert error.value.code == 2
    assert "Invalid dataset" in capsys.readouterr().err


def test_real_dataset_if_present():
    folder = Path("training/data/song_describer")
    files = (
        folder / "song_describer.csv",
        folder / "song_describer_14_04_23.mtg-jamendo.tsv",
        Path("training/tag_groups.json"),
    )
    if not all(path.exists() for path in files):
        pytest.skip("Local Song Describer files are not bundled with the repository")
    dataset = load_song_describer(*files)
    assert len(dataset.tracks) == 706
    assert dataset.caption_count == 1106
