"""Проверки продолжения обработки без скачивания аудио и запуска TensorFlow."""

import csv
import io
import tarfile
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from music_mood_search.services.audio_index import (
    validate_embedding,
    validate_prediction,
)
from tests.fakes import PREDICTION
from training import song_describer_pipeline as pipeline
from training.data.extract_embeddings import SAMPLE_RATE, Embedder, sha256_file


@pytest.fixture
def pipeline_files(tmp_path):
    captions = tmp_path / "captions.csv"
    with captions.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["track_id", "path", "duration"])
        writer.writerows([[226, "26/226.mp3", 222.8], [3112, "12/3112.mp3", 341]])
    audio = tmp_path / "audio"
    for name in ("26/226.low.mp3", "12/3112.low.mp3"):
        path = audio / name
        path.parent.mkdir(parents=True)
        path.write_bytes(b"test-audio")
    graph = tmp_path / "model.pb"
    graph.write_bytes(b"test-graph")
    return captions, audio, graph, tmp_path / "out"


class FakeEmbedder:
    def __init__(self, model_path, max_seconds):
        assert max_seconds is None

    def __call__(self, path, *, expected_duration):
        assert expected_duration in (222.8, 341)
        return np.ones(1280, dtype=np.float32)


def extract_fixture(files, factory=FakeEmbedder):
    captions, audio, graph, out = files
    return pipeline.extract(
        pipeline.read_tracks(captions),
        captions,
        audio,
        out,
        graph,
        expected_graph_sha256=sha256_file(graph),
        embedder_factory=factory,
    )


class FakeClassifier:
    def __init__(self):
        self.versions = []
        self.predict = Mock(return_value=[PREDICTION])

    def load(self, version=None):
        self.versions.append(version)
        version = version or "7"
        return SimpleNamespace(
            name="music-tagger",
            version=version,
            run_id=f"run-{version}",
            uri=f"models:/music-tagger/{version}",
            embedding=pipeline.EMBEDDING_CONTRACT,
        )


def test_resume_skips_completed_tracks_without_loading_effnet(pipeline_files):
    assert extract_fixture(pipeline_files)["processed"] == 2
    forbidden = Mock(side_effect=AssertionError("EffNet не должен загружаться"))
    result = extract_fixture(pipeline_files, forbidden)
    assert result == {"requested": 2, "processed": 0, "cached": 2, "failed": 0}
    forbidden.assert_not_called()


def test_interrupted_run_keeps_previous_checkpoint(pipeline_files):
    class InterruptedEmbedder(FakeEmbedder):
        def __call__(self, path, *, expected_duration):
            if "3112" in path.name:
                raise KeyboardInterrupt
            return super().__call__(path, expected_duration=expected_duration)

    with pytest.raises(KeyboardInterrupt):
        extract_fixture(pipeline_files, InterruptedEmbedder)
    result = extract_fixture(pipeline_files)
    assert result["processed"] == 1
    assert result["cached"] == 1


def test_missing_audio_is_reported_and_retried(pipeline_files):
    source = pipeline_files[1] / "12/3112.low.mp3"
    source.unlink()
    assert extract_fixture(pipeline_files)["failed"] == 1
    source.write_bytes(b"test-audio")
    result = extract_fixture(pipeline_files)
    assert result["failed"] == 0
    assert result["cached"] == 1
    assert pipeline.read_json(pipeline_files[3] / "extraction_errors.json") == {}


def test_changed_audio_is_not_silently_reused(pipeline_files):
    extract_fixture(pipeline_files)
    (pipeline_files[1] / "26/226.low.mp3").write_bytes(b"different-audio")
    assert extract_fixture(pipeline_files)["failed"] == 1


def test_changed_graph_or_inputs_require_separate_output(pipeline_files):
    extract_fixture(pipeline_files)
    graph = pipeline_files[2]
    graph.write_bytes(b"different-graph")
    with pytest.raises(ValueError, match="Изменились"):
        extract_fixture(pipeline_files)


def test_unknown_graph_is_rejected_before_initialization(pipeline_files):
    captions, audio, graph, out = pipeline_files
    with pytest.raises(ValueError, match="Граф EffNet отличается"):
        pipeline.extract(pipeline.read_tracks(captions), captions, audio, out, graph)


def test_corrupt_checkpoint_is_not_treated_as_success(pipeline_files):
    extract_fixture(pipeline_files)
    path = pipeline.embedding_file(pipeline_files[3], "226")
    record = pipeline.read_json(path)
    record["embedding"][0] = 2.0
    pipeline.write_json(path, record)
    assert extract_fixture(pipeline_files)["failed"] == 1


def test_resume_pins_classifier_version_and_builds_index(pipeline_files):
    extract_fixture(pipeline_files)
    tracks = pipeline.read_tracks(pipeline_files[0])
    out = pipeline_files[3]
    predictions = out / "predictions"
    classifier = FakeClassifier()
    result = pipeline.classify(tracks, out, predictions, model_service=classifier)
    assert result["processed"] == 2
    result = pipeline.classify(tracks, out, predictions, model_service=classifier)
    assert result["cached"] == 2
    assert classifier.versions == [None, "7"]
    assert classifier.predict.call_count == 2
    entries = pipeline.build_index_entries(tracks, out, predictions)
    assert [entry["external_id"] for entry in entries] == ["226", "3112"]
    assert entries[0]["prediction"] == PREDICTION
    assert entries[0]["model_uri"] == "models:/music-tagger/7"
    with pytest.raises(ValueError, match="другую --predictions-dir"):
        pipeline.classify(
            tracks, out, predictions, model_version="8", model_service=classifier
        )


def test_prediction_checkpoint_is_checked_against_embedding(pipeline_files):
    extract_fixture(pipeline_files)
    tracks = pipeline.read_tracks(pipeline_files[0])
    out = pipeline_files[3]
    predictions = out / "predictions"
    pipeline.classify(tracks, out, predictions, model_service=FakeClassifier())
    path = pipeline.prediction_file(predictions, "226")
    result = pipeline.read_json(path)
    result["prediction"]["genre"][0]["score"] = 0.1
    pipeline.write_json(path, result)
    with pytest.raises(ValueError, match="Повреждён"):
        pipeline.build_index_entries(tracks, out, predictions)


def test_classifier_contract_mismatch_stops_inference(pipeline_files):
    extract_fixture(pipeline_files)
    classifier = FakeClassifier()
    classifier.load = Mock(return_value=SimpleNamespace(embedding={"dim": 1280}))
    with pytest.raises(ValueError, match="Контракт классификатора"):
        pipeline.classify(
            pipeline.read_tracks(pipeline_files[0]),
            pipeline_files[3],
            pipeline_files[3] / "predictions",
            model_service=classifier,
        )
    classifier.predict.assert_not_called()


def test_full_duration_check_rejects_two_minute_clip():
    embedder = Embedder.__new__(Embedder)
    embedder._loader_cls = lambda **kwargs: lambda: np.ones(SAMPLE_RATE * 120)
    embedder.model = Mock(return_value=np.ones((2, 1280)))
    embedder.max_seconds = None
    with pytest.raises(ValueError, match="Длительность аудио"):
        embedder("test.mp3", expected_duration=222.8)
    embedder.model.assert_not_called()
    assert embedder("test.mp3", expected_duration=120).shape == (1280,)


@pytest.mark.parametrize(
    "values", [[0.0] * 1280, [float("nan")] * 1280, [1.0] * 3, [1e100] * 1280]
)
def test_invalid_embeddings_are_rejected(values):
    with pytest.raises(ValueError):
        validate_embedding(values)


def test_incomplete_or_invalid_predictions_are_rejected():
    with pytest.raises(ValueError):
        validate_prediction({"genre": []})
    invalid = {
        category: [{"tag": "test", "score": float("nan")}]
        for category in ("genre", "instrument", "mood", "theme")
    }
    with pytest.raises(ValueError):
        validate_prediction(invalid)


def test_fetch_extracts_only_requested_regular_file_and_resumes(tmp_path, monkeypatch):
    member = "26/226.low.mp3"
    contents = b"full-audio"
    archive = tmp_path / "source.tar"
    with tarfile.open(archive, "w") as stream:
        for name in (member, "26/999.low.mp3"):
            info = tarfile.TarInfo(name)
            info.size = len(contents)
            stream.addfile(info, io.BytesIO(contents))
    source = tmp_path / "source.mp3"
    source.write_bytes(contents)
    checksum_files = {
        "raw_30s_audio-low_sha256_tars.txt": (
            f"{sha256_file(archive)} raw_30s_audio-low-26.tar\n"
        ),
        "raw_30s_audio-low_sha256_tracks.txt": f"{sha256_file(source)} {member}\n",
    }
    downloads = []

    def download(url, dest, expected_sha):
        downloads.append(url)
        if dest.name in checksum_files:
            dest.write_text(checksum_files[dest.name])
        else:
            dest.write_bytes(archive.read_bytes())
            assert sha256_file(dest) == expected_sha
        return dest

    monkeypatch.setattr(pipeline, "download", download)
    tracks = [pipeline.AudioTrack("226", "26/226.mp3", 222.8)]
    audio = tmp_path / "audio"
    out = tmp_path / "out"
    assert pipeline.fetch_audio(tracks, audio, out, "mtg-fast")["downloaded"] == 1
    assert (audio / member).read_bytes() == contents
    assert not (audio / "26/999.low.mp3").exists()
    assert not list((out / "downloads").glob("*.tar"))
    assert pipeline.fetch_audio(tracks, audio, out, "mtg-fast")["cached"] == 1
    assert len(downloads) == 3


def test_paths_outside_audio_root_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="за пределы"):
        pipeline.audio_path(tmp_path, "../outside.mp3")


def test_second_process_cannot_use_same_output_folder(tmp_path):
    with pipeline.output_lock(tmp_path):
        with pytest.raises(ValueError, match="уже запущена"):
            with pipeline.output_lock(tmp_path):
                pytest.fail("Второй запуск не должен получать блокировку")
    # После завершения или исключения папка снова доступна.
    with pipeline.output_lock(tmp_path):
        pass
