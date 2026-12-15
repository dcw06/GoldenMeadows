import hashlib

from week2.prepare_models import restore_pinned_model


def test_model_restore_reuses_verified_files_without_network(tmp_path, monkeypatch):
    data = b"test weights"
    (tmp_path / "weights.bin").write_bytes(data)
    spec = {"repo": "test/model", "revision": "pinned-sha",
            "files": [{"filename": "weights.bin", "sha256": hashlib.sha256(data).hexdigest()}]}
    def no_download(*args, **kwargs):
        raise AssertionError("Verified files must not be downloaded again")
    monkeypatch.setattr("week2.prepare_models.download", no_download)
    restore_pinned_model(spec, tmp_path)


def test_model_restore_uses_recorded_revision_and_hash(tmp_path, monkeypatch):
    calls = []
    (tmp_path / "weights.bin").write_bytes(b"corrupted")
    spec = {"repo": "test/model", "revision": "recorded-revision",
            "files": [{"filename": "weights.bin", "sha256": "expected-hash"}]}
    monkeypatch.setattr("week2.prepare_models.download", lambda *args, **kwargs: calls.append((args, kwargs)))
    restore_pinned_model(spec, tmp_path)
    assert calls == [(("test/model", "recorded-revision", "weights.bin", tmp_path),
                      {"expected_sha256": "expected-hash"})]
