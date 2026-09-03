from maia_service.cache import DiskCache
from maia_service.config import settings
from maia_service.inference import _cache_key, _disk_key


def test_disk_cache_trim_keeps_newest_writes(tmp_path):
    disk = DiskCache(tmp_path / "bounded.db", "entries")
    try:
        disk.set_many([("a", "1"), ("b", "2"), ("c", "3")])
        assert disk.trim(2, force=True) == 1
        assert disk.get("a") is None
        assert disk.get("b") == "2"
        assert disk.get("c") == "3"
    finally:
        disk.close()


def test_published_model_revision_namespaces_ram_and_disk_keys(monkeypatch):
    fen = "8/8/8/8/8/8/8/K6k w - - 0 1"
    monkeypatch.setattr(settings, "maia_source_revision", "commit-abc")

    assert _cache_key(fen, 1600, 1800, "maia3-79m", "cpu")[-1] == "commit-abc"
    assert _disk_key(fen, 1600, 1800, "maia3-79m").startswith("commit-abc:")


def test_development_revision_preserves_legacy_disk_keys(monkeypatch):
    fen = "8/8/8/8/8/8/8/K6k w - - 0 1"
    monkeypatch.setattr(settings, "maia_source_revision", "development")

    assert _disk_key(fen, 1600, 1800, "maia3-79m") == (
        "maia3-79m:1600:1800:8/8/8/8/8/8/8/K6k w - -"
    )
