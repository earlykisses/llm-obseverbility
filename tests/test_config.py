from app.core.config import ROOT, Settings


def test_machine_wide_data_dir_is_ignored(monkeypatch):
    # Another app on the dev machine sets DATA_DIR globally; it once redirected all our data there.
    monkeypatch.setenv("DATA_DIR", r"D:\SomeOtherApp\data")
    assert Settings(_env_file=None).data_dir == ROOT / "data"


def test_rag_data_dir_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv("RAG_DATA_DIR", str(tmp_path))
    assert Settings(_env_file=None).data_dir == tmp_path
