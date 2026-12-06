import pytest

from repo_investigation.tools import RepositoryTools


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "README.md").write_text("# Test Repository", encoding="utf-8")

    return RepositoryTools(str(tmp_path))


def test_list_files(repo):
    files = repo.list_files()
    assert "README.md" in files


def test_read_file(repo):
    content = repo.read_file("README.md")
    assert content == "# Test Repository"


def test_missing_file(repo):
    with pytest.raises(ValueError):
        repo.read_file("missing.py")


def test_path_traversal(repo):
    with pytest.raises(PermissionError):
        repo.read_file("../../.env")
