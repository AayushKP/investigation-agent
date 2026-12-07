import pytest

from repo_investigation.tools import RepositoryTools


@pytest.fixture
def repo(tmp_path):

    (tmp_path / "README.md").write_text(
        "# Test Repository",
        encoding="utf-8",
    )

    (tmp_path / "app.py").write_text(
        "password = 'secret'\n"
        "username = 'admin'\n"
        "def authenticate():\n"
        "    return password\n",
        encoding="utf-8",
    )

    return RepositoryTools(str(tmp_path))


# LIST FILES


def test_list_files(repo):

    files = repo.list_files()

    assert "README.md" in files
    assert "app.py" in files


def test_list_files_ignores_dependency_directories(repo):

    ignored = repo.root / "node_modules"
    ignored.mkdir()

    (ignored / "package.js").write_text(
        "test",
        encoding="utf-8",
    )

    assert "node_modules/" not in repo.list_files()


# READ FILE


def test_read_file(repo):

    content = repo.read_file("README.md")

    assert content == "# Test Repository"


def test_missing_file(repo):

    with pytest.raises(ValueError):
        repo.read_file("missing.py")


def test_path_traversal(repo):

    with pytest.raises(PermissionError):
        repo.read_file("../../.env")


def test_absolute_path_outside_repository(repo, tmp_path):

    outside = tmp_path.parent / f"{tmp_path.name}-outside.txt"

    outside.write_text(
        "private",
        encoding="utf-8",
    )

    with pytest.raises(PermissionError):
        repo.read_file(str(outside))


def test_read_file_rejects_oversized_file(repo):

    large_file = repo.root / "large.txt"

    large_file.write_text(
        "x" * (repo.MAX_FILE_SIZE + 1),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        repo.read_file("large.txt")


# SEARCH CODE


def test_search_code(repo):

    results = repo.search_code("password")

    assert len(results) == 2
    assert results[0]["file"] == "app.py"
    assert results[0]["line"] == 1


def test_search_is_case_insensitive(repo):

    results = repo.search_code("AUTHENTICATE")

    assert len(results) == 1
    assert results[0]["line"] == 3


def test_search_rejects_empty_query(repo):

    with pytest.raises(ValueError):
        repo.search_code("   ")


def test_search_ignores_dependency_directories(repo):

    ignored = repo.root / "node_modules"
    ignored.mkdir()

    (ignored / "secret.py").write_text(
        "password = 'hidden'",
        encoding="utf-8",
    )

    results = repo.search_code("password")

    assert all("node_modules" not in item["file"] for item in results)


def test_search_result_limit(repo):

    for index in range(110):
        (repo.root / f"file_{index}.txt").write_text(
            "needle\n",
            encoding="utf-8",
        )

    results = repo.search_code("needle")

    assert len(results) == repo.MAX_RESULTS


# FILE METADATA


def test_get_file_info(repo):

    info = repo.get_file_info("app.py")

    assert info["file"] == "app.py"
    assert info["name"] == "app.py"
    assert info["extension"] == ".py"
    assert info["size_bytes"] > 0
    assert info["modified_at"].endswith("+00:00")


def test_get_file_info_rejects_missing_file(repo):

    with pytest.raises(ValueError):
        repo.get_file_info("missing.py")
