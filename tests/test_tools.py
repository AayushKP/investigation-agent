import pytest

from repo_investigation.tools import RepositoryTools


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "app.py").write_text(
        "users = {}\n"
        "\n"
        "def register_user(username, password):\n"
        "    if username in users:\n"
        "        return {'error': 'exists'}\n"
        "    users[username] = password\n"
        "    return {'message': 'created'}\n"
        "\n"
        "def authenticate_user(username, password):\n"
        "    return users.get(username) == password\n",
        encoding="utf-8",
    )

    (tmp_path / "README.md").write_text(
        "# Sample project\nUser management API.\n",
        encoding="utf-8",
    )

    return RepositoryTools(str(tmp_path))


def test_list_files(repo):
    files = repo.list_files()

    assert "app.py" in files
    assert "README.md" in files


def test_list_files_ignores_dependency_directories(repo, tmp_path):
    (tmp_path / "node_modules").mkdir()
    (tmp_path / ".venv").mkdir()
    (tmp_path / "node_modules" / "package.js").write_text("ignored")

    files = repo.list_files()

    assert not any("node_modules" in item for item in files)
    assert not any(".venv" in item for item in files)


def test_list_files_rejects_missing_directory(repo):
    with pytest.raises(ValueError, match="Directory does not exist"):
        repo.list_files("missing")


def test_read_file(repo):
    content = repo.read_file("app.py")

    assert "def register_user" in content


def test_read_file_rejects_missing_file(repo):
    with pytest.raises(ValueError, match="File does not exist"):
        repo.read_file("missing.py")


def test_read_file_rejects_path_traversal(repo):
    with pytest.raises(PermissionError):
        repo.read_file("../../outside.txt")


def test_read_file_rejects_absolute_path_outside_repository(
    repo,
    tmp_path,
):
    outside = tmp_path.parent / "outside.txt"
    outside.write_text("secret", encoding="utf-8")

    with pytest.raises(PermissionError):
        repo.read_file(str(outside))


def test_read_file_rejects_oversized_file(repo, tmp_path):
    large_file = tmp_path / "large.txt"
    large_file.write_text("x" * (repo.MAX_FILE_SIZE + 1))

    with pytest.raises(ValueError, match="maximum allowed size"):
        repo.read_file("large.txt")


def test_search_code(repo):
    results = repo.search_code("register_user")

    assert len(results) == 1
    assert results[0]["file"] == "app.py"
    assert results[0]["line"] == 3


def test_search_code_is_case_insensitive(repo):
    results = repo.search_code("REGISTER_USER")

    assert len(results) == 1


def test_search_code_rejects_empty_query(repo):
    with pytest.raises(ValueError, match="cannot be empty"):
        repo.search_code("   ")


def test_search_code_ignores_dependency_directories(repo, tmp_path):
    dependency_dir = tmp_path / "node_modules"
    dependency_dir.mkdir()
    (dependency_dir / "package.js").write_text(
        "special_marker",
        encoding="utf-8",
    )

    results = repo.search_code("special_marker")

    assert results == []


def test_search_code_respects_result_limit(repo, tmp_path):
    many_lines = tmp_path / "many.txt"
    many_lines.write_text(
        "match\n" * (repo.MAX_RESULTS + 10),
        encoding="utf-8",
    )

    results = repo.search_code("match")

    assert len(results) == repo.MAX_RESULTS


def test_get_file_info(repo):
    info = repo.get_file_info("app.py")

    assert info["file"] == "app.py"
    assert info["name"] == "app.py"
    assert info["extension"] == ".py"
    assert info["size_bytes"] > 0
    assert info["modified_at"].endswith("+00:00")


def test_get_file_info_rejects_missing_file(repo):
    with pytest.raises(ValueError, match="File does not exist"):
        repo.get_file_info("missing.py")


def test_read_file_lines_returns_requested_range(repo):
    result = repo.read_file_lines("app.py", 3, 6)

    assert result["file"] == "app.py"
    assert result["requested_start_line"] == 3
    assert result["requested_end_line"] == 6
    assert result["total_lines"] == 10
    assert result["lines"] == [
        {
            "line": 3,
            "content": "def register_user(username, password):",
        },
        {
            "line": 4,
            "content": "    if username in users:",
        },
        {
            "line": 5,
            "content": "        return {'error': 'exists'}",
        },
        {
            "line": 6,
            "content": "    users[username] = password",
        },
    ]


def test_read_file_lines_preserves_actual_line_numbers(repo):
    result = repo.read_file_lines("app.py", 8, 10)

    assert [item["line"] for item in result["lines"]] == [8, 9, 10]


def test_read_file_lines_allows_range_past_end_of_file(repo):
    result = repo.read_file_lines("app.py", 10, 20)

    assert result["total_lines"] == 10
    assert [item["line"] for item in result["lines"]] == [10]


def test_read_file_lines_rejects_zero_start_line(repo):
    with pytest.raises(ValueError, match="positive integer"):
        repo.read_file_lines("app.py", 0, 5)


def test_read_file_lines_rejects_end_before_start(repo):
    with pytest.raises(ValueError, match="end_line"):
        repo.read_file_lines("app.py", 8, 4)


def test_read_file_lines_rejects_range_over_limit(repo):
    with pytest.raises(ValueError, match="cannot exceed"):
        repo.read_file_lines(
            "app.py",
            1,
            repo.MAX_LINE_RANGE + 1,
        )


def test_read_file_lines_rejects_boolean_line_numbers(repo):
    with pytest.raises(ValueError):
        repo.read_file_lines("app.py", True, 5)


def test_read_file_lines_rejects_missing_file(repo):
    with pytest.raises(ValueError, match="File does not exist"):
        repo.read_file_lines("missing.py", 1, 5)


def test_read_file_lines_rejects_path_traversal(repo):
    with pytest.raises(PermissionError):
        repo.read_file_lines("../../outside.txt", 1, 5)


def test_read_file_lines_rejects_oversized_file(repo, tmp_path):
    large_file = tmp_path / "large.txt"
    large_file.write_text("x" * (repo.MAX_FILE_SIZE + 1))

    with pytest.raises(ValueError, match="maximum allowed size"):
        repo.read_file_lines("large.txt", 1, 5)


def test_read_file_lines_rejects_invalid_utf8(repo, tmp_path):
    invalid_file = tmp_path / "invalid.txt"
    invalid_file.write_bytes(b"\xff\xfe\xfa")

    with pytest.raises(ValueError, match="valid UTF-8"):
        repo.read_file_lines("invalid.txt", 1, 3)
