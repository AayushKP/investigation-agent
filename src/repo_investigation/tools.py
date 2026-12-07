import os
from datetime import UTC, datetime
from pathlib import Path


class RepositoryTools:
    MAX_FILE_SIZE = 200_000
    MAX_RESULTS = 100
    MAX_FILES_SCANNED = 5_000
    MAX_TOTAL_SCAN_BYTES = 20_000_000
    MAX_DIRECTORY_ENTRIES = 500
    MAX_LINE_RANGE = 200

    IGNORED_DIRS = frozenset(
        {
            ".git",
            ".venv",
            "__pycache__",
            "node_modules",
            ".pytest_cache",
            ".ruff_cache",
            "dist",
            "build",
        }
    )

    def __init__(self, repo_root: str):
        self.root = Path(repo_root).resolve()

        if not self.root.is_dir():
            raise ValueError("Repository does not exist")

    def _resolve_path(self, relative_path: str) -> Path:
        if not isinstance(relative_path, str) or not relative_path.strip():
            raise ValueError("A valid relative path is required")

        path = (self.root / relative_path).resolve()

        try:
            path.relative_to(self.root)
        except ValueError:
            raise PermissionError("Access outside repository is not allowed") from None

        return path

    def _read_text_file(self, path: Path) -> str:
        if not path.is_file():
            raise ValueError("File does not exist")

        if path.stat().st_size > self.MAX_FILE_SIZE:
            raise ValueError("File exceeds the maximum allowed size")

        try:
            return path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            raise ValueError("File is not valid UTF-8 text") from None

    def list_files(self, directory: str = ".") -> list[str]:
        path = self._resolve_path(directory)

        if not path.is_dir():
            raise ValueError("Directory does not exist")

        entries = []

        for item in sorted(path.iterdir()):
            if item.name in self.IGNORED_DIRS or item.is_symlink():
                continue

            relative = item.relative_to(self.root).as_posix()

            if item.is_dir():
                entries.append(relative + "/")
            else:
                entries.append(relative)

            if len(entries) >= self.MAX_DIRECTORY_ENTRIES:
                break

        return entries

    def read_file(self, file_path: str) -> str:
        path = self._resolve_path(file_path)
        return self._read_text_file(path)

    def read_file_lines(
        self,
        file_path: str,
        start_line: int,
        end_line: int,
    ) -> dict:
        if (
            isinstance(start_line, bool)
            or not isinstance(start_line, int)
            or start_line < 1
        ):
            raise ValueError("start_line must be a positive integer")

        if (
            isinstance(end_line, bool)
            or not isinstance(end_line, int)
            or end_line < start_line
        ):
            raise ValueError("end_line must be an integer >= start_line")

        if end_line - start_line + 1 > self.MAX_LINE_RANGE:
            raise ValueError(
                f"Requested range cannot exceed {self.MAX_LINE_RANGE} lines"
            )

        path = self._resolve_path(file_path)
        content = self._read_text_file(path)
        all_lines = content.splitlines()

        selected_lines = all_lines[start_line - 1 : end_line]

        return {
            "file": path.relative_to(self.root).as_posix(),
            "requested_start_line": start_line,
            "requested_end_line": end_line,
            "total_lines": len(all_lines),
            "lines": [
                {
                    "line": line_number,
                    "content": line,
                }
                for line_number, line in enumerate(
                    selected_lines,
                    start=start_line,
                )
            ],
        }

    def search_code(
        self,
        query: str,
        directory: str = ".",
    ) -> list[dict]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Search query cannot be empty")

        query = query.casefold()
        root = self._resolve_path(directory)

        if not root.is_dir():
            raise ValueError("Directory does not exist")

        results = []
        files_scanned = 0
        total_bytes = 0

        for current_dir, dir_names, file_names in os.walk(
            root,
            topdown=True,
            followlinks=False,
        ):
            current_path = Path(current_dir)

            dir_names[:] = sorted(
                name
                for name in dir_names
                if name not in self.IGNORED_DIRS
                and not (current_path / name).is_symlink()
            )

            for file_name in sorted(file_names):
                candidate = current_path / file_name

                if candidate.is_symlink():
                    continue

                files_scanned += 1

                if files_scanned > self.MAX_FILES_SCANNED:
                    return results

                try:
                    relative_path = candidate.relative_to(self.root).as_posix()

                    safe_path = self._resolve_path(relative_path)

                    if not safe_path.is_file():
                        continue

                    file_size = safe_path.stat().st_size

                    if file_size > self.MAX_FILE_SIZE:
                        continue

                    total_bytes += file_size

                    if total_bytes > self.MAX_TOTAL_SCAN_BYTES:
                        return results

                    content = safe_path.read_text(encoding="utf-8")

                except (OSError, UnicodeDecodeError, ValueError):
                    continue

                for line_number, line in enumerate(
                    content.splitlines(),
                    start=1,
                ):
                    if query in line.casefold():
                        results.append(
                            {
                                "file": relative_path,
                                "line": line_number,
                                "content": line.strip(),
                            }
                        )

                        if len(results) >= self.MAX_RESULTS:
                            return results

        return results

    def get_file_info(self, file_path: str) -> dict:
        path = self._resolve_path(file_path)

        if not path.is_file():
            raise ValueError("File does not exist")

        stat = path.stat()

        return {
            "file": path.relative_to(self.root).as_posix(),
            "name": path.name,
            "extension": path.suffix,
            "size_bytes": stat.st_size,
            "modified_at": datetime.fromtimestamp(
                stat.st_mtime,
                tz=UTC,
            ).isoformat(),
        }
