from pathlib import Path


class RepositoryTools:
    def __init__(self, repo_root: str):
        self.root = Path(repo_root).resolve()

        if not self.root.is_dir():
            raise ValueError("Repository does not exist")

    def _resolve_path(self, relative_path: str) -> Path:
        path = (self.root / relative_path).resolve()

        try:
            path.relative_to(self.root)
        except ValueError:
            raise PermissionError("Access outside repository is not allowed")

        return path

    def list_files(self, directory: str = ".") -> list[str]:
        path = self._resolve_path(directory)

        if not path.is_dir():
            raise ValueError("Directory does not exist")

        return [
            item.relative_to(self.root).as_posix() + ("/" if item.is_dir() else "")
            for item in sorted(path.iterdir())
        ]

    def read_file(self, file_path: str) -> str:
        path = self._resolve_path(file_path)

        if not path.is_file():
            raise ValueError("File does not exist")

        if path.stat().st_size > 200_000:
            raise ValueError("File is too large to read")

        return path.read_text(encoding="utf-8")
