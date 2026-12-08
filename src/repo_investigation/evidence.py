from collections import defaultdict
from pathlib import PurePosixPath

from repo_investigation.models import EvidenceReference


class EvidenceLedger:
    def __init__(self):
        self._lines: dict[str, set[int]] = defaultdict(set)

    @staticmethod
    def _normalize_path(file: str) -> str:
        return PurePosixPath(file.replace("\\", "/")).as_posix()

    def record_line(self, file: str, line: int) -> None:
        if line < 1:
            raise ValueError("Line number must be positive")

        file = self._normalize_path(file)
        self._lines[file].add(line)

    def record_search_results(self, results: list[dict]) -> None:
        for result in results:
            self.record_line(
                file=result["file"],
                line=result["line"],
            )

    def record_line_range(self, result: dict) -> None:
        file = result["file"]

        for item in result["lines"]:
            self.record_line(file, item["line"])

    def record_full_file(self, file: str, content: str) -> None:
        for line_number, _ in enumerate(content.splitlines(), start=1):
            self.record_line(file, line_number)

    def supports(self, reference: EvidenceReference) -> bool:
        file = self._normalize_path(reference.file)
        inspected_lines = self._lines.get(file, set())

        requested_lines = set(range(reference.start_line, reference.end_line + 1))

        return requested_lines.issubset(inspected_lines)

    def validate_report(self, report) -> list[dict]:
        unsupported = []

        for finding_index, finding in enumerate(report.findings):
            for reference in finding.evidence:
                if not self.supports(reference):
                    unsupported.append(
                        {
                            "finding_index": finding_index,
                            "file": reference.file,
                            "start_line": reference.start_line,
                            "end_line": reference.end_line,
                        }
                    )

        return unsupported

    def snapshot(self) -> dict[str, list[int]]:
        return {file: sorted(lines) for file, lines in sorted(self._lines.items())}

    def clear(self) -> None:
        self._lines.clear()
