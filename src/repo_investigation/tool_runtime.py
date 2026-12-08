import logging
from pathlib import Path
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    StrictStr,
    ValidationError,
    model_validator,
)

from repo_investigation.evidence import EvidenceLedger
from repo_investigation.tools import RepositoryTools

logger = logging.getLogger(__name__)


class ToolArguments(BaseModel):
    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        str_strip_whitespace=True,
    )


class ListFilesArgs(ToolArguments):
    directory: StrictStr = "."


class ReadFileArgs(ToolArguments):
    file_path: StrictStr = Field(min_length=1)


class ReadFileLinesArgs(ToolArguments):
    file_path: StrictStr = Field(min_length=1)
    start_line: StrictInt = Field(ge=1)
    end_line: StrictInt = Field(ge=1)

    @model_validator(mode="after")
    def validate_line_range(self):
        if self.end_line < self.start_line:
            raise ValueError("end_line must be >= start_line")

        if self.end_line - self.start_line + 1 > 200:
            raise ValueError("Requested range cannot exceed 200 lines")

        return self


class SearchCodeArgs(ToolArguments):
    query: StrictStr = Field(min_length=1)
    directory: StrictStr = "."


class GetFileInfoArgs(ToolArguments):
    file_path: StrictStr = Field(min_length=1)


class ToolExecutor:
    def __init__(
        self,
        repository_tools: RepositoryTools,
        evidence_ledger: EvidenceLedger,
    ):
        self.evidence_ledger = evidence_ledger
        self.repository_tools = repository_tools

        self.registry = {
            "list_files": (
                ListFilesArgs,
                repository_tools.list_files,
            ),
            "read_file": (
                ReadFileArgs,
                self._read_file_with_path,
            ),
            "read_file_lines": (
                ReadFileLinesArgs,
                repository_tools.read_file_lines,
            ),
            "search_code": (
                SearchCodeArgs,
                repository_tools.search_code,
            ),
            "get_file_info": (
                GetFileInfoArgs,
                repository_tools.get_file_info,
            ),
        }

    @property
    def available_tools(self) -> tuple[str, ...]:
        return tuple(self.registry.keys())

    def _read_file_with_path(self, file_path: str) -> dict:
        resolved = self.repository_tools._resolve_path(file_path)
        relative_path = resolved.relative_to(self.repository_tools.root).as_posix()

        content = self.repository_tools.read_file(file_path)

        return {
            "file": relative_path,
            "content": content,
        }

    def execute(
        self,
        name: str,
        args: dict[str, Any] | None,
    ) -> dict[str, Any]:
        if not isinstance(name, str) or not name:
            return self._error(
                "invalid_tool_name",
                "A valid tool name is required.",
            )

        if args is not None and not isinstance(args, dict):
            return self._error(
                "invalid_arguments",
                "Tool arguments must be an object.",
            )

        registered_tool = self.registry.get(name)

        if registered_tool is None:
            return self._error(
                "unknown_tool",
                f"Tool '{name}' is not allowed.",
            )

        argument_model, handler = registered_tool

        try:
            validated_args = argument_model.model_validate(args or {})
        except ValidationError as exc:
            details = [
                {
                    "field": ".".join(str(part) for part in error["loc"]),
                    "message": error["msg"],
                    "type": error["type"],
                }
                for error in exc.errors()
            ]

            return self._error(
                "validation_error",
                "Tool arguments failed validation.",
                details=details,
            )

        try:
            result = handler(**validated_args.model_dump())
            self._record_evidence(name, result)

            return {
                "ok": True,
                "data": result,
            }

        except PermissionError:
            return self._error(
                "permission_denied",
                "The requested repository access is not allowed.",
            )

        except ValueError as exc:
            return self._error(
                "invalid_request",
                str(exc),
            )

        except Exception:
            logger.exception(
                "Unexpected error while executing tool: %s",
                name,
            )

            return self._error(
                "internal_error",
                "An unexpected error occurred during tool execution.",
            )

    def _record_evidence(self, name: str, result: Any) -> None:
        if name == "search_code":
            self.evidence_ledger.record_search_results(result)

        elif name == "read_file_lines":
            self.evidence_ledger.record_line_range(result)

        elif name == "read_file":
            self.evidence_ledger.record_full_file(
                file=result["file"],
                content=result["content"],
            )

    @staticmethod
    def _error(
        error_type: str,
        message: str,
        **extra,
    ) -> dict:
        error = {
            "type": error_type,
            "message": message,
        }
        error.update(extra)

        return {
            "ok": False,
            "error": error,
        }
