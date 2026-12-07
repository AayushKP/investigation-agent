import logging
import time
import uuid

from google.genai import types

from repo_investigation.config import (
    GEMINI_MODEL,
    get_gemini_client,
)
from repo_investigation.tools import RepositoryTools


class RepositoryAgent:
    def __init__(self, repo_path: str):
        self.client = get_gemini_client()
        self.model = GEMINI_MODEL
        self.repo = RepositoryTools(repo_path)

        self.tools_instance = RepositoryTools(repo_path)
        self.tools = self.create_tool_declarations()

        self.system_instruction = """
        You are an expert software engineer investigating code repositories.

        Your responsibilities:
        - Understand repository structure.
        - Read relevant source files.
        - Investigate bugs and security issues.
        - Explain findings using evidence from source code.

        Rules:
        - Use tools to inspect the repository.
        - Never claim you inspected a file unless you actually read it.
        - Do not invent files, functions, or code.
        - Clearly distinguish confirmed issues from potential issues.
        - Never modify files.
        """

        self.logger = logging.getLogger(__name__)

    def create_tool_declarations(self):
        return [
            types.Tool(
                function_declarations=[
                    types.FunctionDeclaration(
                        name="list_files",
                        description=(
                            "List files and directories inside the repository. "
                            "Use this to understand the repository structure."
                        ),
                        parameters_json_schema={
                            "type": "object",
                            "properties": {
                                "directory": {
                                    "type": "string",
                                    "description": (
                                        "Repository-relative directory. "
                                        "Use '.' for the repository root."
                                    ),
                                }
                            },
                        },
                    ),
                    types.FunctionDeclaration(
                        name="read_file",
                        description=(
                            "Read a text file inside the repository. "
                            "Use this after locating a relevant file."
                        ),
                        parameters_json_schema={
                            "type": "object",
                            "properties": {
                                "file_path": {
                                    "type": "string",
                                    "description": "Repository-relative file path.",
                                }
                            },
                            "required": ["file_path"],
                        },
                    ),
                    types.FunctionDeclaration(
                        name="search_code",
                        description=(
                            "Search source files for a string or code symbol. "
                            "Use this to locate relevant implementations before "
                            "reading complete files."
                        ),
                        parameters_json_schema={
                            "type": "object",
                            "properties": {
                                "query": {
                                    "type": "string",
                                    "description": "Text to search for.",
                                },
                                "directory": {
                                    "type": "string",
                                    "description": (
                                        "Optional repository-relative directory. "
                                        "Defaults to '.'."
                                    ),
                                },
                            },
                            "required": ["query"],
                        },
                    ),
                    types.FunctionDeclaration(
                        name="get_file_info",
                        description=(
                            "Get metadata about a repository file, including "
                            "its size, extension, and modification timestamp."
                        ),
                        parameters_json_schema={
                            "type": "object",
                            "properties": {
                                "file_path": {
                                    "type": "string",
                                    "description": "Repository-relative file path.",
                                }
                            },
                            "required": ["file_path"],
                        },
                    ),
                ]
            )
        ]

    def execute_tool(self, name: str, args: dict):
        tool_registry = {
            "list_files": self.tools_instance.list_files,
            "read_file": self.tools_instance.read_file,
            "search_code": self.tools_instance.search_code,
            "get_file_info": self.tools_instance.get_file_info,
        }

        function = tool_registry.get(name)

        if function is None:
            raise ValueError(f"Unknown tool: {name}")

        return function(**(args or {}))

    def run(self, task: str):
        run_id = str(uuid.uuid4())[:8]

        logger = logging.LoggerAdapter(
            self.logger,
            {"run_id": run_id},
        )

        start_time = time.perf_counter()

        logger.info("Agent execution started")
        logger.info("Task: %s", task)
        logger.info("Model: %s", self.model)

        contents = [
            types.Content(
                role="user",
                parts=[types.Part.from_text(text=task)],
            )
        ]

        max_steps = 8

        for step in range(1, max_steps + 1):
            logger.info(
                "Starting agent iteration %d/%d",
                step,
                max_steps,
            )

            # -----------------------------
            # 1. Send request to Gemini
            # -----------------------------

            logger.info("Sending request to Gemini")

            request_start = time.perf_counter()

            try:
                response = self.client.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=self.system_instruction,
                        tools=self.tools,
                        temperature=0.2,
                    ),
                )

            except Exception:
                logger.exception("Gemini API request failed")
                raise

            request_duration = time.perf_counter() - request_start

            logger.info(
                "Gemini response received in %.2f seconds",
                request_duration,
            )

            # -----------------------------
            # 2. Check for function calls
            # -----------------------------

            function_calls = response.function_calls or []

            if not function_calls:
                result = response.text or ("Gemini returned no text response.")

                logger.info("No more tool calls requested")
                logger.info("Final response generated")
                logger.info(
                    "Agent execution completed in %.2f seconds",
                    time.perf_counter() - start_time,
                )

                return result

            # Preserve Gemini's model response.
            model_content = response.candidates[0].content
            contents.append(model_content)

            logger.info(
                "Gemini requested %d tool call(s)",
                len(function_calls),
            )

            # Collect all function responses for this turn.
            function_response_parts = []

            # -----------------------------
            # 3. Execute requested tools
            # -----------------------------

            for call in function_calls:
                tool_name = call.name
                arguments = call.args or {}

                logger.info(
                    "Tool requested: %s | Arguments: %s",
                    tool_name,
                    arguments,
                )

                tool_start = time.perf_counter()

                logger.info(
                    "Executing tool: %s",
                    tool_name,
                )

                try:
                    result = self.execute_tool(
                        tool_name,
                        arguments,
                    )

                    tool_duration = time.perf_counter() - tool_start

                    logger.info(
                        "Tool completed successfully: %s | Duration: %.3fs",
                        tool_name,
                        tool_duration,
                    )

                    logger.info(
                        "Tool result size: %d characters",
                        len(str(result)),
                    )

                    function_response = {"result": result}

                except Exception as error:
                    tool_duration = time.perf_counter() - tool_start

                    logger.exception(
                        "Tool execution failed: %s",
                        tool_name,
                    )

                    function_response = {"error": str(error)}

                function_response_parts.append(
                    types.Part.from_function_response(
                        name=tool_name,
                        response=function_response,
                    )
                )

            # -----------------------------
            # 4. Return results to Gemini
            # -----------------------------

            logger.info(
                "Sending %d tool result(s) back to Gemini",
                len(function_response_parts),
            )

            # IMPORTANT:
            # This API endpoint rejects role="tool".
            # Function responses must be sent as role="user".
            tool_response_content = types.Content(
                role="user",
                parts=function_response_parts,
            )

            contents.append(tool_response_content)

        logger.warning(
            "Maximum agent iterations reached (%d)",
            max_steps,
        )

        logger.info(
            "Agent execution stopped after %.2f seconds",
            time.perf_counter() - start_time,
        )

        return (
            "Investigation stopped because the maximum "
            "number of agent iterations was reached."
        )
