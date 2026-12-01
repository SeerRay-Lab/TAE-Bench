"""Error codes shared by every tool. Tools raise ToolError; the protocol layer turns it into a response.

Each code carries who is to blame, which decides whether the failed call counts as a (redundant) step:
model = the model's call was wrong; env = infrastructure failed; control = run control, not a step.
"""

BLAME = {
    "UNKNOWN_TOOL": "model",
    "INVALID_ARGS": "model",
    "PROTOCOL_ERROR": "model",          # bad submit_answer format, or a call before the run is registered
    "PATH_OUTSIDE_WORKSPACE": "model",
    "FILE_NOT_FOUND": "model",
    "PERMISSION_DENIED": "model",       # the task user may not read/write that path in the execution environment
    "UNSUPPORTED_FORMAT": "model",      # wrong tool for the file type
    "EDIT_NO_MATCH": "model",
    "EDIT_MULTIPLE_MATCHES": "model",
    "EXEC_TIMEOUT": "model",            # the model's command/expression/regex ran too long
    "UPSTREAM_ERROR": "env",
    "UPSTREAM_TIMEOUT": "env",
    "REPLAY_MISS": "env",
    "TOOL_FAILED": "env",               # tool crash or tool-side limit (converter/decoder timeouts)
    "ENV_UNAVAILABLE": "env",           # the run's execution environment could not be reached
    "BUDGET_EXCEEDED": "control",
    "RUN_FINISHED": "control",
}
ERROR_CODES = frozenset(BLAME)


class ToolError(Exception):
    def __init__(self, code: str, message: str):
        if code not in ERROR_CODES:
            raise ValueError(f"invalid error code: {code}")
        super().__init__(message)
        self.code = code
        self.message = message

    @property
    def blame(self) -> str:
        return BLAME[self.code]

    def __str__(self) -> str:
        return f"[{self.code}] {self.message}"


def require(condition: bool, message: str, code: str = "INVALID_ARGS") -> None:
    if not condition:
        raise ToolError(code, message)
