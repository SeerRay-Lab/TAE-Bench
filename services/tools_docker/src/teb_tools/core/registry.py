"""Tool registry: one typed Python function per tool, shared by the MCP and REST front ends."""

from dataclasses import dataclass
from typing import Callable

# Field descriptions are sent to the model as part of the JSON schema.
from pydantic import Field  # noqa: F401  (re-exported for tool modules)


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    fn: Callable
    kind: str  # deterministic | model | network


TOOLS: dict[str, ToolSpec] = {}


def tool(name: str, description: str, kind: str = "deterministic") -> Callable[[Callable], Callable]:
    def register(fn: Callable) -> Callable:
        if name in TOOLS:
            raise RuntimeError(f"duplicate tool name: {name}")
        TOOLS[name] = ToolSpec(name=name, description=description.strip(), fn=fn, kind=kind)
        return fn

    return register
