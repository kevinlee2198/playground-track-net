from __future__ import annotations

import os
import sys

try:
    from held_out import path_problem, run_hook
except Exception as err:
    print(
        f"Blocked: guard_paths.py could not import held_out.py ({err!r}).",
        file=sys.stderr,
    )
    sys.exit(2)


def check_call(tool_name: str, tool_input: dict, cwd: str | None = None) -> str | None:
    cwd = cwd or os.getcwd()

    def text(field: str) -> str | None:
        value = tool_input.get(field)
        return value if isinstance(value, str) and value else None

    if tool_name in ("Grep", "Glob"):
        path = text("path") or "."
        extra = text("glob" if tool_name == "Grep" else "pattern")
        words = [path] if extra is None else [path, os.path.join(path, extra)]
        lenient = tool_name == "Glob"
    else:
        words = [w for w in (text("file_path"), text("path")) if w]
        lenient = True
    for word in words:
        if reason := path_problem(word, cwd, roots_ok=lenient, wildcards_ok=lenient):
            return reason
    return None


def check_payload(payload: dict) -> str | None:
    return check_call(payload["tool_name"], payload["tool_input"], payload.get("cwd"))


if __name__ == "__main__":
    sys.exit(run_hook("guard_paths.py", check_payload))
