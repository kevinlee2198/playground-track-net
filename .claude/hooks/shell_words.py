from __future__ import annotations

import os
import re
import shlex
from enum import Enum, auto

from held_out import resolve

SHELLS = {"bash", "sh", "zsh", "dash"}
PYTHON = re.compile(r"(?:^|/)python(?:\d+(?:\.\d+)*)?$")
HEREDOC = re.compile(r"<<-?[ \t]*\\?(['\"]?)(\w+)\1")
PIPED_TO = re.compile(r"\|\s*(\S+)")
PUNCTUATION = ";&|()<>\n"
SEPARATORS = set(";|()\n")


class OpenScope(Enum):
    SINGLE_QUOTED = auto()
    DOUBLE_QUOTED = auto()
    COMMAND_SUBSTITUTION = auto()
    SUBSHELL = auto()
    ARITHMETIC = auto()
    PARENTHESIS_IN_ARITHMETIC = auto()


COMMAND_SCOPES = (OpenScope.COMMAND_SUBSTITUTION, OpenScope.SUBSHELL)
ARITHMETIC_SCOPES = (OpenScope.ARITHMETIC, OpenScope.PARENTHESIS_IN_ARITHMETIC)
QUOTE_SCOPES = {"'": OpenScope.SINGLE_QUOTED, '"': OpenScope.DOUBLE_QUOTED}


def basename(word: str) -> str:
    return word.rsplit("/", 1)[-1]


def split_heredocs(command: str) -> tuple[str, list[tuple[str, str]]]:
    """The command without comments and heredoc bodies, and the bodies to check.

    Each body to check comes with its reader, "shell" or "python"; bodies fed
    to anything else are data and are left out.
    """
    kept: list[str] = []
    bodies: list[tuple[str, str]] = []
    pending: list[tuple[str, str | None]] = []
    body: list[str] = []
    stack: list[OpenScope] = []
    for line in command.split("\n"):
        if not pending:
            line, markers = scan_line(line, stack)
            kept.append(line)
            for match in markers:
                reader = reader_of(line[: match.start()], line[match.end() :])
                pending.append((match.group(2), reader))
        elif line.strip() == pending[0][0]:
            if reader := pending.pop(0)[1]:
                bodies.append(("\n".join(body), reader))
            body = []
        else:
            body.append(line)
    if pending and (reader := pending[0][1]):
        bodies.append(("\n".join(body), reader))
    return "\n".join(kept), bodies


def scan_line(line: str, stack: list[OpenScope]) -> tuple[str, list[re.Match[str]]]:
    markers: list[re.Match[str]] = []
    i = 0
    while i < len(line):
        top = stack[-1] if stack else None
        char = line[i]
        step = 1
        if top is OpenScope.SINGLE_QUOTED:
            if char == "'":
                stack.pop()
        elif top in ARITHMETIC_SCOPES:
            if line.startswith("))", i) and top is OpenScope.ARITHMETIC:
                stack.pop()
                step = 2
            elif char == "(":
                stack.append(OpenScope.PARENTHESIS_IN_ARITHMETIC)
            elif char == ")" and top is OpenScope.PARENTHESIS_IN_ARITHMETIC:
                stack.pop()
        elif char == "\\":
            step = 2
        elif line.startswith("$((", i) or (
            top is not OpenScope.DOUBLE_QUOTED and line.startswith("((", i)
        ):
            stack.append(OpenScope.ARITHMETIC)
            step = 3 if char == "$" else 2
        elif line.startswith("$(", i):
            stack.append(OpenScope.COMMAND_SUBSTITUTION)
            step = 2
        elif top is OpenScope.DOUBLE_QUOTED:
            if char == '"':
                stack.pop()
        elif char in QUOTE_SCOPES:
            stack.append(QUOTE_SCOPES[char])
        elif char == "(":
            stack.append(OpenScope.SUBSHELL)
        elif char == ")":
            if top in COMMAND_SCOPES:
                stack.pop()
        elif line.startswith("<<<", i):
            step = 3
        elif match := HEREDOC.match(line, i):
            markers.append(match)
            step = match.end() - i
        elif char == "#" and (i == 0 or line[i - 1] in " \t;&|()<>"):
            return line[:i], markers
        i += step
    return line, markers


def reader_of(before: str, after: str) -> str | None:
    words = re.split(r"[;&|(]", before)[-1].split()
    piped = PIPED_TO.search(after)
    if piped:
        words.append(piped.group(1))
    for i, word in enumerate(words):
        if basename(word) in SHELLS and all(w.startswith("-") for w in words[i + 1 :]):
            return "shell"
        if PYTHON.search(word):
            return "python"
    return None


def simple_commands(command: str) -> list[tuple[list[str], list[str]]]:
    """The words of each simple command, and its redirection targets.

    Raises:
        ValueError: If shlex cannot split the command (unbalanced quotes).
    """
    lexer = shlex.shlex(command, posix=True, punctuation_chars=PUNCTUATION)
    lexer.whitespace_split = True
    lexer.whitespace = " \t\r"
    lexer.commenters = ""
    commands: list[tuple[list[str], list[str]]] = [([], [])]
    target_next = False
    for token in lexer:
        words, targets = commands[-1]
        if target_next:
            targets.append(token)
            target_next = False
        elif not set(token) <= set(PUNCTUATION):
            words.append(token)
        elif set(token) & SEPARATORS or token in ("&", "&&"):
            commands.append(([], []))
        else:
            if words and words[-1].isdigit():
                words.pop()
            target_next = True
    return [(words, targets) for words, targets in commands if words or targets]


def cwd_after(words: list[str], cwd: str, pushed: list[str]) -> str:
    """The working directory after the simple command ``words``.

    ``cd`` and ``pushd`` move it, and ``popd`` returns to the directory the
    last ``pushd`` left; ``pushed`` is that stack, which this updates.
    """
    if not words or words[0] not in ("cd", "pushd", "popd"):
        return cwd
    if words[0] == "popd":
        return pushed.pop() if pushed else cwd
    args = [w for w in words[1:] if w == "-" or not w.startswith("-")]
    if not args:
        return os.path.expanduser("~") if words[0] == "cd" else cwd
    if words[0] == "pushd":
        pushed.append(cwd)
    return cwd if args[0] == "-" else resolve(args[0], cwd)
