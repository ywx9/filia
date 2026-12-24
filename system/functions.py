"""Discover scripts without importing them; execute each call in a new process."""

import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import tokenize


class FunctionRegistry:
    def __init__(self, directory: str, timeout_seconds: float, root: Path):
        self.directory = Path(directory)
        self.timeout = timeout_seconds
        self.root = root
        self.directory.mkdir(parents=True, exist_ok=True)

    def discover(self) -> list:
        functions = []
        for path in sorted(self.directory.glob("*.py")):
            if not path.stem.isidentifier():
                continue
            try:
                with tokenize.open(path) as source:
                    tree = ast.parse(source.read(), filename=str(path))
                functions.append({"name": path.stem, "description": ast.get_docstring(tree) or ""})
            except (SyntaxError, UnicodeError, OSError) as error:
                print(f"Skipping invalid function {path.name}: {error}", file=sys.stderr)
        return functions

    def call(self, name: str, arguments: list) -> list:
        # Re-scan on every call so scripts created during this plan are usable.
        if name not in {item["name"] for item in self.discover()}:
            raise ValueError(f"Unknown function: {name}")
        path = (self.directory / f"{name}.py").resolve()
        environment = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
        environment["FILIA_FUNCTIONS_DIRECTORY"] = str(self.directory.resolve())
        try:
            result = subprocess.run(
                [sys.executable, str(path)],
                input=json.dumps(arguments, ensure_ascii=False),
                capture_output=True,
                text=True,
                encoding="utf-8",
                cwd=self.root,
                env=environment,
                timeout=self.timeout,
            )
        except subprocess.TimeoutExpired as error:
            raise RuntimeError(f"Function {name} timed out after {self.timeout} seconds") from error
        if result.stderr:
            print(result.stderr, end="", file=sys.stderr)
        if result.returncode:
            raise RuntimeError(f"Function {name} exited with code {result.returncode}")
        try:
            outputs = json.loads(result.stdout)
        except json.JSONDecodeError as error:
            raise ValueError(f"Function {name} must write one JSON result array to stdout") from error
        if not isinstance(outputs, list):
            raise ValueError(f"Function {name} must return a JSON array")
        return outputs
