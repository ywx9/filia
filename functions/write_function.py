"""Create or replace a Python function script in the configured functions directory.

Arguments: [name, source], where name is a Python identifier without .py and
source is the full Python script as a string. Returns: [absolute_script_path].
The script must have a module docstring explaining its arguments and outputs,
read a JSON argument array from stdin, and write one JSON result array to stdout.
Use stderr for logs. The new script is available to subsequent function calls.
"""

import ast
import json
import os
from pathlib import Path
import sys


def main():
    name, source = json.load(sys.stdin)
    if not isinstance(name, str) or not name.isidentifier():
        raise ValueError("name must be a Python identifier without .py")
    if not isinstance(source, str):
        raise ValueError("source must be a string")
    tree = ast.parse(source)
    if not ast.get_docstring(tree):
        raise ValueError("The function script must have a module docstring")
    directory = Path(os.environ.get("FILIA_FUNCTIONS_DIRECTORY", Path(__file__).parent))
    path = directory / f"{name}.py"
    temporary = path.with_suffix(".py.tmp")
    temporary.write_text(source, encoding="utf-8")
    temporary.replace(path)
    json.dump([str(path.resolve())], sys.stdout, ensure_ascii=False)


if __name__ == "__main__":
    main()
