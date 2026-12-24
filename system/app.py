"""Application assembly and entry point."""

import argparse
from pathlib import Path
import sys

from .agent import Agent
from .config import load_config
from .functions import FunctionRegistry
from .history import History
from .interfaces import create_interface
from .models import ModelClient


def main() -> int:
    parser = argparse.ArgumentParser(description="Local autonomous agent")
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "config.json")
    arguments = parser.parse_args()
    history = None
    try:
        config_path = arguments.config.resolve()
        config = load_config(config_path)
        interface = create_interface(config["interfaces"])
        functions = FunctionRegistry(
            config["functions"]["directory"],
            config["functions"].get("timeout_seconds", 300),
            config_path.parent,
        )
        history = History(config["history"]["database"])
        agent = Agent(
            ModelClient(config["models"]["llm"]),
            ModelClient(config["models"]["vlm"]),
            history, functions, interface,
            config["agent"]["system_prompt"], config_path.parent,
            config["agent"]["diagnostics_directory"],
        )
        print("Filia CLI. Enter /quit or send EOF to exit.")
        while True:
            text = interface.receive()
            if text is None:
                break
            if not text.strip():
                continue
            try:
                agent.respond(text)
            except Exception as error:
                # Preserve successful sends; do not retry partially executed plans.
                interface.report_error(str(error))
        return 0
    except KeyboardInterrupt:
        print("\nStopped.")
        return 0
    except Exception as error:
        print(f"Startup error: {error}", file=sys.stderr)
        return 1
    finally:
        if history is not None:
            history.close()
