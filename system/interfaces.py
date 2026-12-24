"""Interface contract and initial CLI adapter."""

from typing import Protocol
import sys


class Interface(Protocol):
    conversation_id: str

    def receive(self) -> str | None: ...
    def send_text(self, text: str) -> None: ...
    def send_image(self, path: str) -> None: ...
    def send_audio(self, path: str) -> None: ...
    def report_error(self, message: str) -> None: ...


class CLI:
    def __init__(self, settings: dict):
        self.conversation_id = settings["conversation_id"]
        self.prompt = settings.get("prompt", "You> ")

    def receive(self) -> str | None:
        try:
            text = input(self.prompt)
        except EOFError:
            return None
        return None if text.strip() == "/quit" else text

    def send_text(self, text: str):
        print(text, flush=True)

    def send_image(self, path: str):
        print(f"Image: {path}", flush=True)

    def send_audio(self, path: str):
        print(f"Audio: {path}", flush=True)

    def report_error(self, message: str):
        print(f"Error: {message}", file=sys.stderr, flush=True)


INTERFACES = {"cli": CLI}


def create_interface(settings: dict) -> Interface:
    enabled = [name for name, value in settings.items() if value.get("enabled")]
    if len(enabled) != 1:
        raise ValueError("Enable exactly one interface in config.json for this initial runtime")
    name = enabled[0]
    if name not in INTERFACES:
        raise ValueError(f"Interface is not implemented: {name}")
    interface = INTERFACES[name](settings[name])
    if not isinstance(interface.conversation_id, str) or not interface.conversation_id:
        raise ValueError("The interface must have a nonempty conversation_id")
    return interface
