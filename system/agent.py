"""Plan execution, independent of the input/output interface."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile

from .models import image_content
from .plans import PLANNER_PROMPT, parse_plan, validate_plan


class Agent:
    def __init__(self, llm, vlm, history, functions, interface, system_prompt: str, root: Path, diagnostics_directory=None):
        self.llm = llm
        self.vlm = vlm
        self.history = history
        self.functions = functions
        self.interface = interface
        self.system_prompt = system_prompt
        self.root = root
        self.diagnostics_directory = Path(diagnostics_directory) if diagnostics_directory else root / "data" / "diagnostics"

    def messages(self, system_instruction: str, content) -> list:
        return [
            {"role": "system", "content": self.system_prompt + "\n\n" + system_instruction},
            *self.history.messages(self.interface.conversation_id),
            {"role": "user", "content": content},
        ]

    def record(self, role: str, content: str):
        self.history.append(self.interface.conversation_id, role, content)

    def respond(self, text: str):
        self.record("user", text)
        self.execute_step({
            "title": "user input", "type": "idea", "instruction": text,
            "inputs": [], "outputs": [],
        }, {})

    def create_plan_from_idea(self, instruction: str, available_inputs: dict, required_outputs: list):
        request = json.dumps({
            "instruction": instruction,
            "available_inputs": available_inputs,
            "required_outputs": required_outputs,
            "functions": self.functions.discover(),
        }, ensure_ascii=False)
        messages = self.messages(
            PLANNER_PROMPT,
            "Generate an executable plan for the following request. "
            "Do not answer the task directly or summarize this input. "
            "Return exactly one JSON object with steps and slots.\n\n"
            + request,
        )
        response = self.llm.complete(messages)
        try:
            plan = parse_plan(response)
            if not isinstance(plan, dict) or not isinstance(plan.get("slots"), dict):
                raise ValueError("Planner must return a plan with a slots object")
            # Input values come from the caller, not the model's reconstruction.
            plan["slots"].update(deepcopy(available_inputs))
            validate_plan(plan, required_outputs)
        except ValueError as error:
            try:
                self.diagnostics_directory.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", prefix="planner-", suffix=".json",
                    dir=self.diagnostics_directory, delete=False,
                ) as diagnostic:
                    json.dump({"error": str(error), "messages": messages, "response": response}, diagnostic, ensure_ascii=False, indent=2)
                    path = diagnostic.name
            except OSError as logging_error:
                raise ValueError(f"{error}; could not save planner response: {logging_error}") from error
            raise ValueError(f"{error}; raw planner response saved to {path}") from error
        return plan

    def advance_plan(self, plan: dict) -> list:
        for step in plan["steps"]:
            result = self.execute_step(step, plan["slots"])
            if step["type"] == "result":
                return result
        return []

    @staticmethod
    def store_outputs(step: dict, slots: dict, values: list):
        if not isinstance(values, list) or len(values) != len(step["outputs"]):
            raise ValueError(f"{step['title']}: returned values must match output slots")
        slots.update(zip(step["outputs"], values))

    def media_path(self, value) -> str:
        if not isinstance(value, str):
            raise ValueError("Media input must be a local file path")
        path = (self.root / value).resolve()
        if not path.is_file():
            raise ValueError(f"Media file does not exist: {path}")
        return str(path)

    def execute_step(self, step: dict, slots: dict):
        inputs = [slots[name] for name in step["inputs"]]
        kind = step["type"]
        if kind == "idea":
            child = self.create_plan_from_idea(
                step["instruction"], dict(zip(step["inputs"], inputs)), step["outputs"],
            )
            self.store_outputs(step, slots, self.advance_plan(child))
        elif kind == "text":
            if not isinstance(inputs[0], str):
                raise ValueError("Text input must be a string")
            self.interface.send_text(inputs[0])
            self.record("assistant", inputs[0])
        elif kind in {"image", "audio"}:
            path = self.media_path(inputs[0])
            getattr(self.interface, f"send_{kind}")(path)
            self.record("user", f"{kind} data received: {path}")
        elif kind == "llm":
            content = json.dumps({"instruction": step["instruction"], "inputs": inputs}, ensure_ascii=False)
            output = self.llm.complete(self.messages("Perform the current instruction using its inputs and conversation context.", content))
            self.store_outputs(step, slots, [output])
        elif kind == "vlm":
            content = [
                {"type": "text", "text": json.dumps({"instruction": step["instruction"], "inputs": inputs[1:]}, ensure_ascii=False)},
                image_content(self.media_path(inputs[0])),
            ]
            output = self.vlm.complete(self.messages("Analyze the supplied image according to the current instruction.", content))
            self.store_outputs(step, slots, [output])
        elif kind == "function":
            self.store_outputs(step, slots, self.functions.call(step["instruction"], inputs))
        elif kind == "result":
            return inputs
        else:
            raise ValueError(f"Unknown step type: {kind}")
