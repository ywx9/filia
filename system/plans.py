"""Plan generation instructions and structural validation."""

import json


PLANNER_PROMPT = """Create an executable plan for the requested instruction.
Return only a JSON object: {"steps": [...], "slots": {...}}.
Every step has title (string), type (string), instruction, inputs (slot-name
array), and outputs (slot-name array). Declare all referenced slots in slots.
Use null for slots to be populated later. Initialize constant inputs with their
actual JSON values. Never invent tool results, file paths, or user requirements.

Types:
- idea: instruction is a task to decompose into a child plan. inputs are copied
  by name and value into its independent slots. outputs receive its result.
- llm: instruction is a reasoning/writing task. inputs provide optional context.
  Exactly one output receives text. Conversation history is included automatically.
- vlm: instruction is an image analysis task. First input is an existing image
  path; remaining inputs are optional context. Exactly one output receives text.
- function: instruction is the exact function name. inputs supply its positional
  arguments; outputs receive its returned array in order. See function descriptions.
- text/image/audio: instruction is null. Exactly one input is sent to the user;
  there are no outputs. CLI displays paths for media.
- result: instruction is null, outputs is empty. Return the input values to the
  calling step in order and immediately stop this plan. The result arity must
  match required_outputs. With no required outputs a plan may finish normally.

Use conversation history for the user's request. Internal model/function outputs
are NOT added to history automatically: pass needed results through inputs.
Only sent text and media notifications are recorded. Send completed work promptly.
Choose when to send and check media; do not assume checking requires regeneration.
A final response may suggest improvements or apologize when appropriate.
The function catalog is refreshed for every plan and every function call. A
script created during execution can be called by a later step in the same plan.
Provide an appropriate user-visible response when fulfilling a top-level request.

For example, a request that only needs a text answer can use this plan:
{"steps": [
  {"title": "Compose reply", "type": "llm",
   "instruction": "Answer the user's request.", "inputs": [], "outputs": ["reply"]},
  {"title": "Send reply", "type": "text", "instruction": null,
   "inputs": ["reply"], "outputs": []}
], "slots": {"reply": null}}
Use the actual request to select appropriate steps. Do not output model metadata,
capability descriptions, file headers, Markdown, or explanatory text.
"""


def parse_plan(text: str) -> dict:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError as error:
        original_error = error

    # Some local models surround their answer with reasoning, Markdown, or
    # explanatory text. Decode complete values, never trim at the last brace:
    # slot values can themselves contain braces and Python source code.
    decoder = json.JSONDecoder()
    candidates = []
    position = 0
    while position < len(text):
        if text[position] not in '{["':
            position += 1
            continue
        try:
            value, end = decoder.raw_decode(text, position)
        except json.JSONDecodeError:
            position += 1
            continue
        if isinstance(value, dict) and "steps" in value and "slots" in value:
            candidates.append(value)
        # Do not mistake nested JSON or braces inside string values for plans.
        position = end
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        raise ValueError("Planner returned multiple plan objects; refusing to choose one")
    raise ValueError(
        f"Planner returned invalid JSON: {original_error.msg} "
        f"(line {original_error.lineno}, column {original_error.colno})"
    ) from original_error


def validate_plan(plan: dict, required_outputs: list):
    if not isinstance(plan, dict) or not isinstance(plan.get("steps"), list) or not isinstance(plan.get("slots"), dict):
        raise ValueError("A plan must contain a steps array and a slots object")
    slots = plan["slots"]
    available = {name for name, value in slots.items() if value is not None}
    has_result = False
    kinds = {"idea", "llm", "vlm", "function", "text", "image", "audio", "result"}
    for index, step in enumerate(plan["steps"]):
        prefix = f"Step {index + 1}"
        if not isinstance(step, dict) or not isinstance(step.get("title"), str):
            raise ValueError(f"{prefix} must have a title")
        kind = step.get("type")
        if not isinstance(kind, str) or kind not in kinds:
            raise ValueError(f"{prefix} has an unknown type")
        for field in ("inputs", "outputs"):
            names = step.get(field)
            if not isinstance(names, list) or any(not isinstance(name, str) or name not in slots for name in names):
                raise ValueError(f"{prefix}: {field} must reference declared slots")
        if len(set(step["outputs"])) != len(step["outputs"]):
            raise ValueError(f"{prefix} has duplicate output slots")
        if any(name not in available for name in step["inputs"]):
            raise ValueError(f"{prefix} reads a slot before it has a value")
        instruction = step.get("instruction")
        if kind in {"idea", "llm", "vlm", "function"}:
            if not isinstance(instruction, str) or not instruction.strip():
                raise ValueError(f"{prefix} requires an instruction or function name")
        elif instruction is not None:
            raise ValueError(f"{prefix} must have a null instruction")
        if kind in {"text", "image", "audio"} and (len(step["inputs"]) != 1 or step["outputs"]):
            raise ValueError(f"{prefix} must have one input and no outputs")
        if kind in {"llm", "vlm"} and len(step["outputs"]) != 1:
            raise ValueError(f"{prefix} must have one output")
        if kind == "vlm" and not step["inputs"]:
            raise ValueError(f"{prefix} requires an image input")
        if kind == "result":
            if step["outputs"] or len(step["inputs"]) != len(required_outputs):
                raise ValueError(f"{prefix} result must match the calling step's output count")
            has_result = True
            break
        available.update(step["outputs"])
    if required_outputs and not has_result:
        raise ValueError("A plan with required outputs must have a result step")
