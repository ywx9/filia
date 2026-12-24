import base64
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest

from system.agent import Agent
from system.functions import FunctionRegistry
from system.history import History
from system.plans import parse_plan, validate_plan


ROOT = Path(__file__).resolve().parents[1]


def step(kind, inputs, outputs, instruction=None):
    return dict(title=kind, type=kind, instruction=instruction, inputs=inputs, outputs=outputs)


class Interface:
    conversation_id = "test"

    def __init__(self):
        self.sent = []

    def send_text(self, text):
        self.sent.append(text)

    def send_image(self, path):
        self.sent.append(path)


class QueueModel:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.requests = []

    def complete(self, messages):
        self.requests.append(messages)
        return next(self.responses)


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.history = History(str(self.root / "history.sqlite3"))
        self.addCleanup(self.history.close)
        self.interface = Interface()
        self.registry = FunctionRegistry(str(self.root / "functions"), 5, self.root)

    def agent(self, llm, vlm=None):
        return Agent(llm, vlm or llm, self.history, self.registry, self.interface, "Test", self.root)

    def test_child_result_is_ordered_and_slots_are_independent(self):
        child = {
            "steps": [step("result", ["value"], []), step("text", ["unused"], [])],
            "slots": {"value": "model must not override caller", "unused": "should not send"},
        }
        model = QueueModel(json.dumps(child))
        parent = {"value": {"items": [1]}, "answer": None}
        before = deepcopy(parent["value"])
        self.agent(model).execute_step(step("idea", ["value"], ["answer"], "Return the input"), parent)
        self.assertEqual(parent["answer"], before)
        parent["answer"]["items"].append(2)
        self.assertEqual(parent["value"], before)
        self.assertEqual(self.interface.sent, [])

    def test_create_and_call_function_in_same_plan(self):
        shutil.copyfile(ROOT.parent / "functions" / "write_function.py", self.registry.directory / "write_function.py")
        source = '\"\"\"Return the first argument unchanged. Arguments: [value]. Returns: [value].\"\"\"\nimport json, sys\njson.dump([json.load(sys.stdin)[0]], sys.stdout)\n'
        plan = {
            "steps": [
                step("function", ["name", "source"], ["path"], "write_function"),
                step("function", ["message"], ["reply"], "echo"),
                step("text", ["reply"], []),
            ],
            "slots": dict(name="echo", source=source, message="hello", path=None, reply=None),
        }
        model = QueueModel(json.dumps(plan))
        self.agent(model).respond("Try the new function")
        self.assertEqual(self.interface.sent, ["hello"])
        self.assertIn("echo", [item["name"] for item in self.registry.discover()])
        self.assertEqual(self.history.messages("test"), [
            {"role": "user", "content": "Try the new function"},
            {"role": "assistant", "content": "hello"},
        ])

    def test_internal_output_is_explicit_context_not_history(self):
        model = QueueModel("internal result", "final answer")
        agent = self.agent(model)
        slots = {"internal": None, "final": None}
        agent.execute_step(step("llm", [], ["internal"], "Think"), slots)
        agent.execute_step(step("llm", ["internal"], ["final"], "Reply"), slots)
        self.assertEqual(json.loads(model.requests[1][-1]["content"])["inputs"], ["internal result"])
        self.assertEqual(self.history.messages("test"), [])

    def test_vlm_receives_image_bytes_and_media_history_role(self):
        png = self.root / "image.png"
        data = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aE1sAAAAASUVORK5CYII=")
        png.write_bytes(data)
        vlm = QueueModel("Image checked")
        agent = self.agent(QueueModel(), vlm)
        slots = {"image": "image.png", "result": None}
        agent.execute_step(step("image", ["image"], []), slots)
        agent.execute_step(step("vlm", ["image"], ["result"], "Check"), slots)
        content = vlm.requests[0][-1]["content"]
        self.assertEqual(base64.b64decode(content[1]["image_url"]["url"].split(",")[1]), data)
        self.assertEqual(self.history.messages("test")[0]["role"], "user")

    def test_invalid_plan_is_rejected_before_any_send(self):
        plan = {"steps": [step("text", ["missing"], [])], "slots": {"missing": None}}
        with self.assertRaisesRegex(ValueError, "before it has a value"):
            validate_plan(plan, [])
        with self.assertRaisesRegex(ValueError, "result step"):
            validate_plan({"steps": [], "slots": {}}, ["answer"])

    def test_planner_json_wrappers_and_trailing_text(self):
        plan = {
            "steps": [step("text", ["reply"], [])],
            "slots": {"reply": 'Braces { } and an escaped quote " are data.'},
        }
        encoded = json.dumps(plan)
        for response in (
            encoded,
            encoded + "\nThis completes the plan.",
            "Here is the plan:\n```json\n" + encoded + "\n```\nDone.",
            "<think>I should create a response.</think>\n" + encoded + "<|end|>",
        ):
            with self.subTest(response=response):
                self.assertEqual(parse_plan(response), plan)

    def test_planner_does_not_choose_between_multiple_plans(self):
        encoded = json.dumps({"steps": [], "slots": {}})
        with self.assertRaisesRegex(ValueError, "multiple plan objects"):
            parse_plan(encoded + "\n" + encoded)
        with self.assertRaisesRegex(ValueError, "invalid JSON"):
            parse_plan(encoded[:-1])

    def test_invalid_planner_response_is_saved_without_executing(self):
        response = '{"steps": [broken JSON'
        with self.assertRaisesRegex(ValueError, "raw planner response saved"):
            self.agent(QueueModel(response)).respond("Test")
        diagnostics = list((self.root / "data" / "diagnostics").glob("planner-*.json"))
        self.assertEqual(len(diagnostics), 1)
        saved = json.loads(diagnostics[0].read_text(encoding="utf-8"))
        self.assertEqual(saved["response"], response)
        self.assertIn("Generate an executable plan", saved["messages"][-1]["content"])
        self.assertIn('"instruction": "Test"', saved["messages"][-1]["content"])
        self.assertEqual(self.interface.sent, [])

    def test_model_metadata_is_not_a_plan(self):
        response = '4.json\n{"model": "example", "capabilities": {}}\n```\nDescription.'
        with self.assertRaisesRegex(ValueError, "invalid JSON"):
            parse_plan(response)

    def test_invalid_function_output_and_timeout(self):
        script = self.registry.directory / "bad.py"
        script.write_text('print("not JSON")', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "JSON result array"):
            self.registry.call("bad", [])
        script.write_text('import time\ntime.sleep(5)', encoding="utf-8")
        self.registry.timeout = 0.1
        with self.assertRaisesRegex(RuntimeError, "timed out"):
            self.registry.call("bad", [])

    def test_cli_http_roundtrip_and_restart_history(self):
        requests = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                plan = {
                    "steps": [step("text", ["reply"], [])],
                    "slots": {"reply": "Hello from mock API"},
                }
                body = json.dumps({"choices": [{"message": {"content": json.dumps(plan)}, "finish_reason": "stop"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        config = json.loads((ROOT.parent / "config.json").read_text(encoding="utf-8"))
        for model in config["models"].values():
            model.update(base_url=f"http://127.0.0.1:{server.server_port}/v1", model="test-model", api_key_env="")
        config_path = self.root / "config.json"
        config_path.write_text(json.dumps(config), encoding="utf-8")
        for message in ("first", "second"):
            process = subprocess.run(
                [sys.executable, str(ROOT.parent / "run.py"), "--config", str(config_path)],
                input=message + "\n/quit\n", text=True, capture_output=True, timeout=10,
                cwd=self.root,
            )
            self.assertEqual(process.returncode, 0, process.stderr)
            self.assertEqual(process.stderr, "")
            self.assertIn("Hello from mock API", process.stdout)
        self.assertEqual(len(requests), 2)
        history = requests[1]["messages"][1:-1]
        self.assertEqual([item["content"] for item in history], ["first", "Hello from mock API", "second"])
        self.assertEqual(requests[1]["model"], "test-model")


if __name__ == "__main__":
    unittest.main()
