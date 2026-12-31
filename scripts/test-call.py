#!/usr/bin/env python3
"""Hold one real call with a running server, using the real models.

Downloads the models, creates a voice and a receptionist, asks it questions
and fails unless the answers are right. It leaves its voice and agent behind,
so point it at a throwaway install.

    python scripts/test-call.py [--url http://127.0.0.1:17493] [--wav question.wav]

The recording, if given, must ask what time the company opens on Saturday.
"""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
import uuid

MODELS = ("kokoro", "whisper-base", "qwen3-1.7b")

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--url", default="http://127.0.0.1:17493")
parser.add_argument("--wav")
args = parser.parse_args()


def request(method, path, body=None, content_type="application/json", timeout=600):
    if body is not None and not isinstance(body, bytes):
        body = json.dumps(body).encode()
    req = urllib.request.Request(args.url + path, data=body, method=method, headers={"Content-Type": content_type})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as res:
            return json.load(res)
    except urllib.error.HTTPError as e:
        sys.exit(f"{method} {path}: {e.code} {e.read().decode()[:500]}")


def models():
    return {m["model_name"]: m for m in request("GET", "/models/status")["models"]}


for _ in range(3):  # Hugging Face sometimes refuses with "too many requests"
    waiting = [name for name in MODELS if not models()[name]["downloaded"]]
    for name in waiting:
        request("POST", "/models/download", {"model_name": name})
    while any(m["downloading"] for name, m in models().items() if name in waiting):
        time.sleep(3)
missing = [name for name in MODELS if not models()[name]["downloaded"]]
if missing:
    sys.exit(f"could not download {', '.join(missing)}")

health = request("GET", "/health")
print("backend:", health["backend_type"], health.get("gpu_type") or "cpu")

voice = request(
    "POST",
    "/profiles",
    {
        "name": f"Test voice {uuid.uuid4().hex[:6]}",
        "voice_type": "preset",
        "preset_engine": "kokoro",
        "preset_voice_id": "bf_emma",
        "default_engine": "kokoro",
    },
)
agent = request(
    "POST",
    "/agents",
    {
        "name": "Test receptionist",
        "mode": "customer_service",
        "profile": voice["id"],
        "engine": "kokoro",
        "llm_model_size": "1.7B",
        "agent_name": "Emma",
        "company_name": "Demo Company",
        "brief": "Demo Company helps small offices with internet and phones.",
        "goal": "Answer the caller's question.",
    },
)
request(
    "POST",
    f"/agents/{agent['id']}/knowledge",
    {
        "title": "Opening hours",
        "content": "We are open Monday to Friday 8am to 8pm, and Saturday 9am to 5pm. We are closed on Sunday.",
    },
)
call = request("POST", f"/agents/{agent['id']}/calls/inbound", {"phone": "+447700900123", "name": "Test Caller"})
call_id = call["call_id"]


def ask(label, expected, path, body, content_type="application/json"):
    start = time.monotonic()
    request("POST", path, body, content_type)
    took = time.monotonic() - start
    turns = request("GET", f"/calls/{call_id}")["turns"]
    heard = [t["text"] for t in turns if t["role"] == "customer"][-1]
    answer = [t["text"] for t in turns if t["role"] == "agent"][-1]
    print(f"{took:5.1f}s  {label}: {heard}\n        -> {answer}", flush=True)
    # Speech recognition can add made-up words that the answer happens to survive.
    return any(word in answer.lower() for word in expected) and len(heard.split()) <= 15


passed = [
    ask("typed", ("closed", "not open"), f"/calls/{call_id}/turn", {"text": "Are you open on Sunday?"}),
    ask("typed", ("8",), f"/calls/{call_id}/turn", {"text": "What time do you open on Monday?"}),
]
if args.wav:
    boundary = uuid.uuid4().hex
    with open(args.wav, "rb") as f:
        audio = f.read()
    form = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="question.wav"\r\n'
        f"Content-Type: audio/wav\r\n\r\n"
    ).encode()
    form += audio + f"\r\n--{boundary}--\r\n".encode()
    content_type = f"multipart/form-data; boundary={boundary}"
    passed.append(ask("spoken", ("9", "nine"), f"/calls/{call_id}/turn/audio", form, content_type))
passed.append(
    ask(
        "typed",
        ("person", "team", "colleague"),
        f"/calls/{call_id}/turn",
        {"text": "Can I speak to a real person please?"},
    )
)
print("PASSED" if all(passed) else "FAILED")
sys.exit(not all(passed))
