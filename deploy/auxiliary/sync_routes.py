"""Sync only the two approved auxiliary routes into the production stack."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

STACK = Path("/opt/stacks/ailauncher")
SOURCE = Path("/etc/ailauncher/gateway.env")
ROUTES = {
    "OCR_ENABLED": "true",
    "OCR_BACKEND_URL": "http://172.30.81.1:8020/v1",
    "OCR_BACKEND_MODEL": "glm-ocr",
    "OCR_MODEL_ALIASES": "ocr,glm-ocr",
    "OCR_MAX_IMAGE_SIDE": "1600",
    "EMBEDDINGS_ENABLED": "true",
    "EMBEDDINGS_BACKEND_URL": "http://172.30.81.1:8021/v1",
    "EMBEDDINGS_BACKEND_MODEL": "qwen3-embedding",
    "EMBEDDINGS_MODEL_ALIASES": "qwen3-embedding",
    "EMBEDDINGS_DIMENSIONS": "1024",
    "EMBEDDINGS_MAX_CONTEXT_TOKENS": "2048",
}


def config(env_file):
    raw = subprocess.check_output(
        ["docker", "compose", "--env-file", str(env_file), "-f",
         "compose.shared.yml", "config", "--format", "json"], cwd=STACK
    )
    return json.loads(raw)["services"]["gateway"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="atomically update .env")
    args = parser.parse_args()
    # Do not read the registry or copy chat settings from the protected file.
    pattern = "^(" + "|".join(ROUTES) + ")="
    lines = subprocess.check_output(
        ["sudo", "-n", "grep", "-E", pattern, str(SOURCE)], text=True
    ).splitlines()
    if len(lines) != len(ROUTES) or dict(line.split("=", 1) for line in lines) != ROUTES:
        raise SystemExit("Review the production model endpoints and limits before syncing.")
    target = STACK / ".env"
    if target.is_symlink() or not target.is_file():
        raise SystemExit("Expected a regular stack .env")
    original = target.read_text()
    kept = [line for line in original.splitlines() if line.partition("=")[0].strip() not in ROUTES]
    updated = "\n".join(kept + lines) + "\n"
    before = config(target)
    expected = before["environment"]
    expected.update(ROUTES)
    with tempfile.NamedTemporaryFile(mode="w", dir=STACK, delete=False) as f:
        candidate = Path(f.name)
    try:
        candidate.write_text(updated)
        if config(candidate) != before or target.read_text() != original:
            raise SystemExit("Unexpected Compose changes or concurrent edit. No changes applied.")
        if original == updated:
            print("Stack already synchronized.")
        elif args.apply:
            os.replace(candidate, target)
            print("Updated auxiliary routes. Recreate only gateway after draining requests.")
        else:
            print("Validated pending auxiliary changes. Use --apply to persist them.")
    finally:
        candidate.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
