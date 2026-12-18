import argparse
import asyncio
import json
import os
import secrets
from pathlib import Path

import httpx

from nimbus.settings import ROOT


def load_env():
    path = ROOT / ".env"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line and not line.startswith("#") and "=" in line:
                name, value = line.split("=", 1)
                os.environ.setdefault(name, value)


def init_env():
    destination = ROOT / ".env"
    if destination.exists():
        raise SystemExit(".env already exists; left unchanged")
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    for name in ["TOKEN_ALICE", "TOKEN_ANTON", "TOKEN_OLGA", "TOKEN_BORIS", "INTERNAL_TOKEN", "ADMIN_TOKEN"]:
        text = text.replace(name + "=\n", name + "=" + secrets.token_urlsafe(32) + "\n")
    destination.write_text(text, encoding="utf-8")
    print("Created .env with random local tokens. Start Ollama and pull qwen3:8b and qwen3-embedding:0.6b.")


async def run(command, value):
    headers = {"X-Admin-Token": os.getenv("ADMIN_TOKEN", ""), "Authorization": "Bearer " + os.getenv("TOKEN_ALICE", "")}
    base = os.getenv("APP_URL", "http://localhost:8000")
    async with httpx.AsyncClient(timeout=180, headers=headers) as client:
        if command == "health":
            response = await client.get(base + "/health")
        elif command == "seed":
            response = await client.post(os.getenv("DOMAIN_URL", "http://localhost:8001") + "/seed")
            response.raise_for_status()
            response = await client.post(base + "/admin/seed")
        elif command == "rebuild-memory":
            response = await client.post(base + "/admin/rebuild-memory")
        else:
            response = await client.post(base + "/admin/release/" + value)
        response.raise_for_status()
        print(json.dumps(response.json(), ensure_ascii=False, indent=2))
        if command == "health" and not response.json()["ready"]:
            raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["init-env", "health", "seed", "release", "rebuild-memory"])
    parser.add_argument("value", nargs="?", default="baseline")
    arguments = parser.parse_args()
    load_env()
    if arguments.command == "init-env":
        init_env()
    else:
        asyncio.run(run(arguments.command, arguments.value))


if __name__ == "__main__":
    main()
