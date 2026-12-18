import argparse
import asyncio
import json
import os
from uuid import uuid4

import httpx

from nimbus.manage import load_env


async def main(arguments):
    headers = {"Authorization": "Bearer " + os.getenv("TOKEN_" + arguments.user.upper(), "")}
    async with httpx.AsyncClient(base_url=arguments.url, headers=headers, timeout=210) as client:
        if arguments.confirm:
            response = await client.post("/proposals/" + arguments.confirm + "/confirm", json={"idempotency_key": arguments.key or arguments.confirm})
            response.raise_for_status()
            print(json.dumps(response.json(), ensure_ascii=False))
            return
        if arguments.remember:
            response = await client.put("/memory/" + arguments.remember, json={"value": arguments.text})
            response.raise_for_status()
            print(response.text)
            return
        if arguments.delete:
            response = await client.delete("/memory/" + arguments.delete)
            response.raise_for_status()
            print(response.text)
            return
        conversation = arguments.conversation
        if not conversation:
            response = await client.post("/conversations")
            response.raise_for_status()
            conversation = response.json()["conversation_id"]
        print("conversation_id:", conversation)
        async with client.stream("POST", "/conversations/" + conversation + "/messages",
                                 json={"text": arguments.text, "idempotency_key": arguments.key or uuid4().hex}) as response:
            response.raise_for_status()
            event = ""
            async for line in response.aiter_lines():
                if line.startswith("event: "):
                    event = line[7:]
                if line.startswith("data: "):
                    data = json.loads(line[6:])
                    if event == "text":
                        print(data["text"], end="", flush=True)
                    elif event in {"proposal", "error", "done", "start"}:
                        print("\n" + event + ": " + json.dumps(data, ensure_ascii=False))
        print()


if __name__ == "__main__":
    load_env()
    parser = argparse.ArgumentParser()
    parser.add_argument("text", nargs="?", default="")
    parser.add_argument("--user", default="alice")
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--conversation")
    parser.add_argument("--key")
    parser.add_argument("--confirm")
    parser.add_argument("--remember")
    parser.add_argument("--delete")
    asyncio.run(main(parser.parse_args()))
