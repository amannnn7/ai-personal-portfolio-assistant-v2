"""Measure first-token latency from the local Aman's AI /api/chat SSE endpoint."""
from __future__ import annotations

import json
import sys
import time

import requests

URL = "http://127.0.0.1:8000/api/chat"


def main() -> int:
    prompt = input("Enter a portfolio-related question: ").strip()
    if not prompt:
        print("No question entered.")
        return 1

    started = time.perf_counter()
    first_token_at: float | None = None

    try:
        with requests.post(
            URL,
            json={"message": prompt, "history": []},
            stream=True,
            timeout=(10, 180),
        ) as response:
            print(f"HTTP status: {response.status_code}")
            if not response.ok:
                try:
                    print("Server response:", response.json())
                except ValueError:
                    print(response.text[:1000])
                return 1

            print("SSE events (timestamps are relative to request start):", flush=True)
            for line in response.iter_lines(chunk_size=1, decode_unicode=True):
                if not line:
                    continue
                if not line.startswith("data:"):
                    continue

                payload = line[5:].strip()
                if payload == "[DONE]":
                    break

                try:
                    event = json.loads(payload)
                except json.JSONDecodeError:
                    print("\n[Invalid SSE JSON]", repr(payload), flush=True)
                    return 2

                elapsed = time.perf_counter() - started
                if "provider" in event:
                    print(
                        f"\n[{elapsed:.2f}s] provider={event.get('provider')} "
                        f"model={event.get('model')}",
                        flush=True,
                    )
                elif "token" in event:
                    if first_token_at is None:
                        first_token_at = elapsed
                        print(f"\nFirst visible token at {elapsed:.2f}s", flush=True)
                        print("Answer: ", end="", flush=True)
                    print(event["token"], end="", flush=True)
                elif "error" in event:
                    print(f"\n\nServer stream error at {elapsed:.2f}s: {event['error']}", flush=True)
                    return 3

            print()
            if first_token_at is None:
                print("No text token was received.")
                return 4
            print(f"\nTime to first token: {first_token_at:.2f}s")
            print(f"Total time: {time.perf_counter() - started:.2f}s")
            return 0

    except requests.RequestException as exc:
        print(f"Request failed: {exc}")
        return 5


if __name__ == "__main__":
    raise SystemExit(main())
