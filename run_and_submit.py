#!/usr/bin/env python3
"""Run a smolagents CodeAgent against the course scoring API and submit answers."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv


SCORING_BASE = "https://agents-course-unit4-scoring.hf.space"
ANSWERS_FILE = Path("answers.json")
DOWNLOAD_DIR = Path("downloaded_files")
REQUEST_TIMEOUT = 60


def get_questions() -> list[dict[str, Any]]:
    response = requests.get(f"{SCORING_BASE}/questions", timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    payload = response.json()
    if isinstance(payload, list):
        questions = payload
    elif isinstance(payload, dict) and isinstance(payload.get("questions"), list):
        questions = payload["questions"]
    else:
        raise RuntimeError(f"Unexpected /questions response: {type(payload).__name__}")
    if not all(isinstance(item, dict) for item in questions):
        raise RuntimeError("Unexpected /questions response: one or more entries are not objects")
    return questions


def download_file(task_id: str, file_name: str) -> Path:
    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = Path(file_name).name
    destination = DOWNLOAD_DIR / f"{task_id}_{safe_name}"
    response = requests.get(
        f"{SCORING_BASE}/files/{task_id}", timeout=REQUEST_TIMEOUT, stream=True
    )
    response.raise_for_status()
    with destination.open("wb") as output:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if chunk:
                output.write(chunk)
    if destination.stat().st_size == 0:
        destination.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded empty file for task {task_id}")
    return destination


def clean_answer(text: Any) -> str:
    if text is None:
        return "N/A"
    if isinstance(text, (dict, list)):
        try:
            text = json.dumps(text, ensure_ascii=False)
        except TypeError:
            text = str(text)
    answer = str(text).strip()
    answer = re.sub(
        r"(?i)^\s*(?:final\s+answer\s*:|answer\s*:|result\s*:|=>)\s*",
        "",
        answer,
    )
    for _ in range(2):
        if len(answer) >= 2 and answer[0] == answer[-1] and answer[0] in "\"'":
            answer = answer[1:-1].strip()
    answer = re.sub(r"\s+", " ", answer).strip()
    if not answer:
        return "N/A"
    forbidden = re.compile(r"(?i)\bfinal\s+answer\b")
    if forbidden.search(answer):
        answer = forbidden.sub("", answer).strip(" :-")
    return answer or "N/A"


def build_model() -> Any:
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    hf_token = os.getenv("HF_TOKEN", "").strip()

    if gemini_key:
        from smolagents import LiteLLMModel

        model_id = os.getenv("GEMINI_MODEL_ID", "gemini/gemini-3.8-flash").strip()
        print(f"Using LiteLLM model: {model_id}")
        return LiteLLMModel(model_id=model_id, api_key=gemini_key)

    if hf_token:
        from smolagents import InferenceClientModel

        model_id = os.getenv("HF_MODEL_ID", "Qwen/Qwen2.5-Coder-32B-Instruct").strip()
        print(f"Using HF Inference model: {model_id}")
        return InferenceClientModel(model_id=model_id, token=hf_token)

    raise RuntimeError(
        "Set GEMINI_API_KEY or HF_TOKEN (copy .env.example to .env)."
    )


def build_agent() -> Any:
    from smolagents import (
        CodeAgent,
        DuckDuckGoSearchTool,
        VisitWebpageTool,
    )

    return CodeAgent(
        tools=[DuckDuckGoSearchTool(), VisitWebpageTool()],
        model=build_model(),
        max_steps=12,
        additional_authorized_imports=[
            "pandas",
            "numpy",
            "json",
            "re",
            "math",
            "csv",
            "os",
            "openpyxl",
            "pypdf",
            "PIL",
            "datetime",
            "collections",
            "statistics",
        ],
    )


def make_prompt(question: dict[str, Any], file_path: Path | None) -> str:
    text = str(question.get("question", "")).strip()
    prompt = f"""Answer this task exactly.

Question:
{text}

Output requirements:
- Return ONLY the exact final answer, with no explanation, preamble, or prefixes.
- Numbers: digits only (unless the question clearly requires units or a name).
- Dates: YYYY-MM-DD.
- Lists: comma-separated items in alphabetically sorted order.
- Yes/No questions: answer exactly yes or no.
- Never include "FINAL ANSWER" or any "Answer:"/ "Result:" prefix.
- If the evidence is insufficient, output N/A.
"""
    if file_path:
        prompt += f"""
An attached file is available at this local path:
{file_path.as_posix()}

Inspect the file using Python. Use pandas/openpyxl for spreadsheets, pypdf for PDFs, and normal text/file reading for text formats. Do not assume file contents; inspect and calculate as needed.
"""
    return prompt


def load_saved_answers() -> list[dict[str, str]]:
    if not ANSWERS_FILE.exists():
        return []
    try:
        payload = json.loads(ANSWERS_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        print(f"Could not read {ANSWERS_FILE}: {exc}", file=sys.stderr)
        return []
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    print(f"Unexpected {ANSWERS_FILE} format; expected a list", file=sys.stderr)
    return []


def save_answers(answers: list[dict[str, str]]) -> None:
    temporary = ANSWERS_FILE.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(answers, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(ANSWERS_FILE)


def submit(username: str, agent_code_url: str, answers: list[dict[str, str]]) -> None:
    response = requests.post(
        f"{SCORING_BASE}/submit",
        json={
            "username": username,
            "agent_code": agent_code_url,
            "answers": answers,
        },
        timeout=180,
    )
    print(f"Submit HTTP status: {response.status_code}")
    try:
        print(json.dumps(response.json(), ensure_ascii=False, indent=2))
    except requests.JSONDecodeError:
        print(response.text)
    response.raise_for_status()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None, help="Process at most N questions")
    parser.add_argument("--test", action="store_true", help="Process only the first question")
    parser.add_argument(
        "--resume", action="store_true", help="Resume from task IDs already in answers.json"
    )
    return parser.parse_args()


def run_with_retry(agent: Any, prompt: str, attempts: int = 3) -> Any:
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return agent.run(prompt)
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            print(f"Agent attempt {attempt}/{attempts} failed: {exc}", file=sys.stderr)
            if attempt < attempts:
                wait = 5 * attempt
                print(f"Retrying in {wait}s...", file=sys.stderr)
                time.sleep(wait)
    raise last_error  # type: ignore[misc]


def main() -> int:
    load_dotenv()
    args = parse_args()
    if args.limit is not None and args.limit < 1:
        print("--limit must be positive", file=sys.stderr)
        return 2

    try:
        questions = get_questions()
    except (requests.RequestException, RuntimeError) as exc:
        print(f"Failed to fetch questions: {exc}", file=sys.stderr)
        return 1

    if args.test:
        questions = questions[:1]
    elif args.limit is not None:
        questions = questions[: args.limit]

    saved = load_saved_answers() if args.resume else []
    saved_by_id = {
        str(item.get("task_id")): item for item in saved if item.get("task_id")
    }
    answers = list(saved) if args.resume else []

    try:
        agent = build_agent()
    except Exception as exc:
        print(f"Failed to initialize agent: {exc}", file=sys.stderr)
        return 1

    for index, question in enumerate(questions, start=1):
        task_id = str(question.get("task_id", "")).strip()
        if not task_id:
            print(f"Skipping question {index}: missing task_id", file=sys.stderr)
            continue
        if args.resume and task_id in saved_by_id:
            print(f"[{index}/{len(questions)}] task {task_id}: resumed")
            continue

        file_path: Path | None = None
        file_name = question.get("file_name")
        if file_name:
            try:
                file_path = download_file(task_id, str(file_name))
            except (requests.RequestException, OSError, RuntimeError) as exc:
                print(f"Task {task_id} file download failed: {exc}", file=sys.stderr)

        prompt = make_prompt(question, file_path)
        try:
            raw_answer = run_with_retry(agent, prompt)
            submitted_answer = clean_answer(raw_answer)
        except Exception as exc:
            print(f"Task {task_id} agent failed: {exc}", file=sys.stderr)
            submitted_answer = "N/A"

        answers.append({"task_id": task_id, "submitted_answer": submitted_answer})
        save_answers(answers)
        print(f"[{index}/{len(questions)}] task {task_id}: {submitted_answer}")

    username = os.getenv("HF_USERNAME", "").strip()
    agent_code_url = os.getenv("AGENT_CODE_URL", "").strip()
    if not username:
        print("HF_USERNAME is not set", file=sys.stderr)
        return 1
    if not agent_code_url or "<my-user>" in agent_code_url:
        print("AGENT_CODE_URL must be set to your public GitHub repository", file=sys.stderr)
        return 1

    try:
        submit(username, agent_code_url, answers)
    except (requests.RequestException, requests.JSONDecodeError) as exc:
        print(f"Submission failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())