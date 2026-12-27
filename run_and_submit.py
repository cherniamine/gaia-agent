#!/usr/bin/env python3
"""Exécute un CodeAgent smolagents sur l'API de scoring du cours et soumet les réponses."""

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

# Questions requiring vision/audio: our text-only agent cannot solve them.
MEDIA_URL_PATTERNS = [
    r"youtube\.com",
    r"youtu\.be/",
    r"watch\?v=",
    r"\.mp4\b",
    r"\.wav\b",
    r"\.mp3\b",
]
MEDIA_CONTENT_PATTERNS = [
    r"\bon camera\b",
    r"\bsimultaneously\b",
    r"\bvisible in\b",
    r"\bshown in\b",
    r"\bheard in\b",
    r"\bin the (?:video|audio|clip)\b",
    r"\bfrom the (?:video|audio|clip)\b",
]


def is_unsolvable_media_question(question: dict[str, Any]) -> bool:
    text = str(question.get("question", ""))
    if question.get("file_name"):
        return False
    has_url = any(re.search(p, text, re.IGNORECASE) for p in MEDIA_URL_PATTERNS)
    asks_content = any(re.search(p, text, re.IGNORECASE) for p in MEDIA_CONTENT_PATTERNS)
    return has_url and asks_content


def is_daily_quota_error(message: str) -> bool:
    low = message.lower()
    return (
        "tpd" in message
        or "tokens per day" in low
        or ("per day" in low and "limit" in low)
    )


def is_503_error(message: str) -> bool:
    return "503" in message or "UNAVAILABLE" in message or "ServiceUnavailable" in message


def get_questions() -> list[dict[str, Any]]:
    response = requests.get(f"{SCORING_BASE}/questions", timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    payload = response.json()
    if isinstance(payload, list):
        questions = payload
    elif isinstance(payload, dict) and isinstance(payload.get("questions"), list):
        questions = payload["questions"]
    else:
        raise RuntimeError(f"Réponse /questions inattendue : {type(payload).__name__}")
    if not all(isinstance(item, dict) for item in questions):
        raise RuntimeError("Réponse /questions inattendue : certaines entrées ne sont pas des objets")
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
        raise RuntimeError(f"Fichier vide téléchargé pour la tâche {task_id}")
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

    m = re.search(r"final_answer\s*\(\s*['\"]?([^'\")]+)['\"]?\s*\)", answer)
    if m:
        answer = m.group(1).strip()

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
    if "Calling tools:" in answer or "```" in answer or len(answer) > 300:
        return "N/A"
    return answer or "N/A"


def _resolve_provider():
    provider = os.getenv("MODEL_PROVIDER", "").strip().lower()
    specs = {
        "openrouter": (
            "OPENROUTER_API_KEY",
            "OPENROUTER_MODEL_ID",
            "openrouter/qwen/qwen-2.5-72b-instruct:free",
            "https://openrouter.ai/api/v1",
        ),
        "gemini": (
            "GEMINI_API_KEY",
            "GEMINI_MODEL_ID",
            "gemini/gemini-3.5-flash-lite",
            None,
        ),
        "groq": (
            "GROQ_API_KEY",
            "GROQ_MODEL_ID",
            "groq/qwen/qwen3.8-27b",
            "https://api.groq.com/openai/v1",
        ),
    }
    if provider in specs:
        return provider, specs[provider]
    for name, spec in specs.items():
        if os.getenv(spec[0], "").strip():
            return name, spec
    return None, None


def _gemini_fallback_models() -> list[str]:
    raw = os.getenv("GEMINI_FALLBACK_MODELS", "").strip()
    if raw:
        return [m.strip() for m in raw.split(",") if m.strip()]
    return [
        "gemini/gemini-3.8-flash-lite",
        "gemini/gemini-2.5-flash-lite",
    ]


def build_model(model_id_override: str | None = None) -> Any:
    from smolagents import LiteLLMModel

    name, spec = _resolve_provider()
    if name is None:
        token = os.getenv("HF_TOKEN", "").strip()
        if not token:
            raise RuntimeError(
                "Aucune clé trouvée. Définissez OPENROUTER_API_KEY, GEMINI_API_KEY, "
                "GROQ_API_KEY ou HF_TOKEN dans .env"
            )
        from smolagents import InferenceClientModel
        model_id = os.getenv("HF_MODEL_ID", "Qwen/Qwen2.5-Coder-32B-Instruct").strip()
        print(f"Using HF Inference model: {model_id}")
        return InferenceClientModel(model_id=model_id, token=token)

    key_env, model_env, default_model, api_base = spec
    api_key = os.getenv(key_env, "").strip()
    if not api_key:
        raise RuntimeError(f"{key_env} est vide dans .env")
    model_id = (model_id_override or os.getenv(model_env, default_model)).strip()
    print(f"Using provider={name}, model={model_id}")
    kwargs: dict[str, Any] = {
        "model_id": model_id,
        "api_key": api_key,
        "max_tokens": 1024,
        "timeout": 60,
        "num_retries": 0,
    }
    if api_base:
        kwargs["api_base"] = api_base
    return LiteLLMModel(**kwargs)


def build_agent(model_id: str | None = None) -> Any:
    from smolagents import CodeAgent, DuckDuckGoSearchTool, tool

    @tool
    def fetch_wikipedia(title: str) -> str:
        """Fetch the 'Studio albums' section from an English Wikipedia page as clean 'YEAR - ALBUM' lines.
        Uses the Wikipedia parse API with a compliant User-Agent and retry on 429.
        Args:
            title: The Wikipedia page title, e.g. "Mercedes Sosa".
        """
        import requests, re, time
        from markdownify import markdownify as md

        headers = {
            "User-Agent": (
                "GAIA-Course-Agent/1.0 "
                "(https://github.com/cherniamine/gaia-agent; contact: cherniamine@users.noreply.github.com)"
            )
        }
        api = "https://en.wikipedia.org/w/api.php"
        params = {
            "action": "parse",
            "page": title,
            "prop": "text",
            "format": "json",
            "redirects": 1,
        }

        data = None
        last_error: Exception | None = None
        for attempt in range(1, 5):
            try:
                r = requests.get(api, params=params, headers=headers, timeout=30)
                if r.status_code == 429:
                    retry_after = r.headers.get("Retry-After")
                    wait = int(retry_after) if (retry_after and retry_after.isdigit()) else 5 * attempt
                    print(f"[fetch_wikipedia] 429, retry in {wait}s (attempt {attempt}/4)", file=sys.stderr)
                    time.sleep(wait)
                    continue
                r.raise_for_status()
                data = r.json()
                break
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                print(f"[fetch_wikipedia] attempt {attempt}/4 failed: {exc}", file=sys.stderr)
                if attempt < 4:
                    time.sleep(3 * attempt)

        if data is None:
            return f"Wikipedia fetch failed: {last_error}"

        if "error" in data:
            return "Page not found"

        html = data["parse"]["text"]["*"]
        text = md(html)

        m = re.search(r"(?i)#+\s*Studio albums\s*\n", text)
        if not m:
            m = re.search(r"(?i)#+\s*Discography\s*\n", text)
        if m:
            start = m.end()
            next_heading = re.search(r"\n#+\s", text[start:])
            end = start + next_heading.start() if next_heading else len(text)
            section = text[start:end]
        else:
            section = text

        lines: list[str] = []
        for line in section.splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith("|") and line.count("|") >= 2:
                cells = [c.strip() for c in line.strip("|").split("|")]
                if cells and re.match(r"^(19|20)\d{2}$", cells[0]):
                    year = cells[0]
                    album = cells[1] if len(cells) > 1 else ""
                    album = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", album)
                    album = album.replace("''", "").strip()
                    lines.append(f"{year} - {album}")
            else:
                m2 = re.match(r"^((?:19|20)\d{2})\s*[-–—]\s*(.+)$", line)
                if m2:
                    lines.append(f"{m2.group(1)} - {m2.group(2).strip()}")

        if lines:
            return "\n".join(lines)[:6000]
        section = re.sub(r"\n{3,}", "\n\n", section)
        return section[:6000]

    @tool
    def visit_webpage_ua(url: str) -> str:
        """Fetch a webpage using a browser-like User-Agent and return markdown truncated to 2000 chars.
        Args:
            url: The URL to fetch.
        """
        import requests
        from markdownify import markdownify as md

        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
        }
        r = requests.get(url, headers=headers, timeout=20)
        r.raise_for_status()
        return md(r.text)[:2000]

    try:
        search_tool = DuckDuckGoSearchTool(max_results=1)
    except TypeError:
        search_tool = DuckDuckGoSearchTool()

    return CodeAgent(
        tools=[search_tool, fetch_wikipedia, visit_webpage_ua],
        model=build_model(model_id),
        max_steps=5,
        additional_authorized_imports=[
            "pandas", "numpy", "json", "re", "math", "csv", "os",
            "openpyxl", "pypdf", "PIL", "datetime", "collections",
            "statistics", "requests", "urllib.request", "urllib.parse", "html",
        ],
    )


def make_prompt(question: dict[str, Any], file_path: Path | None) -> str:
    text = str(question.get("question", "")).strip()
    prompt = f"""Answer this task exactly.

Question:
{text}

Output requirements:
- When you have the answer, call final_answer(<value>) in a code block.
- Return ONLY the exact final answer, no explanation, no prefixes.
- Numbers: digits only. Dates: YYYY-MM-DD. Lists: comma-separated, sorted.
- Yes/No: exactly yes or no.
- Never include "FINAL ANSWER" or "Answer:".
- If the evidence is insufficient, output N/A.

Efficiency rules:
- For Wikipedia questions, use fetch_wikipedia first (e.g. fetch_wikipedia("Mercedes Sosa")). Do not use visit_webpage for Wikipedia.
- If a site returns 403/blocked, move on quickly.
- Never print entire web pages. Print short snippets only.
- If after 2 tool calls you still cannot find the answer, call final_answer("N/A") immediately.
"""
    if file_path:
        prompt += f"""
An attached file is available at:
{file_path.as_posix()}
Inspect it with Python (pandas/openpyxl/pypdf). Do not assume contents.
"""
    return prompt


def load_saved_answers() -> list[dict[str, str]]:
    if not ANSWERS_FILE.exists():
        return []
    try:
        payload = json.loads(ANSWERS_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        print(f"Impossible de lire {ANSWERS_FILE} : {exc}", file=sys.stderr)
        return []
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    print(f"Format inattendu pour {ANSWERS_FILE}", file=sys.stderr)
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
        json={"username": username, "agent_code": agent_code_url, "answers": answers},
        timeout=180,
    )
    print(f"Statut HTTP de soumission : {response.status_code}")
    try:
        print(json.dumps(response.json(), ensure_ascii=False, indent=2))
    except requests.JSONDecodeError:
        print(response.text)
    response.raise_for_status()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--test", action="store_true", help="1 question, sans soumettre")
    parser.add_argument("--resume", action="store_true", help="Reprend depuis answers.json (ignore N/A)")
    parser.add_argument("--fast", action="store_true", help="1 tentative, 0 délai")
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--delay", type=int, default=15)
    return parser.parse_args()


def run_with_retry(
    agent: Any,
    prompt: str,
    attempts: int = 3,
    retry_delay: int = 10,
    fallback_models: list[str] | None = None,
) -> Any:
    """Run agent; on 503, retry with backoff and optionally switch to fallback model."""
    last_error: Exception | None = None
    current_agent = agent
    fallback_idx = 0

    for attempt in range(1, attempts + 1):
        try:
            return current_agent.run(prompt)
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            err_str = str(exc)
            print(f"Tentative {attempt}/{attempts} échouée : {err_str[:200]}", file=sys.stderr)

            if is_daily_quota_error(err_str) or "TPM" in err_str or "tokens per minute" in err_str:
                # cannot fix with short retry
                break

            if attempt < attempts:
                if is_503_error(err_str):
                    wait = 20 * attempt
                    # try a fallback model if provided
                    if fallback_models and fallback_idx < len(fallback_models):
                        fb = fallback_models[fallback_idx]
                        fallback_idx += 1
                        try:
                            print(f"503 détecté — bascule sur le modèle fallback : {fb}", file=sys.stderr)
                            current_agent = build_agent(model_id=fb)
                        except Exception as fb_exc:  # noqa: BLE001
                            print(f"Fallback {fb} échoué : {fb_exc}", file=sys.stderr)
                elif "RateLimitError" in err_str or "429" in err_str:
                    wait = retry_delay * attempt
                else:
                    wait = 10 * attempt
                print(f"Nouvelle tentative dans {wait}s...", file=sys.stderr)
                time.sleep(wait)

    raise last_error  # type: ignore[misc]


def main() -> int:
    load_dotenv()
    args = parse_args()
    if args.limit is not None and args.limit < 1:
        print("--limit doit être positif", file=sys.stderr)
        return 2
    if args.attempts < 1:
        print("--attempts doit être positif", file=sys.stderr)
        return 2
    if args.delay < 0:
        print("--delay doit être positif ou nul", file=sys.stderr)
        return 2

    try:
        questions = get_questions()
    except (requests.RequestException, RuntimeError) as exc:
        print(f"Échec récupération questions : {exc}", file=sys.stderr)
        return 1

    if args.test:
        questions = questions[:1]
    elif args.limit is not None:
        questions = questions[: args.limit]

    saved = load_saved_answers() if args.resume else []
    saved_by_id = {
        str(item.get("task_id")): item
        for item in saved
        if item.get("task_id")
        and str(item.get("submitted_answer", "")).strip() not in ("", "N/A")
    }
    answers = list(saved) if args.resume else []

    try:
        agent = build_agent()
    except Exception as exc:
        print(f"Échec initialisation agent : {exc}", file=sys.stderr)
        return 1

    fallback_models = _gemini_fallback_models() if os.getenv("MODEL_PROVIDER", "").lower() == "gemini" else []

    n = len(questions)
    abort = False
    for index, question in enumerate(questions, start=1):
        task_id = str(question.get("task_id", "")).strip()
        if not task_id:
            continue
        if args.resume and task_id in saved_by_id:
            print(f"[{index}/{n}] {task_id} : repris (déjà valide)")
            continue

        if is_unsolvable_media_question(question):
            print(f"[{index}/{n}] {task_id} : SKIP (question média, 0 token)", file=sys.stderr)
            submitted_answer = "N/A"
        else:
            file_path: Path | None = None
            file_name = question.get("file_name")
            if file_name:
                try:
                    file_path = download_file(task_id, str(file_name))
                except (requests.RequestException, OSError, RuntimeError) as exc:
                    print(f"Téléchargement échoué {task_id} : {exc}", file=sys.stderr)

            prompt = make_prompt(question, file_path)
            try:
                raw_answer = run_with_retry(
                    agent, prompt,
                    attempts=1 if args.fast else args.attempts,
                    retry_delay=0 if args.fast else 10,
                    fallback_models=[] if args.fast else fallback_models,
                )
                submitted_answer = clean_answer(raw_answer)
            except Exception as exc:
                msg = str(exc)
                print(f"Échec agent {task_id} : {msg[:200]}", file=sys.stderr)
                submitted_answer = "N/A"
                if is_daily_quota_error(msg):
                    abort = True

        answers = [a for a in answers if str(a.get("task_id")) != task_id]
        answers.append({"task_id": task_id, "submitted_answer": submitted_answer})
        if not args.test:
            save_answers(answers)
        print(f"[{index}/{n}] {task_id} : {submitted_answer}")

        if abort:
            print("⚠️ Quota journalier épuisé — arrêt des questions restantes.", file=sys.stderr)
            break

        if not args.test and index < n:
            d = 0 if args.fast else args.delay
            if d:
                time.sleep(d)

    if args.test:
        print("Mode --test : soumission ignorée.")
        return 0

    username = os.getenv("HF_USERNAME", "").strip()
    agent_code_url = os.getenv("AGENT_CODE_URL", "").strip()
    if not username:
        print("HF_USERNAME manquant", file=sys.stderr)
        return 1
    if not agent_code_url or "<my-user>" in agent_code_url:
        print("AGENT_CODE_URL manquant", file=sys.stderr)
        return 1

    try:
        submit(username, agent_code_url, answers)
    except (requests.RequestException, requests.JSONDecodeError) as exc:
        print(f"Échec soumission : {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())