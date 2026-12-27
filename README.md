# GAIA subset agent

A local smolagents `CodeAgent` runner for the Hugging Face Agents Course scoring API. It does not use Gradio or Hugging Face Spaces.

## Install

Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
# source .venv/bin/activate

python -m pip install -r requirements.txt
copy .env.example .env        # Windows
# cp .env.example .env        # macOS/Linux
```

Set `GEMINI_API_KEY` for the primary Gemini model, or set `HF_TOKEN` for the Inference API fallback. `HF_USERNAME` and `AGENT_CODE_URL` are required for submission.

## Public repository setup

1. Create a public GitHub repository.
2. Push this project (including `run_and_submit.py`, `requirements.txt`, and `README.md`) to that repository.
3. Copy its HTTPS URL, for example `https://github.com/your-user/gaia-agent`, into `AGENT_CODE_URL` in `.env`.

The repository URL must be public and should point to the code used for submissions.

## Run

Run one question first:

```bash
python run_and_submit.py --test
```

Then run normally:

```bash
python run_and_submit.py
```

Useful options:

- `--limit N`: process at most N questions.
- `--resume`: skip task IDs already present in `answers.json`.

Progress is written to `answers.json` after each answer. Submission status and returned score JSON are printed by the script.

## Score and certificate

Compare the returned score with the 30% threshold. Depending on the scoring response, the score may be a fraction or a percentage; 30% or 0.30 is the passing target. Keep in mind that exact-match grading applies after stripping and lowercasing.

After meeting the course requirements, open the course `Claim Your Certificate` page and follow the instructions shown there. Certificate availability and identity verification are controlled by the course.
