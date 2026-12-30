
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import ollama
from pydantic import BaseModel, ValidationError

MODEL = "llama3.2"
BASE_DIR = Path(__file__).parent


class JobAd(BaseModel):
    title: str
    company: str
    level: Literal["junior", "mid", "senior", "unknown"]
    remote: Literal["remote", "hybrid", "on-site", "unknown"]
    must_have: list[str]
    nice_to_have: list[str]
    salary: str | None
    deadline: str | None


@dataclass
class ExtractionError:
    reason: str


EXTRACT_PROMPT = "Extract the facts from the job ad as JSON."


def extract_job(text: str) -> JobAd | ExtractionError:
    messages = [
        {"role": "system", "content": EXTRACT_PROMPT},
        {"role": "user", "content": text}
        ]
    error = ""
    for _attempt in range(2):
        response = ollama.chat(
            model=MODEL,
            messages=messages,
            format=JobAd.model_json_schema(),
            options={"temperature": 0}
            )
        reply = response.message.content or ""
        try:
            return JobAd.model_validate_json(reply)
        except ValidationError as e:
            error = str(e)
            messages += [
                {"role": "assistant", "content": reply},
                {"role": "user", "content": f"Invalid JSON, fix it:\n{error}"}
                ]
    return ExtractionError(error)


if __name__ == "__main__":
    for path in sorted((BASE_DIR / "job_ads").glob("*.txt")):
        job = extract_job(path.read_text(encoding="utf-8"))
        print(f"--- {path.name} ---")
        print(job)
