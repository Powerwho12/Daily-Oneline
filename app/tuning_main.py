import json
from pathlib import Path
import sys
from typing import Any

from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import get_settings
from app.image_utils import ImageResizeError, prepare_image_for_llm
from app.llm_client import LLMError, analyze_image_and_text
from app.model_profiles import load_model_profiles, load_tuned_model_profiles
from app.ollama_model_builder import OllamaModelBuildError, create_ollama_model
from app.server import run_app
from app.training_store import (
    append_training_example,
    get_training_stats,
    load_training_examples,
    save_eval_image,
)
from training.scripts.build_datasets import build_datasets


app = FastAPI(title="Daily Oneline Tuning Studio", description="파인튜닝 후보 모델 성능 확인 도구")
app.mount("/studio-static", StaticFiles(directory="app/tuning_static"), name="studio-static")


class TrainingExampleIn(BaseModel):
    """스튜디오에서 검수 후 저장하는 학습 데이터입니다."""

    source_run_id: str
    model_id: str
    model_name: str
    provider_model: str
    image_path: str
    user_text: str
    prompt_tweak: str = ""
    expected_response_type: str = ""
    expected_image_tags: list[str] = Field(default_factory=list)
    generated_result: dict[str, Any]
    accepted_message: str
    accepted_response_type: str
    accepted_image_tags: list[str] = Field(default_factory=list)
    accepted_visual_mood_tags: list[str] = Field(default_factory=list)
    accepted_emotion_tags: list[str] = Field(default_factory=list)
    rating: int = Field(default=5, ge=1, le=5)
    split: str = "train"
    notes: str = ""


class OllamaModelBuildIn(BaseModel):
    """스튜디오에서 생성할 Ollama 튜닝 모델 설정입니다."""

    model_name: str = "daily-oneline-tuned:v1"
    base_model: str = "gemma3:4b"
    max_examples: int = Field(default=4, ge=1, le=12)


@app.get("/")
async def index() -> FileResponse:
    """개발자용 성능 확인 화면을 반환합니다."""

    return FileResponse("app/tuning_static/index.html")


@app.get("/api/models")
async def list_models() -> dict[str, list[dict[str, str]]]:
    """기본 모델과 파인튜닝 후보 모델 정보를 보여줍니다."""

    base_models = [
        {
            "id": model["id"],
            "name": model["name"],
            "description": model["description"],
            "status": "prompt",
            "provider": "default",
        }
        for model in load_model_profiles()
    ]
    tuned_models = [
        {
            "id": model["id"],
            "name": model["name"],
            "description": model["description"],
            "status": model.get("status", "candidate"),
            "provider": model.get("provider", "ollama"),
            "ollama_model": model.get("ollama_model", ""),
            "google_model": model.get("google_model", ""),
        }
        for model in load_tuned_model_profiles(include_candidates=True)
    ]
    return {"models": base_models + tuned_models}


def find_profile(model_id: str) -> dict[str, str]:
    """평가할 모델 프로필을 찾습니다."""

    profiles = load_model_profiles() + load_tuned_model_profiles(include_candidates=True)
    for profile in profiles:
        if profile["id"] == model_id:
            return profile
    raise HTTPException(status_code=404, detail=f"모델을 찾지 못했습니다: {model_id}")


def score_result(
    result: dict[str, Any],
    expected_response_type: str | None,
    expected_image_tags: list[str],
) -> dict[str, Any]:
    """자동으로 볼 수 있는 최소 성능 지표를 계산합니다."""

    message = result.get("message", "")
    image_tags = set(result.get("image_tags", []))
    expected_tags = set(expected_image_tags)
    word_count = len(message.split())
    matched_tags = sorted(image_tags & expected_tags)

    checks = {
        "length_ok": 6 <= word_count <= 7,
        "response_type_ok": not expected_response_type
        or result.get("response_type") == expected_response_type,
        "image_tag_ok": not expected_tags or bool(matched_tags),
    }
    score = round(sum(checks.values()) / len(checks) * 100)

    return {
        "score": score,
        "word_count": word_count,
        "matched_image_tags": matched_tags,
        "checks": checks,
    }


@app.get("/api/training-examples")
async def list_training_examples() -> dict[str, Any]:
    """누적된 학습 데이터와 통계를 보여줍니다."""

    return {
        "stats": get_training_stats(),
        "examples": load_training_examples(limit=30),
    }


@app.post("/api/training-examples")
async def create_training_example(example: TrainingExampleIn) -> dict[str, Any]:
    """검수된 모델 응답을 학습 데이터로 저장합니다."""

    stored = append_training_example(example.model_dump())
    return {
        "example": stored,
        "stats": get_training_stats(),
    }


@app.post("/api/tuned-models/ollama/build")
async def build_ollama_tuned_model(payload: OllamaModelBuildIn) -> dict[str, Any]:
    """누적 학습 데이터로 Ollama에서 선택 가능한 튜닝 모델을 생성합니다."""

    settings = get_settings()
    try:
        summary = build_datasets()
        result = await create_ollama_model(
            settings=settings,
            model_name=payload.model_name,
            base_model=payload.base_model,
            max_examples=payload.max_examples,
        )
    except OllamaModelBuildError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return {
        "summary": summary,
        "model": result,
        "usage": {
            "tuned_models_yaml": "app/tuned_models.yaml의 ollama_model 값과 같은 이름이어야 합니다.",
            "analyze_model_id": "daily_oneline_tuned",
        },
    }


@app.post("/api/compare")
async def compare_models(
    text: str = Form(..., min_length=1, max_length=300),
    model_ids: str = Form(...),
    expected_response_type: str = Form(""),
    expected_image_tags: str = Form(""),
    prompt_tweak: str = Form("", max_length=300),
    image: UploadFile = File(...),
) -> dict[str, Any]:
    """입력 이미지와 텍스트로 기본 모델 답변을 생성합니다."""

    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="이미지 파일만 업로드할 수 있습니다.")

    try:
        selected_model_ids = json.loads(model_ids)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail="model_ids는 JSON 배열이어야 합니다.") from exc

    if not selected_model_ids:
        raise HTTPException(status_code=400, detail="실행할 모델을 찾지 못했습니다.")

    expected_tags = [tag.strip() for tag in expected_image_tags.split(",") if tag.strip()]
    image_bytes = await image.read()
    try:
        image_bytes, mime_type = prepare_image_for_llm(image_bytes, image.content_type)
    except ImageResizeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    run_id, image_path = save_eval_image(image_bytes, mime_type)
    settings = get_settings()
    comparisons = []

    for model_id in selected_model_ids:
        profile = find_profile(model_id)
        try:
            result = await analyze_image_and_text(
                settings=settings,
                image_bytes=image_bytes,
                mime_type=mime_type,
                user_text=text,
                profile=profile,
                user_prompt=prompt_tweak,
            )
            comparisons.append(
                {
                    "run_id": run_id,
                    "input": {
                        "image_path": image_path,
                        "user_text": text,
                        "prompt_tweak": prompt_tweak,
                        "expected_response_type": expected_response_type,
                        "expected_image_tags": expected_tags,
                    },
                    "model": {
                        "id": profile["id"],
                        "name": profile["name"],
                        "status": profile.get("status", "prompt"),
                        "provider_model": profile.get("ollama_model")
                        or profile.get("google_model")
                        or settings.ollama_model,
                    },
                    "result": result,
                    "metrics": score_result(result, expected_response_type or None, expected_tags),
                    "error": "",
                }
            )
        except LLMError as exc:
            comparisons.append(
                {
                    "run_id": run_id,
                    "input": {
                        "image_path": image_path,
                        "user_text": text,
                        "prompt_tweak": prompt_tweak,
                        "expected_response_type": expected_response_type,
                        "expected_image_tags": expected_tags,
                    },
                    "model": {
                        "id": profile["id"],
                        "name": profile["name"],
                        "status": profile.get("status", "prompt"),
                        "provider_model": profile.get("ollama_model")
                        or profile.get("google_model")
                        or settings.ollama_model,
                    },
                    "result": {},
                    "metrics": {},
                    "error": str(exc),
                }
            )

    return {"comparisons": comparisons}


if __name__ == "__main__":
    run_app("app.tuning_main:app", port=8881)
