from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import get_settings
from app.image_utils import ImageResizeError, prepare_image_for_llm
from app.llm_client import LLMError, analyze_image_and_text
from app.model_profiles import get_default_model_id, get_model_profile, load_model_ids
from app.server import run_app


app = FastAPI(title="Daily Oneline", description="이미지와 텍스트로 따뜻한 오늘의 한줄을 만드는 앱")
app.mount("/static", StaticFiles(directory="app/static"), name="static")

# Swagger docs의 model_id 선택 박스에 들어갈 모델 ID 목록입니다.
DOCS_MODEL_ID_OPTIONS = load_model_ids(include_candidates=True)
DEFAULT_MODEL_ID = get_default_model_id()


@app.get("/")
async def index() -> FileResponse:
    """정적 프론트엔드 첫 화면을 반환합니다."""

    return FileResponse("app/static/index.html")


@app.post("/api/analyze")
async def analyze(
    text: str = Form(..., min_length=1, max_length=300),
    model_id: str = Form(
        DEFAULT_MODEL_ID,
        description="사용할 모델 ID입니다. docs 화면에서 기본 모델 또는 튜닝 모델을 선택할 수 있습니다.",
        json_schema_extra={"enum": DOCS_MODEL_ID_OPTIONS},
    ),
    prompt_tweak: str = Form("", max_length=300),
    image: UploadFile = File(...),
) -> dict[str, object]:
    """이미지와 텍스트를 LLM으로 분석하고 따뜻한 오늘의 한줄을 생성합니다."""

    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="이미지 파일만 업로드할 수 있습니다.")

    image_bytes = await image.read()
    try:
        image_bytes, mime_type = prepare_image_for_llm(image_bytes, image.content_type)
    except ImageResizeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    settings = get_settings()
    profile = get_model_profile(model_id, include_candidates=True)

    try:
        result = await analyze_image_and_text(
            settings=settings,
            image_bytes=image_bytes,
            mime_type=mime_type,
            user_text=text,
            profile=profile,
            user_prompt=prompt_tweak,
        )
    except LLMError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return {
        "model": {
            "id": profile["id"],
            "name": profile["name"],
        },
        "image_tags": result["image_tags"],
        "visual_mood_tags": result["visual_mood_tags"],
        "emotion_tags": result["emotion_tags"],
        "response_type": result["response_type"],
        "message": result["message"],
    }


if __name__ == "__main__":
    run_app("app.main:app", port=8880)
