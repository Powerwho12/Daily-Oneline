import base64
import json
import random
from typing import Any

import httpx
from google import genai
from google.genai import types

from app.config import Settings


class LLMError(RuntimeError):
    """LLM 호출 실패를 사용자가 이해하기 쉬운 API 오류로 바꾸기 위한 예외입니다."""


MESSAGE_VARIATIONS = [
    "짧은 맞장구처럼 산뜻하게",
    "조용히 곁에서 말하듯 차분하게",
    "작게 미소 짓게 하는 말투로",
    "담백하지만 따뜻한 문장으로",
    "사진 속 대상에 조금 더 기대어",
    "사용자의 말에 먼저 반응하며",
    "너무 감상적이지 않게 자연스럽게",
    "친근하지만 존중이 느껴지게",
]


def build_prompt(user_text: str, profile: dict[str, str], user_prompt: str | None) -> str:
    """이미지와 텍스트를 함께 보고 필요한 JSON만 출력하도록 지시합니다."""

    custom_style = user_prompt.strip() if user_prompt else "추가 취향 없음"
    variation_hint = random.SystemRandom().choice(MESSAGE_VARIATIONS)
    return f"""
이미지와 사용자 글을 분석해 한국어 한줄을 작성해.

규칙:
- image_tags: 실제로 보이는 대상·장소·사물 3~6개. 감정·분위기는 제외해.
- 강아지나 바다가 보이면 각각 "강아지", "바다"를 반드시 포함해.
- visual_mood_tags: 고요, 밝음 같은 이미지 분위기 0~3개.
- emotion_tags: 글에서 드러난 감정 2~4개. 사진만 보고 슬픔이나 외로움을 추측하지 마.
- response_type: "격려", "공감", "위로", "칭찬" 중 하나.
- 동의를 구하면 공감, 자랑·귀여움·성취는 칭찬, 힘듦·슬픔은 위로, 도전·불안은 격려해.
- 사용자가 말하지 않은 고생, 상처, 힘든 일을 지어내지 마.
- message: 존댓말 한 문장, 6~7어절. 설명이나 명언처럼 쓰지 마.
- 같은 입력에도 단어와 초점을 자연스럽게 바꿔.

기본 말투:
{profile["system_prompt"]}

변주: {variation_hint}
사용자 글: {user_text}
추가 취향: {custom_style}

설명과 코드블록 없이 아래 키를 가진 JSON만 출력해.
{{
  "image_tags": [],
  "visual_mood_tags": [],
  "emotion_tags": [],
  "response_type": "",
  "message": ""
}}
""".strip()


def parse_llm_json(raw_text: str) -> dict[str, Any]:
    """모델이 앞뒤 설명을 붙여도 JSON 부분만 최대한 안전하게 추출합니다."""

    text = raw_text.strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or start >= end:
        raise LLMError("LLM 응답에서 JSON을 찾지 못했습니다.")

    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise LLMError("LLM 응답 JSON을 해석하지 못했습니다.") from exc

    return {
        "image_tags": data.get("image_tags", [])[:6],
        "visual_mood_tags": data.get("visual_mood_tags", [])[:3],
        "emotion_tags": data.get("emotion_tags", [])[:4],
        "response_type": str(data.get("response_type", "")).strip(),
        "message": str(data.get("message", "")).strip(),
    }


async def analyze_with_ollama(
    settings: Settings,
    image_bytes: bytes,
    user_text: str,
    profile: dict[str, str],
    user_prompt: str | None,
) -> dict[str, Any]:
    """Ollama의 vision 입력 형식으로 로컬 Gemma 모델을 호출합니다."""

    prompt = build_prompt(user_text, profile, user_prompt)
    encoded_image = base64.b64encode(image_bytes).decode("utf-8")
    payload = {
        "model": profile.get("ollama_model") or settings.ollama_model,
        "prompt": prompt,
        "images": [encoded_image],
        "stream": False,
        "format": "json",
        "options": {
            "temperature": 0.8,
            "top_p": 0.9,
            "top_k": 40,
            "num_ctx": settings.ollama_num_ctx,
        },
    }

    async with httpx.AsyncClient(timeout=90) as client:
        response = await client.post(f"{settings.ollama_base_url}/api/generate", json=payload)

    if response.status_code >= 400:
        raise LLMError(f"Ollama 호출 실패: {response.text}")

    raw = response.json().get("response", "")
    return parse_llm_json(raw)


async def analyze_with_google(
    settings: Settings,
    image_bytes: bytes,
    mime_type: str,
    user_text: str,
    profile: dict[str, str],
    user_prompt: str | None,
) -> dict[str, Any]:
    """Google AI Studio의 Gemma 모델을 호출합니다."""

    if not settings.google_api_key:
        raise LLMError("GOOGLE_API_KEY가 설정되지 않았습니다.")

    prompt = build_prompt(user_text, profile, user_prompt)
    client = genai.Client(api_key=settings.google_api_key)

    response = await client.aio.models.generate_content(
        model=profile.get("google_model") or settings.google_model,
        contents=[
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
            prompt,
        ],
        config=types.GenerateContentConfig(
            temperature=0.8,
            top_p=0.9,
            response_mime_type="application/json",
        ),
    )

    return parse_llm_json(response.text or "")


async def analyze_image_and_text(
    settings: Settings,
    image_bytes: bytes,
    mime_type: str,
    user_text: str,
    profile: dict[str, str],
    user_prompt: str | None,
) -> dict[str, Any]:
    """실행 환경에 맞는 LLM 제공자를 선택합니다."""

    if settings.local_llm:
        return await analyze_with_ollama(settings, image_bytes, user_text, profile, user_prompt)

    return await analyze_with_google(settings, image_bytes, mime_type, user_text, profile, user_prompt)
