import json
from pathlib import Path
from typing import Any

import httpx

from app.config import Settings
from training.scripts.build_datasets import SOURCE_PATH, SYSTEM_PROMPT, read_jsonl


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELFILE_DIR = PROJECT_ROOT / "training" / "output"


class OllamaModelBuildError(RuntimeError):
    """Ollama 모델 생성 실패를 화면에 보여주기 위한 예외입니다."""


def _quote_modelfile_text(value: str) -> str:
    """Modelfile의 triple quote 문자열이 깨지지 않게 정리합니다."""

    return value.replace('"""', '\\"\\"\\"').strip()


def _example_user_prompt(example: dict[str, Any]) -> str:
    """누적 학습 데이터를 Ollama MESSAGE 예시 입력으로 압축합니다."""

    generated = example.get("generated_result", {})
    image_tags = example.get("accepted_image_tags") or generated.get("image_tags", [])
    mood_tags = example.get("accepted_visual_mood_tags") or generated.get("visual_mood_tags", [])
    emotion_tags = example.get("accepted_emotion_tags") or generated.get("emotion_tags", [])

    return "\n".join(
        [
            f"사용자 텍스트: {example.get('user_text', '')}",
            f"말투 취향: {example.get('prompt_tweak') or '없음'}",
            f"이미지 태그: {', '.join(image_tags)}",
            f"분위기 태그: {', '.join(mood_tags)}",
            f"감정 태그: {', '.join(emotion_tags)}",
            f"응답 방향: {example.get('accepted_response_type', '')}",
            "위 정보를 바탕으로 JSON만 출력해.",
        ]
    )


def _example_assistant_answer(example: dict[str, Any]) -> str:
    """검수된 정답을 Ollama MESSAGE 예시 출력으로 만듭니다."""

    answer = {
        "image_tags": example.get("accepted_image_tags", []),
        "visual_mood_tags": example.get("accepted_visual_mood_tags", []),
        "emotion_tags": example.get("accepted_emotion_tags", []),
        "response_type": example.get("accepted_response_type", ""),
        "message": example.get("accepted_message", ""),
    }
    return json.dumps(answer, ensure_ascii=False)


def _build_system_prompt() -> str:
    """학습 예시를 중복하지 않는 간결한 시스템 프롬프트를 만듭니다."""

    return "\n".join(
        [
            SYSTEM_PROMPT,
            "응답은 검수된 예시들의 말투와 태그 선택 방식을 우선 따라.",
            "반드시 JSON만 출력해.",
        ]
    )


def _build_create_messages(examples: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Ollama create API가 지원하는 경우 사용할 대화 예시를 만듭니다."""

    messages: list[dict[str, str]] = []
    for example in examples:
        messages.extend(
            [
                {"role": "user", "content": _example_user_prompt(example)},
                {"role": "assistant", "content": _example_assistant_answer(example)},
            ]
        )
    return messages


def _ollama_response_json(response: httpx.Response) -> dict[str, Any]:
    """Ollama 응답을 JSON으로 읽고, 비어 있으면 빈 객체로 둡니다."""

    if not response.text.strip():
        return {}
    try:
        return response.json()
    except json.JSONDecodeError:
        return {"raw": response.text}


def _ollama_model_names(tags_response: dict[str, Any]) -> set[str]:
    """Ollama tags 응답에서 모델 이름 후보를 모두 모읍니다."""

    names = set()
    for model in tags_response.get("models", []):
        for key in ("name", "model"):
            value = model.get(key)
            if value:
                names.add(value)
    return names


async def _verify_ollama_model(client: httpx.AsyncClient, settings: Settings, model_name: str) -> dict[str, Any]:
    """모델 생성 직후 Ollama에 실제 등록됐는지 확인합니다."""

    tags_response = await client.get(f"{settings.ollama_base_url}/api/tags")
    tags_json = _ollama_response_json(tags_response)
    names = _ollama_model_names(tags_json)

    show_response = await client.post(
        f"{settings.ollama_base_url}/api/show",
        json={"model": model_name},
    )
    show_json = _ollama_response_json(show_response)

    exists = model_name in names or show_response.status_code < 400
    return {
        "exists": exists,
        "tags_status": tags_response.status_code,
        "show_status": show_response.status_code,
        "model_names": sorted(names),
        "show": show_json,
    }


def _select_training_examples(max_examples: int) -> list[dict[str, Any]]:
    """Ollama 모델 생성에 넣을 학습 예시를 고릅니다."""

    examples = [
        example
        for example in read_jsonl(SOURCE_PATH)
        if example.get("split", "train") == "train" and example.get("accepted_message")
    ]
    examples.sort(key=lambda item: (int(item.get("rating", 5)), item.get("created_at", "")))
    return examples[-max_examples:]


def build_ollama_modelfile(
    model_name: str,
    base_model: str,
    max_examples: int = 4,
    num_ctx: int = 8192,
) -> tuple[Path, int]:
    """누적 학습 예시를 반영한 Ollama Modelfile을 생성합니다."""

    examples = _select_training_examples(max_examples=max_examples)
    if not examples:
        raise OllamaModelBuildError("학습 데이터가 없습니다. 먼저 답변을 생성하고 학습 데이터로 저장해주세요.")

    lines = [
        f"FROM {base_model}",
        "",
        "PARAMETER temperature 0.55",
        "PARAMETER top_p 0.9",
        f"PARAMETER num_ctx {num_ctx}",
        "",
        'SYSTEM """',
        _quote_modelfile_text(_build_system_prompt()),
        '"""',
        "",
    ]

    for example in examples:
        lines.extend(
            [
                'MESSAGE user """',
                _quote_modelfile_text(_example_user_prompt(example)),
                '"""',
                'MESSAGE assistant """',
                _quote_modelfile_text(_example_assistant_answer(example)),
                '"""',
                "",
            ]
        )

    MODELFILE_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = model_name.replace(":", "-").replace("/", "-")
    modelfile_path = MODELFILE_DIR / f"Modelfile.{safe_name}"
    modelfile_path.write_text("\n".join(lines), encoding="utf-8")
    return modelfile_path, len(examples)


async def create_ollama_model(
    settings: Settings,
    model_name: str,
    base_model: str,
    max_examples: int = 4,
) -> dict[str, Any]:
    """Ollama API로 Daily Oneline 튜닝 모델을 생성합니다."""

    modelfile_path, used_examples = build_ollama_modelfile(
        model_name=model_name,
        base_model=base_model,
        max_examples=max_examples,
        num_ctx=settings.ollama_num_ctx,
    )
    examples = _select_training_examples(max_examples=max_examples)

    payload = {
        "model": model_name,
        "from": base_model,
        "system": _build_system_prompt(),
        "parameters": {
            "temperature": 0.55,
            "top_p": 0.9,
            "num_ctx": settings.ollama_num_ctx,
        },
        "messages": _build_create_messages(examples),
        "stream": False,
    }

    async with httpx.AsyncClient(timeout=300) as client:
        response = await client.post(f"{settings.ollama_base_url}/api/create", json=payload)

        create_json = _ollama_response_json(response)
        if response.status_code >= 400:
            raise OllamaModelBuildError(f"Ollama 모델 생성 실패: {response.text}")

        verification = await _verify_ollama_model(client, settings, model_name)

    if not verification["exists"]:
        model_names = ", ".join(verification["model_names"]) or "없음"
        raise OllamaModelBuildError(
            "Ollama 생성 요청은 끝났지만 모델 등록을 확인하지 못했습니다. "
            f"현재 Ollama 모델 목록: {model_names}"
        )

    return {
        "model": model_name,
        "base_model": base_model,
        "used_examples": used_examples,
        "modelfile_path": str(modelfile_path),
        "ollama_response": create_json,
        "verification": verification,
    }
