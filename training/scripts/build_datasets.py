import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE_PATH = PROJECT_ROOT / "app" / "tuning_data" / "training_examples.jsonl"
OUTPUT_DIR = PROJECT_ROOT / "training" / "output"

SYSTEM_PROMPT = """너는 Daily Oneline의 한국어 모델이야.
이미지를 객관적으로 분석하고, 사용자 텍스트의 의도를 먼저 판단해.
사용자가 감정을 표출하면 그 감정에 공감하고, 좋아하는 것을 보여주면 칭찬하고, 힘듦을 말하면 위로하고, 도전이나 불안을 말하면 격려해.
모든 최종 답변은 존댓말로 작성해.
최종 message는 자연스러운 한국어 한 문장으로 6~7어절만 사용해."""


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """JSONL 파일을 읽습니다. 파일이 없으면 빈 목록을 반환합니다."""

    if not path.exists():
        return []

    examples = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                examples.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number} JSON 파싱 실패") from exc
    return examples


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """JSONL 파일을 저장합니다."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def absolute_image_path(example: dict[str, Any]) -> str:
    """학습 도구에서 바로 읽을 수 있도록 이미지 절대 경로를 만듭니다."""

    image_path = example.get("image_path", "")
    if not image_path:
        return ""
    return str(PROJECT_ROOT / "app" / "tuning_data" / image_path)


def accepted_result(example: dict[str, Any]) -> dict[str, Any]:
    """사람이 검수한 값을 assistant 정답 JSON으로 정리합니다."""

    return {
        "image_tags": example.get("accepted_image_tags", []),
        "visual_mood_tags": example.get("accepted_visual_mood_tags", []),
        "emotion_tags": example.get("accepted_emotion_tags", []),
        "response_type": example.get("accepted_response_type", ""),
        "message": example.get("accepted_message", ""),
    }


def build_multimodal_row(example: dict[str, Any]) -> dict[str, Any]:
    """이미지와 텍스트를 함께 사용하는 멀티모달 SFT 포맷을 만듭니다."""

    image = absolute_image_path(example)
    user_text = example.get("user_text", "")
    prompt_tweak = example.get("prompt_tweak", "")
    user_content = [
        {"type": "image", "image": image},
        {
            "type": "text",
            "text": (
                f"사용자 텍스트: {user_text}\n"
                f"말투 취향: {prompt_tweak or '없음'}\n"
                "이미지와 텍스트를 분석하고 JSON으로 답해."
            ),
        },
    ]

    return {
        "id": example.get("id", ""),
        "image": image,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
            {
                "role": "assistant",
                "content": json.dumps(accepted_result(example), ensure_ascii=False),
            },
        ],
        "metadata": {
            "response_type": example.get("accepted_response_type", ""),
            "rating": example.get("rating", 5),
            "split": example.get("split", "train"),
            "source_run_id": example.get("source_run_id", ""),
            "model_id": example.get("model_id", ""),
            "notes": example.get("notes", ""),
        },
    }


def build_google_text_row(example: dict[str, Any]) -> dict[str, str]:
    """이미지 분석 결과를 텍스트로 압축한 Google 텍스트 튜닝 포맷을 만듭니다."""

    generated = example.get("generated_result", {})
    image_tags = example.get("accepted_image_tags") or generated.get("image_tags", [])
    mood_tags = example.get("accepted_visual_mood_tags") or generated.get("visual_mood_tags", [])
    emotion_tags = example.get("accepted_emotion_tags") or generated.get("emotion_tags", [])
    input_text = "\n".join(
        [
            f"사용자 텍스트: {example.get('user_text', '')}",
            f"이미지 태그: {', '.join(image_tags)}",
            f"분위기 태그: {', '.join(mood_tags)}",
            f"감정 태그: {', '.join(emotion_tags)}",
            f"응답 유형: {example.get('accepted_response_type', '')}",
            "조건: 자연스러운 한국어 한 문장, 6~7어절",
        ]
    )
    return {
        "input_text": input_text,
        "output_text": example.get("accepted_message", ""),
    }


def build_ollama_chat_row(example: dict[str, Any]) -> dict[str, Any]:
    """외부 SFT 도구에서 쓰기 쉬운 채팅 JSONL 포맷을 만듭니다."""

    generated = example.get("generated_result", {})
    image_tags = example.get("accepted_image_tags") or generated.get("image_tags", [])
    mood_tags = example.get("accepted_visual_mood_tags") or generated.get("visual_mood_tags", [])
    emotion_tags = example.get("accepted_emotion_tags") or generated.get("emotion_tags", [])
    user_prompt = "\n".join(
        [
            f"사용자 텍스트: {example.get('user_text', '')}",
            f"이미지 태그: {', '.join(image_tags)}",
            f"분위기 태그: {', '.join(mood_tags)}",
            f"감정 태그: {', '.join(emotion_tags)}",
            f"응답 유형: {example.get('accepted_response_type', '')}",
        ]
    )
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": example.get("accepted_message", "")},
        ],
        "metadata": {
            "id": example.get("id", ""),
            "rating": example.get("rating", 5),
            "split": example.get("split", "train"),
        },
    }


def split_examples(examples: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """저장 시 선택한 split 값을 기준으로 데이터를 나눕니다."""

    splits = {"train": [], "validation": [], "test": []}
    for example in examples:
        split = example.get("split", "train")
        if split not in splits:
            split = "train"
        splits[split].append(example)
    return splits


def build_datasets() -> dict[str, Any]:
    """누적 검수 데이터를 학습 포맷 파일들로 변환합니다."""

    examples = read_jsonl(SOURCE_PATH)
    splits = split_examples(examples)

    for split, rows in splits.items():
        write_jsonl(
            OUTPUT_DIR / f"multimodal_{split}.jsonl",
            [build_multimodal_row(example) for example in rows],
        )

    train_examples = splits["train"]
    write_jsonl(
        OUTPUT_DIR / "google_text_train.jsonl",
        [build_google_text_row(example) for example in train_examples],
    )
    write_jsonl(
        OUTPUT_DIR / "ollama_chat_train.jsonl",
        [build_ollama_chat_row(example) for example in train_examples],
    )

    summary = {
        "source": str(SOURCE_PATH),
        "output": str(OUTPUT_DIR),
        "total": len(examples),
        "train": len(splits["train"]),
        "validation": len(splits["validation"]),
        "test": len(splits["test"]),
    }
    (OUTPUT_DIR / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    summary = build_datasets()
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
