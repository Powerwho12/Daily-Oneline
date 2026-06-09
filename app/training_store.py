import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4


DATA_DIR = Path(__file__).with_name("tuning_data")
IMAGE_DIR = DATA_DIR / "images"
TRAINING_EXAMPLES_PATH = DATA_DIR / "training_examples.jsonl"


def ensure_training_dirs() -> None:
    """학습 데이터와 평가 이미지를 저장할 폴더를 준비합니다."""

    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    TRAINING_EXAMPLES_PATH.parent.mkdir(parents=True, exist_ok=True)


def save_eval_image(image_bytes: bytes, content_type: str | None) -> tuple[str, str]:
    """평가에 사용한 이미지를 저장하고 run_id와 경로를 반환합니다."""

    ensure_training_dirs()
    run_id = uuid4().hex
    extension = {
        "image/jpeg": ".jpg",
        "image/png": ".png",
        "image/webp": ".webp",
        "image/gif": ".gif",
    }.get(content_type or "", ".img")
    image_path = IMAGE_DIR / f"{run_id}{extension}"
    image_path.write_bytes(image_bytes)
    return run_id, str(image_path.relative_to(DATA_DIR))


def append_training_example(example: dict[str, Any]) -> dict[str, Any]:
    """검수된 결과를 JSONL 학습 데이터로 누적합니다."""

    ensure_training_dirs()
    stored_example = {
        "id": uuid4().hex,
        "created_at": datetime.now(UTC).isoformat(),
        **example,
    }
    with TRAINING_EXAMPLES_PATH.open("a", encoding="utf-8") as file:
        file.write(json.dumps(stored_example, ensure_ascii=False) + "\n")
    return stored_example


def load_training_examples(limit: int = 50) -> list[dict[str, Any]]:
    """최근 학습 데이터를 읽어옵니다."""

    ensure_training_dirs()
    if not TRAINING_EXAMPLES_PATH.exists():
        return []

    examples = []
    with TRAINING_EXAMPLES_PATH.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                examples.append(json.loads(line))

    return list(reversed(examples))[:limit]


def get_training_stats() -> dict[str, Any]:
    """누적 학습 데이터의 간단한 통계를 계산합니다."""

    examples = load_training_examples(limit=100000)
    by_response_type: dict[str, int] = {}
    by_split: dict[str, int] = {}

    for example in examples:
        response_type = example.get("accepted_response_type") or "미지정"
        split = example.get("split") or "train"
        by_response_type[response_type] = by_response_type.get(response_type, 0) + 1
        by_split[split] = by_split.get(split, 0) + 1

    return {
        "total": len(examples),
        "by_response_type": by_response_type,
        "by_split": by_split,
        "path": str(TRAINING_EXAMPLES_PATH),
    }
