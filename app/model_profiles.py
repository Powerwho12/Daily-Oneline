from pathlib import Path
from typing import Any

import yaml


MODELS_PATH = Path(__file__).with_name("models.yaml")
TUNED_MODELS_PATH = Path(__file__).with_name("tuned_models.yaml")


def load_model_profiles() -> list[dict[str, Any]]:
    """개발자가 정의한 말투 모델 버전을 읽어옵니다."""

    with MODELS_PATH.open("r", encoding="utf-8") as file:
        data: dict[str, Any] = yaml.safe_load(file) or {}

    return data.get("models", [])


def load_tuned_model_profiles(include_candidates: bool = False) -> list[dict[str, Any]]:
    """파인튜닝된 모델 후보를 읽어옵니다."""

    if not TUNED_MODELS_PATH.exists():
        return []

    with TUNED_MODELS_PATH.open("r", encoding="utf-8") as file:
        data: dict[str, Any] = yaml.safe_load(file) or {}

    models = data.get("tuned_models", [])
    if include_candidates:
        return models

    return [model for model in models if model.get("status") == "ready"]


def load_model_ids(include_candidates: bool = False) -> list[str]:
    """docs 입력 선택지로 쓸 모델 ID 목록을 반환합니다."""

    profiles = load_model_profiles() + load_tuned_model_profiles(
        include_candidates=include_candidates
    )
    return [str(model["id"]) for model in profiles]


def get_default_model_id() -> str:
    """운영 기본 모델 ID를 반환합니다. 준비된 튜닝 모델이 있으면 우선 사용합니다."""

    tuned_profiles = load_tuned_model_profiles()
    if tuned_profiles:
        return str(tuned_profiles[0]["id"])

    base_profiles = load_model_profiles()
    if base_profiles:
        return str(base_profiles[0]["id"])

    return "daily_oneline"


def get_model_profile(profile_id: str, include_candidates: bool = False) -> dict[str, Any]:
    """요청받은 모델 버전을 찾고, 없으면 첫 번째 버전을 사용합니다."""

    profiles = load_model_profiles() + load_tuned_model_profiles(
        include_candidates=include_candidates
    )
    for profile in profiles:
        if profile["id"] == profile_id:
            return profile
    return profiles[0]
