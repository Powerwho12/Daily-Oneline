# Daily Oneline | 오늘의 한줄

FastAPI와 LLM을 이용해 이미지와 짧은 텍스트를 분석하고, 한국어로 따뜻한 오늘의 한줄을 돌려주는 웹앱입니다.

## 기능

- 카메라 촬영 또는 이미지 업로드
- 큰 이미지는 서버에서 자동 리사이즈 및 압축
- 이미지 키워드 분석
- 사용자 텍스트 감정 분석
- 하나의 기본 말투와 사용자 프롬프트 취향을 반영한 격려/공감/위로/칭찬 한줄 생성
- 로컬 환경은 Ollama `gemma3:4b`, 비로컬 환경은 Google AI Studio 모델 사용

## 실행 환경

- Python `3.12`
- Docker 이미지 `python:3.12-slim`

## 로컬 실행

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app/main.py
```

브라우저에서 `http://localhost:8880`으로 접속합니다.

Ollama를 사용할 경우:

```bash
ollama pull gemma3:4b
LOCAL_LLM=true python app/main.py
```

## Docker 실행

```bash
docker compose up --build
```

사용자 앱은 `http://localhost:8880`에서 실행됩니다.
Ollama는 호스트에서 실행 중이어야 합니다.

## Google AI Studio 사용

```bash
LOCAL_LLM=false GOOGLE_API_KEY=내_API_키 python app/main.py
```

모델명은 환경변수 `GOOGLE_MODEL`로 바꿀 수 있습니다. 기본값은 `gemma-3-4b-it`입니다.

## 기본 말투 설정

[app/models.yaml](app/models.yaml)의 `daily_oneline` 프로필 하나를 기본 말투로 사용합니다.
사용자 앱에서는 모델을 고르지 않고, `내 취향 살짝 더하기` 입력으로만 말투를 조금 조절합니다.

## 튜닝 스튜디오

개발자용 튜닝 스튜디오는 별도 포트 `8881`에서 실행합니다.

```bash
python app/tuning_main.py
```

Docker로 따로 실행하려면 별도 compose 파일을 사용합니다.

```bash
docker compose -f docker-compose.studio.yml up --build
```

튜닝 스튜디오는 `http://localhost:8881`에서 확인합니다.

스튜디오에서는 답변 생성 모델을 고르고, 생성된 답변과 태그를 원하는 방향으로 수정한 뒤 `학습 데이터로 저장`합니다.
이후 `Ollama 모델 생성` 버튼으로 `daily-oneline-tuned:v1` 모델을 만들 수 있습니다.
생성할 모델명은 [app/tuned_models.yaml](app/tuned_models.yaml)의 `ollama_model` 값과 같아야 합니다.
모델에는 기본적으로 최근 우수 학습 예시 4개와 8192 토큰 컨텍스트가 적용됩니다.
설정을 변경한 뒤에는 스튜디오에서 Ollama 모델을 다시 생성해야 기존 모델에도 반영됩니다.
