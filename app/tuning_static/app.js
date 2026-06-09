const form = document.querySelector("#compareForm");
const results = document.querySelector("#results");
const submitButton = document.querySelector("#submitButton");
const textInput = document.querySelector("#textInput");
const expectedResponseType = document.querySelector("#expectedResponseType");
const expectedImageTags = document.querySelector("#expectedImageTags");
const modelSelect = document.querySelector("#modelSelect");
const imageInput = document.querySelector("#imageInput");
const uploadedPreview = document.querySelector("#uploadedPreview");
const emptyUploadedPreview = document.querySelector("#emptyUploadedPreview");
const datasetTotal = document.querySelector("#datasetTotal");
const datasetBreakdown = document.querySelector("#datasetBreakdown");
const buildStatus = document.querySelector("#buildStatus");
const buildOllamaModel = document.querySelector("#buildOllamaModel");
const ollamaModelName = document.querySelector("#ollamaModelName");
const ollamaBaseModel = document.querySelector("#ollamaBaseModel");

function pill(text, className = "") {
  const span = document.createElement("span");
  span.className = `pill ${className}`.trim();
  span.textContent = text;
  return span;
}

function splitTags(value) {
  return value
    .split(",")
    .map((tag) => tag.trim())
    .filter(Boolean);
}

async function readResponse(response) {
  const text = await response.text();
  if (!text) return {};

  try {
    return JSON.parse(text);
  } catch {
    return { detail: text };
  }
}

imageInput.addEventListener("change", () => {
  const file = imageInput.files?.[0];
  if (!file) return;

  uploadedPreview.src = URL.createObjectURL(file);
  uploadedPreview.hidden = false;
  emptyUploadedPreview.hidden = true;
});

function renderDatasetStats(stats) {
  datasetTotal.textContent = `누적 학습 데이터 ${stats.total}개`;
  const responseTypes = Object.entries(stats.by_response_type)
    .map(([key, value]) => `${key} ${value}`)
    .join(" · ");
  const splits = Object.entries(stats.by_split)
    .map(([key, value]) => `${key} ${value}`)
    .join(" · ");
  datasetBreakdown.textContent = [responseTypes, splits].filter(Boolean).join(" / ")
    || "아직 저장된 검수 결과가 없습니다.";
}

async function loadTrainingExamples() {
  const response = await fetch("/api/training-examples");
  const data = await response.json();
  renderDatasetStats(data.stats);
}

async function loadModels() {
  const response = await fetch("/api/models");
  const data = await response.json();
  modelSelect.replaceChildren();

  data.models.forEach((model) => {
    const option = document.createElement("option");
    option.value = model.id;
    option.textContent = `${model.name} · ${model.status}`;
    if (model.id === "daily_oneline") {
      option.selected = true;
    }
    modelSelect.appendChild(option);
  });
}

function renderComparison(comparison) {
  const card = document.createElement("article");
  card.className = "result-card";

  const header = document.createElement("div");
  header.className = "result-header";

  const title = document.createElement("h2");
  title.textContent = "기본 모델 답변";

  const closeButton = document.createElement("button");
  closeButton.type = "button";
  closeButton.className = "close-result";
  closeButton.setAttribute("aria-label", "결과 닫기");
  closeButton.textContent = "×";
  closeButton.addEventListener("click", () => {
    card.remove();
  });

  header.append(title, closeButton);
  card.appendChild(header);

  const meta = document.createElement("div");
  meta.className = "meta";
  meta.append(
    pill(comparison.model.status),
    pill(comparison.model.provider_model),
  );
  card.appendChild(meta);

  if (comparison.error) {
    const error = document.createElement("p");
    error.className = "error";
    error.textContent = comparison.error;
    card.appendChild(error);
    return card;
  }

  const message = document.createElement("p");
  message.className = "message";
  message.textContent = comparison.result.message;
  card.appendChild(message);

  if (uploadedPreview.src) {
    const imageWrap = document.createElement("div");
    imageWrap.className = "result-image-thumb";
    const image = document.createElement("img");
    image.src = uploadedPreview.src;
    image.alt = "이번 평가에 업로드한 이미지";
    imageWrap.appendChild(image);
    card.appendChild(imageWrap);
  }

  const tags = document.createElement("div");
  tags.className = "tags";
  [
    `점수 ${comparison.metrics.score}`,
    `응답 ${comparison.result.response_type}`,
    ...comparison.result.image_tags,
    ...comparison.result.visual_mood_tags,
    ...comparison.result.emotion_tags,
  ].forEach((item) => tags.appendChild(pill(item)));
  card.appendChild(tags);

  const checks = document.createElement("div");
  checks.className = "checks";
  Object.entries(comparison.metrics.checks).forEach(([key, ok]) => {
    if (key === "length_ok") return;
    checks.appendChild(pill(`${key}: ${ok ? "OK" : "FAIL"}`, ok ? "ok" : "bad"));
  });
  card.appendChild(checks);
  appendCurationControls(card, comparison);

  return card;
}

function buildTrainingPayload(comparison, card) {
  const input = comparison.input ?? {};
  const model = comparison.model ?? {};
  const result = comparison.result ?? {};

  return {
    source_run_id: comparison.run_id ?? "",
    model_id: model.id ?? "",
    model_name: model.name ?? "",
    provider_model: model.provider_model ?? "",
    image_path: input.image_path ?? "",
    user_text: input.user_text ?? textInput.value.trim(),
    prompt_tweak: input.prompt_tweak ?? document.querySelector("#promptTweak").value.trim(),
    expected_response_type: input.expected_response_type ?? expectedResponseType.value,
    expected_image_tags: input.expected_image_tags ?? splitTags(expectedImageTags.value),
    generated_result: result,
    accepted_message: card.querySelector("[data-field='acceptedMessage']").value.trim(),
    accepted_response_type: card.querySelector("[data-field='acceptedResponseType']").value,
    accepted_image_tags: splitTags(card.querySelector("[data-field='acceptedImageTags']").value),
    accepted_visual_mood_tags: splitTags(card.querySelector("[data-field='acceptedVisualMoodTags']").value),
    accepted_emotion_tags: splitTags(card.querySelector("[data-field='acceptedEmotionTags']").value),
    rating: Number(card.querySelector("[data-field='rating']").value),
    split: card.querySelector("[data-field='split']").value,
    notes: card.querySelector("[data-field='notes']").value.trim(),
  };
}

function appendCurationControls(card, comparison) {
  const curation = document.createElement("div");
  curation.className = "curation";

  const messageLabel = document.createElement("label");
  messageLabel.textContent = "학습용 정답 한줄";
  const messageInput = document.createElement("textarea");
  messageInput.dataset.field = "acceptedMessage";
  messageInput.value = comparison.result.message;

  const grid = document.createElement("div");
  grid.className = "curation-grid";

  const responseWrap = document.createElement("div");
  const responseLabel = document.createElement("label");
  responseLabel.textContent = "정답 응답 방향";
  const responseSelect = document.createElement("select");
  responseSelect.dataset.field = "acceptedResponseType";
  ["격려", "공감", "위로", "칭찬"].forEach((value) => {
    const option = document.createElement("option");
    option.value = value;
    option.textContent = value;
    option.selected = value === comparison.result.response_type;
    responseSelect.appendChild(option);
  });
  responseWrap.append(responseLabel, responseSelect);

  const ratingWrap = document.createElement("div");
  const ratingLabel = document.createElement("label");
  ratingLabel.textContent = "점수";
  const ratingSelect = document.createElement("select");
  ratingSelect.dataset.field = "rating";
  [5, 4, 3, 2, 1].forEach((value) => {
    const option = document.createElement("option");
    option.value = String(value);
    option.textContent = `${value}점`;
    ratingSelect.appendChild(option);
  });
  ratingWrap.append(ratingLabel, ratingSelect);

  const splitWrap = document.createElement("div");
  const splitLabel = document.createElement("label");
  splitLabel.textContent = "분할";
  const splitSelect = document.createElement("select");
  splitSelect.dataset.field = "split";
  ["train", "validation", "test"].forEach((value) => {
    const option = document.createElement("option");
    option.value = value;
    option.textContent = value;
    splitSelect.appendChild(option);
  });
  splitWrap.append(splitLabel, splitSelect);

  grid.append(responseWrap, ratingWrap, splitWrap);

  const tagGrid = document.createElement("div");
  tagGrid.className = "curation-grid tags-edit-grid";

  const imageTagsWrap = document.createElement("div");
  const imageTagsLabel = document.createElement("label");
  imageTagsLabel.textContent = "정답 이미지 태그";
  const imageTagsInput = document.createElement("input");
  imageTagsInput.dataset.field = "acceptedImageTags";
  imageTagsInput.value = comparison.result.image_tags.join(", ");
  imageTagsInput.placeholder = "ex) 고양이, 구름, 버스";
  imageTagsWrap.append(imageTagsLabel, imageTagsInput);

  const moodTagsWrap = document.createElement("div");
  const moodTagsLabel = document.createElement("label");
  moodTagsLabel.textContent = "정답 분위기 태그";
  const moodTagsInput = document.createElement("input");
  moodTagsInput.dataset.field = "acceptedVisualMoodTags";
  moodTagsInput.value = comparison.result.visual_mood_tags.join(", ");
  moodTagsInput.placeholder = "ex) 밝음, 포근함";
  moodTagsWrap.append(moodTagsLabel, moodTagsInput);

  const emotionTagsWrap = document.createElement("div");
  const emotionTagsLabel = document.createElement("label");
  emotionTagsLabel.textContent = "정답 감정 태그";
  const emotionTagsInput = document.createElement("input");
  emotionTagsInput.dataset.field = "acceptedEmotionTags";
  emotionTagsInput.value = comparison.result.emotion_tags.join(", ");
  emotionTagsInput.placeholder = "ex)애정, 기쁨";
  emotionTagsWrap.append(emotionTagsLabel, emotionTagsInput);

  tagGrid.append(imageTagsWrap, moodTagsWrap, emotionTagsWrap);

  const notesLabel = document.createElement("label");
  notesLabel.textContent = "메모";
  const notesInput = document.createElement("input");
  notesInput.dataset.field = "notes";
  notesInput.placeholder = "예: 더 따뜻하게, 정답으로 적합";

  const saveButton = document.createElement("button");
  saveButton.type = "button";
  saveButton.textContent = "학습 데이터로 저장";

  const saveStatus = document.createElement("p");
  saveStatus.className = "save-status";

  saveButton.addEventListener("click", async () => {
    saveButton.disabled = true;
    saveStatus.textContent = "저장 중...";
    try {
      if (!comparison.input?.image_path) {
        throw new Error("이미지 저장 정보가 없습니다. 새로고침 후 다시 답변을 생성해주세요.");
      }
      const response = await fetch("/api/training-examples", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(buildTrainingPayload(comparison, card)),
      });
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.detail || "저장 중 문제가 생겼습니다.");
      }
      renderDatasetStats(data.stats);
      saveStatus.textContent = "저장 완료";
    } catch (error) {
      saveStatus.textContent = error.message;
    } finally {
      saveButton.disabled = false;
    }
  });

  curation.append(
    messageLabel,
    messageInput,
    grid,
    tagGrid,
    notesLabel,
    notesInput,
    saveButton,
    saveStatus,
  );
  card.appendChild(curation);
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();

  const formData = new FormData(form);
  formData.set("model_ids", JSON.stringify([modelSelect.value || "daily_oneline"]));

  submitButton.disabled = true;
  submitButton.textContent = "생성 중...";
  results.textContent = "모델 응답을 기다리고 있습니다.";

  try {
    const response = await fetch("/api/compare", {
      method: "POST",
      body: formData,
    });
    const data = await readResponse(response);
    if (!response.ok) {
      throw new Error(data.detail || "생성 중 문제가 생겼습니다.");
    }
    results.replaceChildren(...data.comparisons.map(renderComparison));
  } catch (error) {
    results.textContent = error.message;
  } finally {
    submitButton.disabled = false;
    submitButton.textContent = "답변 생성하기";
  }
});

async function handleBuildOllamaModel() {
  buildOllamaModel.disabled = true;
  buildStatus.textContent = "Ollama 튜닝 모델을 생성하고 있습니다. 잠시 걸릴 수 있습니다.";
  try {
    const response = await fetch("/api/tuned-models/ollama/build", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model_name: ollamaModelName.value.trim() || "daily-oneline-tuned:v1",
        base_model: ollamaBaseModel.value.trim() || "gemma3:4b",
        max_examples: 4,
      }),
    });
    const data = await readResponse(response);
    if (!response.ok) {
      throw new Error(data.detail || "Ollama 모델 생성 중 문제가 생겼습니다.");
    }
    const model = data.model;
    buildStatus.textContent = `Ollama 모델 생성 완료: ${model.model} · 학습 예시 ${model.used_examples}개`;
  } catch (error) {
    buildStatus.textContent = error.message;
  } finally {
    buildOllamaModel.disabled = false;
  }
}

if (buildOllamaModel) {
  buildOllamaModel.addEventListener("click", handleBuildOllamaModel);
}

loadTrainingExamples();
loadModels();
