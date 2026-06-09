const form = document.querySelector("#analyzeForm");
const imageInput = document.querySelector("#imageInput");
const photoDrop = document.querySelector("#photoDrop");
const preview = document.querySelector("#preview");
const emptyPreview = document.querySelector("#emptyPreview");
const submitButton = document.querySelector("#submitButton");
const resultPanel = document.querySelector("#resultPanel");
const resultCard = document.querySelector("#resultCard");
const backButton = document.querySelector("#backButton");
const message = document.querySelector("#message");
const loader = document.querySelector("#loader");
const resultImage = document.querySelector("#resultImage");
const imageTags = document.querySelector("#imageTags");
const visualMoodTags = document.querySelector("#visualMoodTags");
const emotionTags = document.querySelector("#emotionTags");
const responseType = document.querySelector("#responseType");
const VIEW_TRANSITION_MS = 460;
let typingTimer = null;
let activeTypingText = "";

function showView(nextView, previousView) {
  nextView.hidden = false;
  previousView.classList.add("is-leaving");
  previousView.classList.remove("is-active");

  window.requestAnimationFrame(() => {
    nextView.classList.add("is-active");
  });

  window.setTimeout(() => {
    previousView.hidden = true;
    previousView.classList.remove("is-leaving");
  }, VIEW_TRANSITION_MS);
}

function renderTags(container, tags) {
  container.replaceChildren();
  tags.forEach((tag) => {
    const badge = document.createElement("span");
    badge.className = "tag";
    badge.textContent = tag;
    container.appendChild(badge);
  });
}

function stopTyping() {
  if (typingTimer) {
    window.clearTimeout(typingTimer);
    typingTimer = null;
  }
  message.classList.remove("typing-cursor");
}

function finishTyping() {
  if (!activeTypingText) return;
  stopTyping();
  message.textContent = activeTypingText;
  activeTypingText = "";
}

function typeMessage(text) {
  stopTyping();
  activeTypingText = text;
  message.textContent = "";
  message.classList.add("typing-cursor");

  const characters = Array.from(text);
  let index = 0;
  const writeNext = () => {
    message.textContent = characters.slice(0, index).join("");
    if (index >= characters.length) {
      stopTyping();
      activeTypingText = "";
      return;
    }
    index += 1;
    typingTimer = window.setTimeout(writeNext, 42);
  };

  writeNext();
}

function syncVisibilityState() {
  document.body.classList.toggle("is-backgrounded", document.hidden);
  if (document.hidden) {
    finishTyping();
  }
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

function hideLoaderSmoothly() {
  loader.classList.add("leaving");
  window.setTimeout(() => {
    loader.hidden = true;
    loader.classList.remove("leaving");
  }, 240);
}

function openImagePicker() {
  imageInput.click();
}

function resetResult() {
  stopTyping();
  activeTypingText = "";
  resultCard.classList.remove("is-loading", "has-result");
  resultCard.classList.add("idle");
  loader.hidden = true;
  resultImage.hidden = true;
  backButton.hidden = true;
  backButton.classList.remove("is-visible");
  message.textContent = "";
  renderTags(imageTags, []);
  renderTags(visualMoodTags, []);
  renderTags(emotionTags, []);
  renderTags(responseType, []);
}

photoDrop.addEventListener("click", openImagePicker);
photoDrop.addEventListener("keydown", (event) => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    openImagePicker();
  }
});

imageInput.addEventListener("change", () => {
  const file = imageInput.files?.[0];
  if (!file) return;

  preview.src = URL.createObjectURL(file);
  preview.hidden = false;
  emptyPreview.hidden = true;
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();

  submitButton.disabled = true;
  submitButton.textContent = "한줄을 쓰는 중...";
  showView(resultPanel, form);
  resultCard.classList.remove("idle", "has-result");
  resultCard.classList.add("is-loading");
  loader.classList.remove("leaving");
  loader.hidden = false;
  backButton.hidden = true;
  backButton.classList.remove("is-visible");
  resultImage.hidden = true;
  message.textContent = "";
  renderTags(imageTags, []);
  renderTags(visualMoodTags, []);
  renderTags(emotionTags, []);
  renderTags(responseType, []);

  try {
    const formData = new FormData(form);
    const response = await fetch("/api/analyze", {
      method: "POST",
      body: formData,
    });

    const data = await readResponse(response);
    if (!response.ok) {
      throw new Error(data.detail || "분석 중 문제가 생겼습니다.");
    }

    hideLoaderSmoothly();
    typeMessage(data.message);
    if (preview.src) {
      resultImage.src = preview.src;
      resultImage.hidden = false;
    }
    renderTags(imageTags, data.image_tags);
    renderTags(visualMoodTags, data.visual_mood_tags ?? []);
    renderTags(emotionTags, data.emotion_tags);
    renderTags(responseType, data.response_type ? [data.response_type] : []);
    resultCard.classList.remove("is-loading", "idle");
    resultCard.classList.add("has-result");
    backButton.hidden = false;
    window.requestAnimationFrame(() => {
      backButton.classList.add("is-visible");
    });
  } catch (error) {
    resultCard.classList.remove("is-loading", "has-result");
    resultCard.classList.add("idle");
    message.textContent = error.message;
    hideLoaderSmoothly();
    backButton.hidden = false;
    window.requestAnimationFrame(() => {
      backButton.classList.add("is-visible");
    });
  } finally {
    submitButton.disabled = false;
    submitButton.textContent = "오늘의 한줄 받기";
  }
});

backButton.addEventListener("click", () => {
  resetResult();
  showView(form, resultPanel);
});

document.addEventListener("visibilitychange", syncVisibilityState);
syncVisibilityState();
