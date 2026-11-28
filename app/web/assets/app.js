(() => {
  "use strict";
  const input = document.getElementById("englishInput");
  const output = document.getElementById("arabicOutput");
  const translateBtn = document.getElementById("translateBtn");
  const copyBtn = document.getElementById("copyBtn");
  const clearBtn = document.getElementById("clearBtn");
  const charCount = document.getElementById("charCount");
  const resultTime = document.getElementById("resultTime");
  const resultState = document.getElementById("resultState");
  const errorMessage = document.getElementById("errorMessage");
  const buttonText = document.getElementById("buttonText");
  let translatedText = "";
  let busy = false;

  function updateInput() {
    const length = input.value.length;
    charCount.textContent = `${length.toLocaleString("en-US")} / 2,000`;
    charCount.classList.toggle("at-limit", length >= 2000);
    translateBtn.disabled = busy || !input.value.trim();
    errorMessage.hidden = true;
  }

  function clearTranslation() {
    translatedText = "";
    output.textContent = "ستظهر الترجمة هنا";
    output.classList.add("empty");
    copyBtn.disabled = true;
    copyBtn.firstChild.textContent = "Copy ";
    resultState.textContent = "Your translation will appear here";
    resultTime.textContent = "";
  }

  async function translate() {
    const text = input.value.trim();
    if (!text || busy) return;
    busy = true;
    translateBtn.disabled = true;
    buttonText.textContent = "Translating…";
    resultState.textContent = "Generating Arabic translation…";
    errorMessage.hidden = true;

    try {
      const response = await fetch("/translate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
      });
      let data;
      try { data = await response.json(); }
      catch { throw new Error(`Server returned an unreadable response (HTTP ${response.status}).`); }
      if (!response.ok) {
        let message = typeof data.detail === "string" ? data.detail : `HTTP ${response.status}`;
        if (Array.isArray(data.detail)) message = data.detail.map(d => d.msg || "Invalid input").join("; ");
        throw new Error(message);
      }
      if (typeof data.translated_text !== "string") throw new Error("Missing translated text in server response.");
      translatedText = data.translated_text;
      output.textContent = translatedText || "No translation was returned.";
      output.classList.toggle("empty", !translatedText);
      copyBtn.disabled = !translatedText;
      resultState.textContent = "Translation complete · " + (data.device || "CPU").toUpperCase();
      resultTime.textContent = Number.isFinite(data.latency_ms) ? `${(data.latency_ms / 1000).toFixed(2)}s` : "";
    } catch (error) {
      errorMessage.textContent = error instanceof TypeError
        ? "Couldn't reach the translation server. Check that FastAPI is running."
        : (error.message || "Translation failed. Try again.");
      errorMessage.hidden = false;
      resultState.textContent = "Unable to translate";
    } finally {
      busy = false;
      buttonText.textContent = "Translate to Arabic";
      updateInput();
    }
  }

  input.addEventListener("input", () => {
    clearTranslation();
    updateInput();
  });
  input.addEventListener("keydown", event => {
    if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
      event.preventDefault();
      translate();
    }
  });
  translateBtn.addEventListener("click", translate);
  clearBtn.addEventListener("click", () => {
    if (busy) return;
    input.value = "";
    clearTranslation();
    updateInput();
    input.focus();
  });
  copyBtn.addEventListener("click", async () => {
    if (!translatedText) return;
    try {
      await navigator.clipboard.writeText(translatedText);
      copyBtn.firstChild.textContent = "Copied ";
      setTimeout(() => { copyBtn.firstChild.textContent = "Copy "; }, 1500);
    } catch {
      errorMessage.textContent = "Copy wasn't available in this browser. You can select the Arabic text and copy it manually.";
      errorMessage.hidden = false;
    }
  });
  document.querySelectorAll("[data-example]").forEach(chip => {
    chip.addEventListener("click", () => {
      if (busy) return;
      input.value = chip.dataset.example;
      clearTranslation();
      updateInput();
      input.focus();
    });
  });
  updateInput();
})();
