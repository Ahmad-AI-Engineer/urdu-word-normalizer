/**
 * app/static/js/app.js
 * Frontend controller for Urdu Stemmer Demo
 */

document.addEventListener("DOMContentLoaded", () => {
  const MAX_WORDS = 20;

  // DOM Elements
  const urduInput = document.getElementById("urdu-input");
  const wordCounter = document.getElementById("word-counter");
  const btnStem = document.getElementById("btn-stem");
  const btnClear = document.getElementById("btn-clear");
  const validationMsg = document.getElementById("validation-msg");
  const apiError = document.getElementById("api-error");
  const apiErrorText = document.getElementById("api-error-text");

  // Result Elements
  const resultPlaceholder = document.getElementById("result-placeholder");
  const resultContent = document.getElementById("result-content");
  const originalDisplay = document.getElementById("original-display");
  const stemmedDisplay = document.getElementById("stemmed-display");
  const btnCopyResult = document.getElementById("btn-copy-result");
  const wordTableSection = document.getElementById("word-table-section");
  const wordTableBody = document.getElementById("word-table-body");

  // Stats Elements
  const statProcessed = document.getElementById("stat-processed");
  const statChanged = document.getElementById("stat-changed");
  const statCacheHits = document.getElementById("stat-cache-hits");
  const statApiCalls = document.getElementById("stat-api-calls");
  const statLatency = document.getElementById("stat-latency");

  // Flash Toast
  const copyFlash = document.getElementById("copy-flash");

  // Urdu regex: Arabic block, Arabic Supplement, Presentation Forms
  const urduRegex = /[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]+/g;

  function countUrduWords(text) {
    if (!text) return 0;
    const matches = text.match(urduRegex);
    return matches ? matches.length : 0;
  }

  function updateWordCounter() {
    const text = urduInput.value;
    const count = countUrduWords(text);

    wordCounter.textContent = `${count} / ${MAX_WORDS} Urdu words`;

    // Clear validation if valid
    hideValidation();

    if (count === 0) {
      wordCounter.className = "";
      btnStem.disabled = false;
    } else if (count > MAX_WORDS) {
      wordCounter.className = "over";
      btnStem.disabled = true;
      showValidation(
        `This demo supports up to ${MAX_WORDS} Urdu words per request to keep processing fast and controlled. You currently have ${count} words.`,
        "error"
      );
    } else if (count >= 16) {
      wordCounter.className = "warn";
      btnStem.disabled = false;
    } else {
      wordCounter.className = "";
      btnStem.disabled = false;
    }
  }

  function showValidation(msg, type = "warn") {
    validationMsg.textContent = msg;
    validationMsg.className = type;
    validationMsg.style.display = "block";
  }

  function hideValidation() {
    validationMsg.style.display = "none";
    validationMsg.textContent = "";
  }

  function showApiError(msg) {
    apiErrorText.textContent = msg;
    apiError.classList.add("visible");
  }

  function hideApiError() {
    apiError.classList.remove("visible");
    apiErrorText.textContent = "";
  }

  function showToast(message) {
    copyFlash.textContent = message;
    copyFlash.classList.add("show");
    setTimeout(() => {
      copyFlash.classList.remove("show");
    }, 2000);
  }

  // Handle Input Changes
  urduInput.addEventListener("input", () => {
    updateWordCounter();
    hideApiError();
  });

  // Shortcut: Ctrl + Enter to submit
  urduInput.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      if (!btnStem.disabled) {
        processStemming();
      }
    }
  });

  // Clear button
  btnClear.addEventListener("click", () => {
    urduInput.value = "";
    updateWordCounter();
    hideApiError();
    hideValidation();
    urduInput.focus();
  });

  // Copy Result button
  btnCopyResult.addEventListener("click", () => {
    const text = stemmedDisplay.textContent;
    if (!text) return;
    navigator.clipboard.writeText(text).then(
      () => showToast("Stemmed text copied to clipboard!"),
      () => showToast("Failed to copy text.")
    );
  });

  // Preset Example Cards
  document.querySelectorAll(".example-card").forEach((card) => {
    const text = card.getAttribute("data-text");
    const btnUse = card.querySelector(".btn-use-example");
    const btnCopy = card.querySelector(".btn-copy-example");

    card.addEventListener("click", (e) => {
      // If user clicks the card body (not copy button)
      if (e.target !== btnCopy && !btnCopy?.contains(e.target)) {
        applyExample(text);
      }
    });

    if (btnUse) {
      btnUse.addEventListener("click", (e) => {
        e.stopPropagation();
        applyExample(text);
      });
    }

    if (btnCopy) {
      btnCopy.addEventListener("click", (e) => {
        e.stopPropagation();
        navigator.clipboard.writeText(text).then(
          () => showToast("Example copied to clipboard!"),
          () => showToast("Failed to copy.")
        );
      });
    }
  });

  function applyExample(text) {
    urduInput.value = text;
    updateWordCounter();
    hideApiError();
    hideValidation();
    urduInput.focus();
    // Scroll smoothly to input workspace
    document.querySelector(".workspace").scrollIntoView({ behavior: "smooth" });
  }

  // API Call: Stemming
  async function processStemming() {
    const text = urduInput.value.trim();
    const count = countUrduWords(text);

    if (!text || count === 0) {
      showValidation("Please enter an Urdu word or sentence.", "error");
      urduInput.focus();
      return;
    }

    if (count > MAX_WORDS) {
      showValidation(
        `This demo supports up to ${MAX_WORDS} Urdu words per request to keep processing fast and controlled.`,
        "error"
      );
      return;
    }

    hideValidation();
    hideApiError();

    // UI Loading State
    btnStem.classList.add("loading");
    btnStem.disabled = true;

    try {
      const response = await fetch("/api/stem", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
      });

      const data = await response.json();

      if (!response.ok || !data.success) {
        const errorMsg = data.error || "An unexpected error occurred.";
        showApiError(errorMsg);
        return;
      }

      // Render Result
      renderResults(data);
    } catch (err) {
      console.error("Fetch error:", err);
      showApiError("Unable to reach the model service. Please check your connection.");
    } finally {
      btnStem.classList.remove("loading");
      btnStem.disabled = false;
    }
  }

  btnStem.addEventListener("click", processStemming);

  function renderResults(data) {
    // Fill text areas
    originalDisplay.textContent = data.input;
    stemmedDisplay.textContent = data.output;

    // Show result container
    resultPlaceholder.style.display = "none";
    resultContent.classList.add("visible");

    // Populate Secondary Stats
    statProcessed.textContent = data.words_processed ?? 0;
    statChanged.textContent = data.changed_words ?? 0;
    statCacheHits.textContent = data.cache_hits ?? 0;
    statApiCalls.textContent = data.api_calls ?? 0;
    if (statLatency && data.latency_ms !== undefined) {
      statLatency.textContent = `${data.latency_ms}ms`;
    }

    // Populate Word-by-Word Breakdown Table
    wordTableBody.innerHTML = "";
    if (data.word_pairs && data.word_pairs.length > 0) {
      data.word_pairs.forEach((pair) => {
        const row = document.createElement("tr");

        const statusClass = pair.changed ? "status-changed" : "status-unchanged";
        const statusLabel = pair.changed ? "Changed" : "Unchanged";
        const wordClass = pair.changed ? "changed" : "unchanged";

        row.innerHTML = `
          <td class="word-cell">${escapeHtml(pair.original)}</td>
          <td class="arrow-cell">→</td>
          <td class="word-cell ${wordClass}">${escapeHtml(pair.stemmed)}</td>
          <td>
            <span class="status-chip ${statusClass}">
              ${statusLabel}
            </span>
          </td>
        `;
        wordTableBody.appendChild(row);
      });
      wordTableSection.classList.add("visible");
    } else {
      wordTableSection.classList.remove("visible");
    }
  }

  function escapeHtml(str) {
    if (!str) return "";
    return str
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#039;");
  }

  // Initialize
  updateWordCounter();
});
