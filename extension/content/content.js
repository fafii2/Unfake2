/**
 * UnFake — Content Script
 *
 * Injected into every webpage. Handles:
 * 1. Receiving messages from the background service worker.
 * 2. Rendering the loading overlay.
 * 3. Rendering the results modal with verdict, explanation, and evidence.
 * 4. Dismissing the modal.
 */

(() => {
  // Prevent double-injection
  if (window.__unfakeInitialized) return;
  window.__unfakeInitialized = true;

  const MODAL_ID = "unfake-modal";
  const OVERLAY_ID = "unfake-overlay";
  let activeRequest = null;
  let escapeHandler = null;

  // ── Message Listener ────────────────────────────────────────────

  chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
    if (message.action === "ping") {
      sendResponse({ pong: true });
      return;
    } else if (message.action === "show_loading") {
      activeRequest = message.requestId;
      showLoading(message.claim);
    } else if (message.action === "show_result") {
      if (message.requestId && activeRequest !== message.requestId) {
        sendResponse({success: true, dismissed: true});
        return;
      }
      showResult(message.result);
    } else if (message.action === "start_crop") {
      activeRequest = null;
      removeExisting();
      if (window.UnFakeCrop) {
        window.UnFakeCrop.startCrop((cropArea) => {
          chrome.runtime.sendMessage({
            action: "crop_completed",
            cropArea: cropArea,
          });
        });
      }
    } else if (message.action === "show_ocr_loading") {
      activeRequest = null;
      showOcrLoading();
    } else if (message.action === "show_ocr_review") {
      activeRequest = null;
      showOcrReview(message.data);
    } else if (message.action === 'prepare_capture') {
      removeExisting();
      window.UnFakeCrop?.cancelCrop();
      requestAnimationFrame(() => requestAnimationFrame(() => sendResponse({success: true})));
      return true;
    }
    sendResponse({success: true});
  });

  // ── Loading States ──────────────────────────────────────────────

  function showOcrLoading() {
    removeExisting();

    const overlay = createOverlay();
    const modal = createModal();

    modal.innerHTML = `
      <div class="unfake-modal-header">
        <div class="unfake-logo-row">
          <span class="unfake-logo-icon">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#0a192f" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
              <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
              <path d="m9 12 2 2 4-4"/>
            </svg>
          </span>
          <span class="unfake-logo-text">UnFake</span>
        </div>
        <button class="unfake-close-btn" id="unfake-close" aria-label="Close">&times;</button>
      </div>
      <div class="unfake-modal-body">
        <div class="unfake-loading">
          <div class="unfake-spinner"></div>
          <p class="unfake-loading-text">Extracting text from image...</p>
          <p class="unfake-claim-preview">Running local OCR recognition (100% on-device)</p>
        </div>
      </div>
    `;

    document.body.appendChild(overlay);
    document.body.appendChild(modal);
    attachCloseHandler();

    requestAnimationFrame(() => {
      overlay.classList.add("unfake-visible");
      modal.classList.add("unfake-visible");
    });
  }

  // ── OCR Review & Edit Modal ─────────────────────────────────────

  function showOcrReview(data) {
    removeExisting();

    const overlay = createOverlay();
    const modal = createModal();

    const text = data.text || "";
    const confidence = data.confidence || 0;
    const snippetUrl = data.snippetUrl || "";

    let confClass = "unfake-confidence-high";
    let confLabel = `🟢 Text recognition: ${confidence}%`;
    if (confidence < 60) {
      confClass = "unfake-confidence-low";
      confLabel = `🔴 Text recognition: ${confidence}% (Check for errors)`;
    } else if (confidence < 80) {
      confClass = "unfake-confidence-medium";
      confLabel = `🟡 Text recognition: ${confidence}% (Review recommended)`;
    }

    modal.innerHTML = `
      <div class="unfake-modal-header">
        <div class="unfake-logo-row">
          <span class="unfake-logo-icon">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#0a192f" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
              <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
              <path d="m9 12 2 2 4-4"/>
            </svg>
          </span>
          <span class="unfake-logo-text">Review Extracted Text</span>
        </div>
        <button class="unfake-close-btn" id="unfake-close" aria-label="Close">&times;</button>
      </div>
      <div class="unfake-modal-body">
        ${snippetUrl ? `
          <div class="unfake-ocr-preview-container">
            <img src="${escapeHtml(snippetUrl.startsWith('data:image/png;base64,') ? snippetUrl : '')}" alt="Cropped image" class="unfake-ocr-thumbnail">
          </div>
        ` : ""}
        <div class="unfake-ocr-confidence-row">
          <span class="unfake-ocr-label">Recognized Text</span>
          <span class="unfake-confidence-badge ${confClass}">
            ${confLabel}
          </span>
        </div>
        <textarea id="unfake-ocr-input" class="unfake-ocr-textarea" rows="4" maxlength="5000">${escapeHtml(text.slice(0, 5000))}</textarea>
        <p class="unfake-ocr-hint">Review or correct any misread words before verifying.</p>

        <div class="unfake-btn-row">
          <button id="unfake-verify-ocr-btn" class="unfake-btn-primary">Verify Claim</button>
          <button id="unfake-cancel-ocr-btn" class="unfake-btn-secondary">Cancel</button>
        </div>
      </div>
    `;

    document.body.appendChild(overlay);
    document.body.appendChild(modal);
    attachCloseHandler();

    const verifyBtn = document.getElementById("unfake-verify-ocr-btn");
    const cancelBtn = document.getElementById("unfake-cancel-ocr-btn");
    const inputArea = document.getElementById("unfake-ocr-input");

    if (cancelBtn) {
      cancelBtn.addEventListener("click", dismiss);
    }

    if (verifyBtn && inputArea) {
      verifyBtn.addEventListener("click", () => {
        const claimText = inputArea.value.trim();
        if (!claimText) return;

        showLoading(claimText);
        chrome.runtime.sendMessage({
          action: "verify_claim",
          claim: claimText,
          inputType: "image_ocr",
        }).then(response => {
          if (response && !response.success && response.error) showResult({error: true, explanation: response.error, original_claim: claimText});
        }).catch(() => showResult({error: true, explanation: 'Reload this page to reconnect UnFake.', original_claim: claimText}));
      });
    }

    requestAnimationFrame(() => {
      overlay.classList.add("unfake-visible");
      modal.classList.add("unfake-visible");
      if (inputArea) inputArea.focus();
    });
  }

  function showLoading(claim) {
    removeExisting();

    const overlay = createOverlay();
    const modal = createModal();

    modal.innerHTML = `
      <div class="unfake-modal-header">
        <div class="unfake-logo-row">
          <span class="unfake-logo-icon">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#0a192f" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
              <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
              <path d="m9 12 2 2 4-4"/>
            </svg>
          </span>
          <span class="unfake-logo-text">UnFake</span>
        </div>
        <button class="unfake-close-btn" id="unfake-close" aria-label="Close">&times;</button>
      </div>
      <div class="unfake-modal-body">
        <div class="unfake-loading">
          <div class="unfake-spinner"></div>
          <p class="unfake-loading-text">Verifying claim...</p>
          <p class="unfake-claim-preview">Searching sources and checking evidence. This may take about a minute.</p>
          <p class="unfake-claim-preview">"${escapeHtml(truncate(claim, 150))}"</p>
        </div>
      </div>
    `;

    document.body.appendChild(overlay);
    document.body.appendChild(modal);
    attachCloseHandler();
  }

  // ── Result Display ──────────────────────────────────────────────

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function firstSentence(text, maxLen = 220) {
    const clean = String(text || "").trim();
    if (!clean) return "No explanation available.";
    const match = clean.match(/^.+?[.!?](?=\s|$)/);
    const short = match ? match[0].trim() : clean;
    return truncate(short, maxLen);
  }

  function showResult(result) {
    removeExisting();

    const overlay = createOverlay();
    const modal = createModal();

    const isError = Boolean(result.error || result.status === "error");
    const isTriageRejected = result.status === "triage_rejected";
    const verdict = isError
      ? "error"
      : (isTriageRejected ? "triage_rejected" : (result.verdict || "unknown"));
    const headlineMatch = result.headline_match && typeof result.headline_match === "object" ? result.headline_match : null;
    const headlineKind = headlineMatch && HEADLINE_KINDS.has(headlineMatch.kind) ? headlineMatch.kind : "";
    // Headline-match results get a badge that says what was actually checked.
    const verdictLabel = headlineKind === "altered" ? "❌ Altered headline"
      : headlineKind === "old" ? "⚠️ Real but old news"
      : getVerdictLabel(verdict);
    const verdictClass = headlineKind === "old" ? "unfake-verdict-mixed" : getVerdictClass(verdict);

    // Header
    const header = el("div", "unfake-modal-header");
    const logoRow = el("div", "unfake-logo-row");
    const logoIcon = el("span", "unfake-logo-icon");
    logoIcon.innerHTML = `
      <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#0a192f" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
        <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
        <path d="m9 12 2 2 4-4"/>
      </svg>
    `;
    logoRow.appendChild(logoIcon);
    logoRow.appendChild(el("span", "unfake-logo-text", "UnFake"));
    const closeBtn = el("button", "unfake-close-btn", "×");
    closeBtn.id = "unfake-close";
    closeBtn.setAttribute("aria-label", "Close");
    header.appendChild(logoRow);
    header.appendChild(closeBtn);
    modal.appendChild(header);

    const body = el("div", "unfake-modal-body");

    // Verdict badge
    const verdictSec = el("div", "unfake-verdict-section");
    verdictSec.appendChild(el("div", `unfake-verdict-badge ${verdictClass}`, verdictLabel));
    body.appendChild(verdictSec);

    // Concise one-line reason
    const fullExplanation = result.explanation || "No explanation available.";
    const expSec = el("div", "unfake-explanation");
    // Headline-match explanations quote a headline (with "Dec. 4" style dots), so show them in full.
    expSec.appendChild(el("p", "", isError || isTriageRejected || headlineMatch ? fullExplanation : firstSentence(fullExplanation)));
    body.appendChild(expSec);
    if (headlineMatch) appendHeadlineMatch(body, headlineMatch, headlineKind);
    if (showsInterpretation(result)) {
      const checked = el("p", "unfake-checked-as");
      checked.appendChild(el("strong", "", "Checked as: "));
      checked.appendChild(document.createTextNode(result.interpreted_claim));
      body.appendChild(checked);
    }

    // Confidence note
    if (result.confidence_kind === "calibrated_reliability" && Number.isFinite(result.confidence)) {
      body.appendChild(el("p", "unfake-triage-info", `Calibrated verdict reliability: ${Math.round(result.confidence * 100)}%`));
    }

    // System notices / warnings
    if (Array.isArray(result.warnings) && result.warnings.length > 0) {
      const warnBox = el("div", "unfake-system-notices");
      warnBox.setAttribute("role", "status");
      for (const w of result.warnings) warnBox.appendChild(el("p", "", w));
      body.appendChild(warnBox);
    }

    // Slot checklist (what / where / when / subject)
    const allowedStatuses = new Set(["match", "mismatch", "contained", "unknown", "partial"]);
    if (result.slot_outcomes && typeof result.slot_outcomes === "object") {
      const slotBox = el("div", "unfake-slot-checklist");
      slotBox.appendChild(el("h3", "unfake-section-label", "Claim checks"));
      for (const key of ["what", "where", "when", "subject"]) {
        const s = result.slot_outcomes[key];
        if (!s || typeof s !== "object") continue;
        const st = allowedStatuses.has(s.status) ? s.status : "unknown";
        const row = el("div", "unfake-slot-row");
        row.appendChild(el("span", "unfake-slot-name", key));
        const valSpan = el("span", "unfake-slot-val", s.claim_value || "—");
        if (s.user_specified) {
          valSpan.appendChild(el("span", "unfake-user-badge", "user-specified"));
        }
        row.appendChild(valSpan);
        row.appendChild(el("span", `unfake-slot-badge unfake-slot-${st}`, st));
        slotBox.appendChild(row);
      }
      body.appendChild(slotBox);
    }

    // Assumptions banner
    if (Array.isArray(result.assumptions) && result.assumptions.length > 0) {
      const assumpBox = el("div", "unfake-assumptions-box");
      assumpBox.appendChild(el("div", "unfake-section-label", "Assumptions"));
      const ul = el("ul");
      for (const a of result.assumptions) {
        const li = el("li");
        const label = `${a.field || "slot"}: ${a.resolved || a.raw || "unknown"}`;
        li.appendChild(document.createTextNode(label));
        if (a.user_specified) {
          li.appendChild(el("span", "unfake-user-badge", "user-specified"));
        }
        if (a.note) {
          li.appendChild(document.createTextNode(` — ${a.note}`));
        }
        ul.appendChild(li);
      }
      assumpBox.appendChild(ul);
      body.appendChild(assumpBox);
    }

    // Insufficient evidence guidance
    if (verdict === "insufficient_evidence") {
      const insBox = el("div", "unfake-insufficient-box");
      insBox.appendChild(el("p", "", "Absence of reports is not proof that the claim is false."));
      if (Array.isArray(result.closest_matches) && result.closest_matches.length > 0) {
        const cm0 = result.closest_matches[0];
        if (
          result.closest_matches.length === 1 &&
          Array.isArray(cm0.why_not_qualifying) &&
          cm0.why_not_qualifying.includes("single_independent_source")
        ) {
          insBox.appendChild(
            el(
              "p",
              "",
              `Found 1 matching report: ${cm0.publisher || "Unknown publisher"}, ${cm0.published_date || "undated"}. A second independent source is needed for 'supported'.`
            )
          );
        }
        const cmHeader = el("p", "", "Closest matching reports:");
        insBox.appendChild(cmHeader);
        const cmList = el("ul");
        for (const cm of result.closest_matches.slice(0, 3)) {
          const anchors = Array.isArray(cm.matched_anchors) && cm.matched_anchors.length > 0
            ? cm.matched_anchors.join(", ")
            : "none";
          const why = Array.isArray(cm.why_not_qualifying) && cm.why_not_qualifying.length > 0
            ? cm.why_not_qualifying.join(", ")
            : "unverified";
          const summary = `${cm.publisher || "Unknown"} (${cm.published_date || "undated"}, ${cm.source_tier || "other"}) — matched: ${anchors}; held back by: ${why}`;
          cmList.appendChild(el("li", "", summary));
        }
        insBox.appendChild(cmList);
      }
      if (Array.isArray(result.missing_slots) && result.missing_slots.length > 0) {
        insBox.appendChild(el("p", "", `Missing or unconfirmed anchors: ${result.missing_slots.join(", ")}`));
      }
      if (Array.isArray(result.searched_queries) && result.searched_queries.length > 0) {
        insBox.appendChild(el("p", "", `Searched: ${result.searched_queries.join(" | ")}`));
      }
      body.appendChild(insBox);
    }

    // Triage details
    if (isTriageRejected && result.triage) {
      const triDiv = el("div", "unfake-triage-info");
      triDiv.appendChild(el("span", "unfake-triage-label", "Input check: "));
      triDiv.appendChild(document.createTextNode(String(result.triage.reason || "")));
      body.appendChild(triDiv);

      const tipDiv = el("div", "unfake-triage-tip");
      tipDiv.appendChild(el("strong", "", "Tip: "));
      tipDiv.appendChild(document.createTextNode("UnFake verifies empirical claims (dates, numbers, laws, official events). Highlight text containing a specific factual assertion to check it."));
      body.appendChild(tipDiv);
    }

    // Edit assumptions & re-verify (result modal only; OCR review modal stays unchanged)
    if (!isTriageRejected && result.original_claim) {
      const ovSection = el("div", "unfake-override-section");
      const toggleBtn = el("button", "unfake-btn-secondary", "Edit assumptions & re-verify");
      toggleBtn.id = "unfake-edit-assumptions-btn";
      toggleBtn.type = "button";
      ovSection.appendChild(toggleBtn);

      const form = el("form", "unfake-override-form");
      form.id = "unfake-edit-assumptions-form";
      form.hidden = true;

      const subLabel = el("label", "", "Subject (who)");
      const subInput = el("input", "unfake-override-input");
      subInput.id = "unfake-override-subject";
      subInput.type = "text";
      subInput.maxLength = 200;
      subInput.value = String(result.slot_outcomes?.subject?.claim_value || "");
      subLabel.appendChild(subInput);

      const plcLabel = el("label", "", "Place (where)");
      const plcInput = el("input", "unfake-override-input");
      plcInput.id = "unfake-override-place";
      plcInput.type = "text";
      plcInput.maxLength = 200;
      plcInput.value = String(result.slot_outcomes?.where?.claim_value || "");
      plcLabel.appendChild(plcInput);

      const interpLabel = el("label", "", "Checked as (clear statement of your claim)");
      const interpInput = el("input", "unfake-override-input");
      interpInput.id = "unfake-override-interpretation";
      interpInput.type = "text";
      interpInput.maxLength = 300;
      interpInput.value = String(result.interpreted_claim || "");
      interpLabel.appendChild(interpInput);

      const dtLabel = el("label", "", "Date (ISO YYYY-MM-DD)");
      const dtInput = el("input", "unfake-override-input");
      dtInput.id = "unfake-override-date";
      dtInput.type = "text";
      dtInput.placeholder = "YYYY-MM-DD";
      dtInput.maxLength = 32;
      const rawWhenVal = String(result.slot_outcomes?.when?.claim_value || "");
      dtInput.value = /^\d{4}-\d{2}-\d{2}$/.test(rawWhenVal) ? rawWhenVal : "";
      dtLabel.appendChild(dtInput);

      const initialSubject = subInput.value.trim();
      const initialPlace = plcInput.value.trim();
      const initialDate = dtInput.value.trim();
      const initialInterpretation = interpInput.value.trim();

      const errMsg = el("p", "unfake-override-error");
      errMsg.hidden = true;

      const btnRow = el("div", "unfake-btn-row");
      const submitBtn = el("button", "unfake-btn-primary", "Re-verify with overrides");
      submitBtn.id = "unfake-reverify-btn";
      submitBtn.type = "submit";
      btnRow.appendChild(submitBtn);

      form.append(interpLabel, subLabel, plcLabel, dtLabel, errMsg, btnRow);
      ovSection.appendChild(form);

      toggleBtn.addEventListener("click", () => {
        form.hidden = !form.hidden;
      });

      form.addEventListener("submit", (e) => {
        e.preventDefault();
        // Send only the fields the user actually changed; unchanged values stay automatic.
        const changed = (input, initial, max) => {
          const value = input.value.trim().slice(0, max);
          return value !== initial ? value : "";
        };
        const subjectOverride = changed(subInput, initialSubject, 200);
        const placeOverride = changed(plcInput, initialPlace, 200);
        const dateOverride = changed(dtInput, initialDate, 32);
        const interpretationOverride = changed(interpInput, initialInterpretation, 300);
        if (!subjectOverride && !placeOverride && !dateOverride && !interpretationOverride) {
          errMsg.textContent = "Change at least one field to re-verify with your corrections.";
          errMsg.hidden = false;
          return;
        }
        if (dateOverride && !/^\d{4}-\d{2}-\d{2}$/.test(dateOverride)) {
          errMsg.textContent = "Enter date in YYYY-MM-DD format or leave blank.";
          errMsg.hidden = false;
          return;
        }
        errMsg.hidden = true;
        showLoading(result.original_claim);
        chrome.runtime.sendMessage({
          action: "verify_claim",
          claim: result.original_claim,
          inputType: result.input_type || "text",
          overrides: { subjectOverride, placeOverride, dateOverride, interpretationOverride },
        }).then((response) => {
          if (response && !response.success && response.error) {
            showResult({ error: true, explanation: response.error, original_claim: result.original_claim });
          }
        }).catch(() => showResult({ error: true, explanation: "Reload this page to reconnect UnFake.", original_claim: result.original_claim }));
      });

      body.appendChild(ovSection);
    }

    // Collapsed details section (searched queries, discarded count/reasons, evidence spans, full explanation)
    const hasDetails = (
      fullExplanation !== firstSentence(fullExplanation)
      || (result.searched_queries && result.searched_queries.length > 0)
      || (result.discarded_summary && result.discarded_summary.count > 0)
      || (result.evidence_spans && result.evidence_spans.length > 0)
    );
    if (hasDetails) {
      const details = el("details", "unfake-details");
      details.appendChild(el("summary", "", "Verification details (queries, filtered count, spans)"));
      const detailsBody = el("div", "unfake-details-body");
      if (fullExplanation !== firstSentence(fullExplanation)) {
        detailsBody.appendChild(el("p", "", `Full note: ${fullExplanation}`));
      }
      if (Array.isArray(result.searched_queries) && result.searched_queries.length > 0) {
        const qWrap = el("div");
        qWrap.appendChild(el("strong", "", "Searched queries:"));
        const qList = el("ul");
        for (const q of result.searched_queries) qList.appendChild(el("li", "", q));
        qWrap.appendChild(qList);
        detailsBody.appendChild(qWrap);
      }
      if (result.discarded_summary && typeof result.discarded_summary.count === "number") {
        const dWrap = el("div");
        const reasons = Array.isArray(result.discarded_summary.reasons) ? result.discarded_summary.reasons : [];
        dWrap.appendChild(el("p", "", `Filtered out off-topic/mismatched articles: ${Number(result.discarded_summary.count)}${reasons.length ? ` (${reasons.join("; ")})` : ""}`));
        detailsBody.appendChild(dWrap);
      }
      if (Array.isArray(result.evidence_spans) && result.evidence_spans.length > 0) {
        const sWrap = el("div");
        sWrap.appendChild(el("strong", "", "Extracted evidence spans:"));
        const sList = el("ul");
        for (const sp of result.evidence_spans) {
          sList.appendChild(
            el("li", "", `[${sp.evidence_id || ""}] place=${sp.place || "unknown"}${sp.place_span ? ` ("${sp.place_span}")` : ""}, date=${sp.event_date || "unknown"}${sp.event_date_span ? ` ("${sp.event_date_span}")` : ""}, event=${sp.event_type || "unknown"}, subject=${sp.subject || "unknown"}`)
          );
        }
        sWrap.appendChild(sList);
        detailsBody.appendChild(sWrap);
      }
      details.appendChild(detailsBody);
      body.appendChild(details);
    }

    // Original claim
    const claimBox = el("div", "unfake-original-claim");
    claimBox.appendChild(el("h3", "unfake-claim-title", "Your claim"));
    claimBox.appendChild(el("blockquote", "unfake-claim-text", `"${truncate(result.original_claim || "", 500)}"`));
    body.appendChild(claimBox);

    // Sources
    if (Array.isArray(result.evidence) && result.evidence.length > 0) {
      const evSec = el("div", "unfake-evidence-section");
      evSec.appendChild(el("h3", "unfake-evidence-title", "Sources"));
      for (const e of result.evidence) {
        const item = el("div", "unfake-evidence-item");
        const evHead = el("div", "unfake-evidence-header");
        const link = el("a", "unfake-evidence-link", e.title || "");
        link.href = safeUrl(e.source_url);
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        const rel = ["supporting", "contradicting", "contextual"].includes(e.relevance) ? e.relevance : "contextual";
        const badge = el("span", `unfake-evidence-badge unfake-badge-${rel}`, rel);
        evHead.appendChild(link);
        evHead.appendChild(badge);
        item.appendChild(evHead);

        item.appendChild(el("p", "unfake-evidence-snippet", e.snippet || ""));
        const meta = el("div", "unfake-evidence-meta");
        if (e.id) meta.appendChild(el("span", "", `[${e.id}]`));
        if (e.publisher) meta.appendChild(el("span", "", e.publisher));
        if (e.published_date) meta.appendChild(el("span", "", `· ${e.published_date}`));
        meta.appendChild(el("span", "unfake-source-type", e.source_type === "local_archive" ? "📁 Archive" : "🌐 Web"));
        item.appendChild(meta);
        evSec.appendChild(item);
      }
      body.appendChild(evSec);
    }

    // Footer
    const footer = el("div", "unfake-footer-info");
    if (result.processing_time_ms != null) {
      footer.appendChild(el("span", "", `Processed in ${Number(result.processing_time_ms)}ms`));
    }
    footer.appendChild(el("span", "unfake-disclaimer", "This is an assistive tool. Verify important claims through multiple sources."));
    body.appendChild(footer);

    modal.appendChild(body);
    document.body.appendChild(overlay);
    document.body.appendChild(modal);
    attachCloseHandler();

    // Animate in
    requestAnimationFrame(() => {
      overlay.classList.add("unfake-visible");
      modal.classList.add("unfake-visible");
    });
  }

  // ── Helpers ─────────────────────────────────────────────────────

  function createOverlay() {
    const overlay = document.createElement("div");
    overlay.id = OVERLAY_ID;
    overlay.className = "unfake-overlay";
    return overlay;
  }

  function createModal() {
    const modal = document.createElement("div");
    modal.id = MODAL_ID;
    modal.className = "unfake-modal";
    modal.setAttribute('role', 'dialog');
    modal.setAttribute('aria-modal', 'true');
    modal.setAttribute('aria-label', 'UnFake verification');
    return modal;
  }

  function attachCloseHandler() {
    const closeBtn = document.getElementById("unfake-close");
    const overlay = document.getElementById(OVERLAY_ID);

    if (closeBtn) {
      closeBtn.addEventListener("click", dismiss);
    }
    if (overlay) {
      overlay.addEventListener("click", dismiss);
    }

    // ESC key
    escapeHandler = function(e) {
      if (e.key === "Escape") {
        dismiss();
      }
    };
    document.addEventListener('keydown', escapeHandler);
  }

  function removeExisting() {
    if (escapeHandler) document.removeEventListener('keydown', escapeHandler);
    escapeHandler = null;
    const modal = document.getElementById(MODAL_ID);
    const overlay = document.getElementById(OVERLAY_ID);
    if (modal) modal.remove();
    if (overlay) overlay.remove();
  }

  function dismiss() {
    activeRequest = null;
    removeExisting();
  }

  function safeUrl(value) {
    try {
      const url = new URL(value);
      return ['http:', 'https:'].includes(url.protocol) && !url.username ? url.href : '#';
    } catch { return '#'; }
  }

  function escapeHtml(text) {
    return String(text ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;').replace(/'/g, '&#39;');
  }

  function truncate(text, maxLength) {
    if (!text) return "";
    if (text.length <= maxLength) return text;
    return text.substring(0, maxLength) + "…";
  }

  // Show "Checked as" only when the clear restatement says something different from what was typed.
  function showsInterpretation(result) {
    const flat = (text) => String(text || "").toLowerCase().replace(/[^\p{L}\p{N}]+/gu, " ").trim();
    return Boolean(result.interpreted_claim) && flat(result.interpreted_claim) !== flat(result.original_claim);
  }

  const HEADLINE_KINDS = new Set(["exact", "near", "paraphrase", "altered", "fact_check", "old"]);
  const HEADLINE_TITLES = {
    exact: "Published report",
    near: "Published report",
    paraphrase: "Published report (reworded)",
    altered: "The published headline differs",
    fact_check: "Fact-check rating",
    old: "Published report (older)",
  };
  const DIFFERENCE_LABELS = {
    number: "Number", person: "Person", outcome: "Outcome", negation: "Wording",
    date: "Date", place: "Place", wording: "Wording",
  };

  // The report a headline match is based on: outlet, date, link, and for altered text a side-by-side view.
  function appendHeadlineMatch(body, match, kind) {
    const box = el("div", `unfake-headline-box unfake-headline-${kind || "exact"}`);
    box.appendChild(el("h3", "unfake-section-label", HEADLINE_TITLES[kind] || "Published report"));
    const link = el("a", "unfake-headline-link", match.matched_title || "");
    link.href = safeUrl(match.matched_url);
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    box.appendChild(link);
    const meta = [match.publisher, match.published_date].filter(Boolean).join(" · ");
    if (meta) box.appendChild(el("p", "unfake-headline-meta", meta));
    if (Array.isArray(match.also_reported_by) && match.also_reported_by.length > 0) {
      box.appendChild(el("p", "unfake-headline-meta", `Also reported by: ${match.also_reported_by.join(", ")}`));
    }
    if (kind === "altered" && Array.isArray(match.differences) && match.differences.length > 0) {
      const table = el("table", "unfake-diff-table");
      const head = el("tr");
      for (const label of ["Detail", "Your text", "Published"]) head.appendChild(el("th", "", label));
      table.appendChild(head);
      for (const diff of match.differences.slice(0, 6)) {
        const row = el("tr");
        row.appendChild(el("td", "", DIFFERENCE_LABELS[diff.field] || "Detail"));
        row.appendChild(el("td", "unfake-diff-claim", diff.claim_value || "—"));
        row.appendChild(el("td", "unfake-diff-published", diff.published_value || "—"));
        table.appendChild(row);
      }
      box.appendChild(table);
    }
    if (kind !== "altered" && kind !== "fact_check") {
      box.appendChild(el("p", "unfake-headline-note",
        "A matching report shows the statement was published. It does not by itself prove every detail is true."));
    }
    body.appendChild(box);
  }

  function getVerdictLabel(verdict) {
    const labels = {
      reported: "✅ Matches a published report",
      supported: "✅ Supported",
      contradicted: "❌ Contradicted",
      mixed: "⚠️ Mixed Evidence",
      insufficient_evidence: "❓ Insufficient Evidence",
      unavailable: "⚠️ Unavailable",
      triage_rejected: "ℹ️ Not a Factual Claim",
      error: "⚠️ Error",
      unknown: "❓ Unknown",
    };
    return labels[verdict] || labels.unknown;
  }

  function getVerdictClass(verdict) {
    const classes = {
      reported: "unfake-verdict-reported",
      supported: "unfake-verdict-supported",
      contradicted: "unfake-verdict-contradicted",
      mixed: "unfake-verdict-mixed",
      insufficient_evidence: "unfake-verdict-insufficient",
      unavailable: "unfake-verdict-error",
      triage_rejected: "unfake-verdict-triage-rejected",
      error: "unfake-verdict-error",
    };
    return classes[verdict] || "unfake-verdict-insufficient";
  }
})();
