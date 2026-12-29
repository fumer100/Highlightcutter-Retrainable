"use strict";

// ------------------------------------------------------------
// Globaler State
// ------------------------------------------------------------

const state = {
  games: [],
  currentGame: null,
  classes: [],
  modelPath: null,
  videos: [],
  reviewImages: [],
  reviewIndex: 0,
  reviewBoxes: [],
  selectedBox: null,
  selectedClass: 0,
  coop: { perspectives: [], syncClass: "", deathScreenClass: "", weights: {},
          highEventThreshold: null, highEventThresholdGame: null },
};

const PALETTE = ["#e74c3c", "#3498db", "#2ecc71", "#f39c12", "#9b59b6", "#1abc9c", "#e67e22", "#34495e"];
const HANDLE_SIZE = 6;

function classColor(cls) {
  return PALETTE[cls % PALETTE.length];
}

// ------------------------------------------------------------
// Kleiner Fetch-Helfer
// ------------------------------------------------------------

async function readJson(res) {
  try {
    return await res.json();
  } catch (e) {
    return { ok: false, error: `Server-Fehler (HTTP ${res.status})` };
  }
}

async function apiGet(path) {
  try {
    return await readJson(await fetch(path));
  } catch (e) {
    return { ok: false, error: "Server nicht erreichbar." };
  }
}

async function apiPost(path, body) {
  try {
    const res = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body ?? {}),
    });
    return await readJson(res);
  } catch (e) {
    return { ok: false, error: "Server nicht erreichbar." };
  }
}

// ------------------------------------------------------------
// Init
// ------------------------------------------------------------

document.addEventListener("DOMContentLoaded", init);

async function init() {
  const s = await apiGet("/api/state");
  applyState(s);
  bindEvents();
  connectEvents();
  if (!s.games.length) {
    showToast("Keine Spiele konfiguriert. Bitte ein Spiel hinzufügen.", "warn");
  }
}

function applyState(s) {
  state.games = s.games;
  state.currentGame = s.currentGame;
  state.classes = s.classes;
  state.modelPath = s.modelPath;
  state.hasModel = s.hasModel !== false;
  state.canReexport = !!s.canReexport;
  state.datasetStats = s.datasetStats || {};
  state.firstModelMinLabeled = s.firstModelMinLabeled || 20;
  renderGameDropdown();
  renderSettings(s.settingsSchema);
  syncCollectFrames();
  updateSettingsHeader(s.settingsCustomized);
  updateReviewBadge(s.reviewCount);
  updateDatasetBadge();
  renderBootstrapBanner();
  updateActionButtons();
  // Seite wurde waehrend einer offenen Gespraechs-Auswahl neu geladen: Dialog wieder anzeigen
  if (s.conversationReview && document.getElementById("conversationReviewModal").classList.contains("hidden")) {
    openConversationReview(s.conversationReview);
  }
}

async function refreshState() {
  applyState(await apiGet("/api/state"));
}

function renderBootstrapBanner() {
  const banner = document.getElementById("bootstrapBanner");
  const needsModel = state.currentGame && !state.hasModel;
  banner.classList.toggle("hidden", !needsModel);
  document.getElementById("trainBtn").textContent =
    needsModel ? "🧠 Erstes Modell trainieren" : "🧠 Train Model";
  if (!needsModel) return;

  const st = state.datasetStats;
  const open = st.review ?? 0;
  const labeled = st.with_boxes ?? 0;
  const min = state.firstModelMinLabeled;
  const step1 = document.getElementById("bootstrapStep1");
  const step2 = document.getElementById("bootstrapStep2");
  step1.textContent = `Frames labeln: Review Queue öffnen, Boxen zeichnen und mit „Accept“ bestätigen ` +
    `(offen: ${open}, bestätigt mit Boxen: ${labeled} / mind. ${min}).`;
  step1.classList.toggle("done", labeled >= min);
  step2.textContent = `Erstes Modell trainieren: Button „Erstes Modell trainieren“ (dauert je nach GPU einige Minuten).`;
}

// Das Feld neben "Daten sammeln" und die Einstellung im Panel zeigen immer denselben Wert
function syncCollectFrames(value) {
  const panelInput = document.querySelector('#settingsBody [data-attr="ml_collect_frames"]');
  const quick = document.getElementById("mlCollectFrames");
  if (value === undefined || value === null || Number.isNaN(value)) value = panelInput ? panelInput.value : quick.value;
  quick.value = value;
  if (panelInput) panelInput.value = value;
}

function updateActionButtons() {
  const needsModel = state.currentGame && !state.hasModel;
  const modelButtons = ["mlOnlyBtn", "mlPipelineFcpxmlBtn", "exportFcpxmlBtn", "testModelBtn"];
  modelButtons.forEach((id) => {
    document.getElementById(id).disabled = state.busy || needsModel;
  });
  document.getElementById("mlCollectFrames").disabled = !!state.busy || !!needsModel;
  document.getElementById("trainBtn").disabled = !!state.busy;
  document.getElementById("cancelBtn").disabled = !state.busy;

  ["coopAddPerspectivesBtn", "coopSaveSettingsBtn", "coopExportBtn"].forEach((id) => {
    document.getElementById(id).disabled = state.busy || needsModel;
  });
  document.getElementById("coopCancelBtn").disabled = !state.busy;
  const reexport = document.getElementById("reexportBtn");
  reexport.classList.toggle("hidden", !state.canReexport);
  reexport.disabled = !!state.busy || !!needsModel;
}

// ------------------------------------------------------------
// Server-Sent-Events: Fortschritt / Log / Status vom Backend
// ------------------------------------------------------------

function connectEvents() {
  const es = new EventSource("/api/events");
  let wasOpen = false;
  es.onopen = () => {
    // Nach einem Verbindungsabriss koennen Events (z.B. "fertig") verpasst worden sein -> Zustand abgleichen
    if (wasOpen) resyncAfterReconnect();
    wasOpen = true;
  };
  es.onmessage = (e) => {
    const { event, data } = JSON.parse(e.data);
    switch (event) {
      case "log": onLog(data); break;
      case "progress": onProgress(data.phase, data.percent); break;
      case "overallProgress": onOverallProgress(data.idx, data.total); break;
      case "status": onStatus(data); break;
      case "busy": onBusy(data); break;
      case "done": onDone(data); break;
      case "error": onError(data); break;
      case "cancelled": onCancelled(data); break;
      case "reviewCount": onReviewCount(data); break;
      case "mlReport": onMlReport(data); break;
      case "stateChanged": refreshState(); break;
      case "modelTestResult": onModelTestResult(data); break;
      case "firstModelReady": onFirstModelReady(data); break;
      case "conversationReview": openConversationReview(data); break;
      case "lastExport": state.canReexport = !!data.available; updateActionButtons(); break;
    }
  };
  es.onerror = () => {
    // Browser versucht automatisch neu zu verbinden.
  };
}

// Bewusst nur Busy-Zustand + offene Gespraechs-Auswahl (kein applyState: das wuerde ungespeicherte Einstellungen ueberschreiben)
async function resyncAfterReconnect() {
  const s = await apiGet("/api/state");
  if (typeof s.busy !== "boolean") return;
  if (s.busy !== state.busy) setBusy(s.busy);
  if (s.conversationReview && document.getElementById("conversationReviewModal").classList.contains("hidden")) {
    openConversationReview(s.conversationReview);
  }
}

// ------------------------------------------------------------
// Event-Wiring
// ------------------------------------------------------------

function bindEvents() {
  document.getElementById("gameDropdown").addEventListener("change", async (e) => {
    const res = await apiPost("/api/select_game", { name: e.target.value });
    if (res.ok) {
      applyState(res.state);
      if (datasetViewVisible()) openDataset(); // Dataset-Ansicht zeigt sonst noch das vorherige Spiel
      if (coopViewVisible()) loadCoopSettings(); // COOP-Einstellungen gehoeren zum Spiel, nicht global
    } else { showToast(res.error, "error"); renderGameDropdown(); }
  });

  document.getElementById("refreshGamesBtn").addEventListener("click", async () => {
    const res = await apiPost("/api/refresh_games");
    if (res.ok) {
      applyState(res.state);
      showToast(`${res.state.games.length} Spiele geladen.`, "success");
    } else {
      showToast(res.error, "error");
    }
  });

  document.getElementById("addGameBtn").addEventListener("click", openAddGameModal);
  document.getElementById("editGameBtn").addEventListener("click", openEditGameModal);
  document.getElementById("cancelEditGameBtn").addEventListener("click", closeEditGameModal);
  document.getElementById("saveEditGameBtn").addEventListener("click", saveEditGame);
  document.getElementById("deleteGameBtn").addEventListener("click", openDeleteGameModal);
  document.getElementById("cancelDeleteGameBtn").addEventListener("click", closeDeleteGameModal);
  document.getElementById("deleteGameConfirmInput").addEventListener("input", (e) => {
    document.getElementById("confirmDeleteGameBtn").disabled = e.target.value.trim() !== state.deleteTarget;
  });
  document.getElementById("confirmDeleteGameBtn").addEventListener("click", confirmDeleteGame);
  document.getElementById("cancelGameBtn").addEventListener("click", closeAddGameModal);

  document.getElementById("browseModelBtn").addEventListener("click", async () => {
    const res = await apiPost("/api/pick_files", { kind: "model" });
    if (res.ok && res.paths.length) document.getElementById("newGameModelPath").value = res.paths[0];
  });

  document.getElementById("browseGameVideosBtn").addEventListener("click", async () => {
    const res = await apiPost("/api/pick_files", { kind: "video" });
    if (res.ok && res.paths.length) {
      state.newGameVideos = res.paths;
      document.getElementById("newGameVideoPaths").value = res.paths.join("; ");
    }
  });

  document.querySelectorAll('input[name="gameSource"]').forEach((r) =>
    r.addEventListener("change", updateGameSourceRows));

  document.getElementById("firstModelOkBtn").addEventListener("click", () => {
    document.getElementById("firstModelModal").classList.add("hidden");
  });

  document.getElementById("loadClassesBtn").addEventListener("click", async () => {
    const picked = await apiPost("/api/pick_files", { kind: "json" });
    if (!picked.ok || !picked.paths.length) return;
    const res = await apiPost("/api/extract_classes_from_json", { path: picked.paths[0] });
    if (res.ok) document.getElementById("newGameClasses").value = res.classes.join(", ");
    else showToast(res.error, "error");
  });

  document.getElementById("newGameName").addEventListener("input", updateAddGameInfo);

  document.getElementById("saveGameBtn").addEventListener("click", async () => {
    const name = document.getElementById("newGameName").value.trim();
    const source = document.querySelector('input[name="gameSource"]:checked').value;
    const modelPath = source === "model" ? document.getElementById("newGameModelPath").value.trim() : "";
    const videoPaths = source === "video" ? state.newGameVideos : [];
    const classes = document.getElementById("newGameClasses").value
      .split(",").map((c) => c.trim()).filter(Boolean);

    if (source === "model" && !modelPath) { showToast("Bitte ein YOLO-Modell (.pt) auswählen.", "warn"); return; }
    if (source === "video" && !videoPaths.length) { showToast("Bitte mindestens ein Video auswählen.", "warn"); return; }

    const res = await apiPost("/api/add_game", { name, modelPath, videoPaths, classes });
    if (res.ok) {
      applyState(res.state);
      closeAddGameModal();
      showToast(
        res.bootstrap
          ? `Spiel '${name}' angelegt. Start-Frames werden erzeugt ...`
          : `Spiel '${name}' wurde hinzugefügt.`,
        "success");
    } else {
      showToast(res.error, "error");
    }
  });

  document.getElementById("selectVideosBtn").addEventListener("click", async () => {
    const res = await apiPost("/api/pick_files", { kind: "video" });
    if (res.ok) res.paths.forEach(addVideo);
  });

  document.getElementById("clearVideosBtn").addEventListener("click", () => {
    state.videos = [];
    renderVideoList();
  });

  document.getElementById("settingsToggle").addEventListener("click", () => {
    document.getElementById("settingsBody").classList.toggle("collapsed");
    document.querySelector("#settingsToggle .chevron").classList.toggle("collapsed");
  });

  document.getElementById("applySettingsBtn").addEventListener("click", async () => {
    const values = collectSettingsValues();
    const res = await apiPost("/api/apply_settings", values);
    if (res.ok) {
      updateSettingsHeader(res.customized);
      syncCollectFrames(values.ml_collect_frames);
      showToast(`Einstellungen für '${res.game}' gespeichert.`, "success");
    } else if (res.error) showToast(res.error, "error");
    else showToast("Ungültige Felder: " + res.errors.join(", "), "error");
  });

  document.getElementById("resetSettingsBtn").addEventListener("click", async () => {
    const res = await apiPost("/api/reset_settings");
    if (!res.ok) { showToast(res.error, "error"); return; }
    renderSettings(res.settingsSchema);
    syncCollectFrames();
    updateSettingsHeader(false);
    showToast(`Einstellungen für '${state.currentGame}' auf Standard zurückgesetzt.`, "success");
  });

  // Schneiden-Buttons (aktuell ausgeblendet, siehe index.html)
  // document.getElementById("startBtn").addEventListener("click", async () => {
  //   if (!state.videos.length) { showToast("Keine Videos ausgewählt.", "warn"); return; }
  //   setBusy(true);
  //   const res = await apiPost("/api/start_processing", { videos: state.videos });
  //   if (!res.ok) { setBusy(false); showToast(res.error, "error"); }
  // });
  //
  // document.getElementById("mlPipelineBtn").addEventListener("click", async () => {
  //   if (!state.videos.length) { showToast("Keine Videos ausgewählt.", "warn"); return; }
  //   setBusy(true);
  //   const res = await apiPost("/api/run_ml_pipeline", { videos: state.videos });
  //   if (!res.ok) { setBusy(false); showToast(res.error, "error"); }
  // });

  document.getElementById("mlOnlyBtn").addEventListener("click", async () => {
    if (!state.videos.length) { showToast("Keine Videos ausgewählt.", "warn"); return; }
    const frames = parseInt(document.getElementById("mlCollectFrames").value, 10);
    if (!Number.isInteger(frames) || frames < 1) { showToast("Bitte eine gültige Frame-Anzahl eingeben.", "warn"); return; }
    setBusy(true);
    const res = await apiPost("/api/run_ml_pipeline", { videos: state.videos, mlOnly: true, collectFrames: frames });
    if (!res.ok) { setBusy(false); showToast(res.error, "error"); return; }
    syncCollectFrames(res.collectFrames);
    if (res.customized !== null && res.customized !== undefined) updateSettingsHeader(res.customized);
  });

  // FCPXML-Prozesse starten erst nach dem Benennen im Popup (bei mehreren Videos vorher: Reihenfolge-Popup)
  document.getElementById("mlPipelineFcpxmlBtn").addEventListener("click", () => startFcpxmlFlow("ml"));
  document.getElementById("exportFcpxmlBtn").addEventListener("click", () => startFcpxmlFlow("export"));

  document.getElementById("videoOrderNextBtn").addEventListener("click", confirmVideoOrder);
  document.getElementById("videoOrderCancelBtn").addEventListener("click", closeVideoOrderModal);
  document.getElementById("videoOrderSortBtn").addEventListener("click", sortVideoOrderByDate);
  document.querySelectorAll('input[name="videoOrderMode"]').forEach((r) => r.addEventListener("change", renderVideoOrder));
  document.getElementById("videoOrderModal").addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeVideoOrderModal();
  });

  document.getElementById("timelineNamesStartBtn").addEventListener("click", startFcpxmlWithNames);
  document.getElementById("timelineNamesCancelBtn").addEventListener("click", closeTimelineNamesModal);
  document.getElementById("convSuggestedBtn").addEventListener("click", () => setConvSelection("suggested"));
  document.getElementById("convSavedBtn").addEventListener("click", () => setConvSelection("saved"));
  document.getElementById("convSort").addEventListener("change", applyConvView);
  setupMlSettingsToggle();
  document.getElementById("convHideLow").addEventListener("change", applyConvView);
  document.getElementById("convSearch").addEventListener("input", applyConvView);
  document.getElementById("convUndoBtn").addEventListener("click", undoConvSelection);
  document.addEventListener("keydown", onConvKeydown);
  document.getElementById("reexportBtn").addEventListener("click", async () => {
    if (state.busy) return;
    setBusy(true);
    const res = await apiPost("/api/reexport_last");
    if (!res.ok) { setBusy(false); showToast(res.error, "error"); }
  });
  document.getElementById("feedbackImportBtn").addEventListener("click", importFeedback);
  document.getElementById("convAllBtn").addEventListener("click", () => setConvSelection("all"));
  document.getElementById("convNoneBtn").addEventListener("click", () => setConvSelection("none"));
  document.getElementById("convConfirmBtn").addEventListener("click", () => submitConversationReview(false));
  document.getElementById("convCancelBtn").addEventListener("click", () => submitConversationReview(true));
  document.getElementById("timelineNamesDefaultBtn").addEventListener("click", () => {
    document.querySelectorAll("#timelineNamesList .tn-input").forEach((inp, i) => { inp.value = tnState.defaults[i] ?? ""; });
    refreshTimelineNameNotes();
  });
  document.getElementById("timelineNamesModal").addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeTimelineNamesModal();
    else if (e.key === "Enter" && e.target.classList.contains("tn-input")) { e.preventDefault(); startFcpxmlWithNames(); }
  });

  document.getElementById("testModelBtn").addEventListener("click", openTestModelModal);
  document.getElementById("closeTestBtn").addEventListener("click", closeTestModelModal);
  document.getElementById("closeTestResultBtn").addEventListener("click", closeTestModelModal);
  document.getElementById("testAgainBtn").addEventListener("click", showTestForm);
  document.getElementById("browseTestVideoBtn").addEventListener("click", async () => {
    const res = await apiPost("/api/pick_files", { kind: "video" });
    if (res.ok && res.paths.length) document.getElementById("testVideoPath").value = res.paths[0];
  });
  document.getElementById("runTestBtn").addEventListener("click", async () => {
    const videoPath = document.getElementById("testVideoPath").value.trim();
    if (!videoPath) { showToast("Bitte ein Testvideo auswählen.", "warn"); return; }
    setBusy(true);
    const res = await apiPost("/api/test_model", {
      videoPath,
      confidence: parseFloat(document.getElementById("testConfidence").value),
      sampleEveryN: parseInt(document.getElementById("testEveryN").value, 10),
      startMinute: parseFloat(document.getElementById("testStartMinute").value) || 0,
      endMinute: parseFloat(document.getElementById("testEndMinute").value) || 0,
    });
    if (res.ok) closeTestModelModal();
    else { setBusy(false); showToast(res.error, "error"); }
  });
  document.getElementById("openTestVideoBtn").addEventListener("click", async () => {
    const res = await apiPost("/api/open_test_output", { folder: false });
    if (!res.ok) showToast(res.error, "error");
  });
  document.getElementById("openTestFolderBtn").addEventListener("click", async () => {
    const res = await apiPost("/api/open_test_output", { folder: true });
    if (!res.ok) showToast(res.error, "error");
  });

  document.getElementById("trainBtn").addEventListener("click", openTrainOverview);
  document.getElementById("trainOverviewCancelBtn").addEventListener("click", closeTrainOverview);
  document.getElementById("trainOverviewStartBtn").addEventListener("click", async () => {
    const fromScratch = document.getElementById("trainFromScratch").checked;
    closeTrainOverview();
    setBusy(true);
    const res = await apiPost("/api/run_training", { fromScratch });
    if (!res.ok) { setBusy(false); showToast(res.error, "error"); }
  });

  document.getElementById("cancelBtn").addEventListener("click", async () => {
    const res = await apiPost("/api/cancel");
    if (res.ok) {
      onStatus("Abbruch wird ausgefuehrt...");
      showToast("Abbruch angefordert.", "warn");
    } else {
      showToast(res.error, "warn");
    }
  });

  document.getElementById("reviewBtn").addEventListener("click", openReview);
  document.getElementById("backToMainBtn").addEventListener("click", showMainView);

  document.getElementById("datasetBtn").addEventListener("click", openDataset);
  document.getElementById("datasetBackBtn").addEventListener("click", showMainView);
  ["datasetSplit", "datasetClass", "datasetBoxes"].forEach((id) =>
    document.getElementById(id).addEventListener("change", () => applyDatasetFilters(true)));
  document.getElementById("datasetPrevBtn").addEventListener("click", () => datasetGo(dataset.index - 1));
  document.getElementById("datasetNextBtn").addEventListener("click", () => datasetGo(dataset.index + 1));
  document.getElementById("datasetFirstBtn").addEventListener("click", () => datasetGo(0));
  document.getElementById("datasetLastBtn").addEventListener("click", () => datasetGo(dataset.items.length - 1));
  document.getElementById("datasetJump").addEventListener("keydown", (e) => {
    if (e.key !== "Enter") return;
    const n = parseInt(e.target.value, 10);
    if (Number.isInteger(n)) datasetGo(n - 1);
  });
  document.addEventListener("keydown", onDatasetKeyDown);
  document.getElementById("datasetEditToggle").addEventListener("change", (e) => {
    e.target.blur(); // sonst schlucken die Tastenkuerzel (Pfeile, Entf, 1-9) den Fokus der Checkbox
    setDatasetEditing(e.target.checked);
  });
  document.getElementById("datasetDeleteBoxBtn").addEventListener("click", deleteSelectedBox);
  document.getElementById("datasetDeleteImageBtn").addEventListener("click", deleteDatasetImage);

  document.getElementById("acceptBtn").addEventListener("click", acceptCurrent);
  document.getElementById("rejectBtn").addEventListener("click", rejectCurrent);
  document.getElementById("deleteBoxBtn").addEventListener("click", deleteSelectedBox);
  document.getElementById("prevBtn").addEventListener("click", prevImage);
  document.getElementById("nextBtn").addEventListener("click", nextImage);

  document.addEventListener("keydown", onKeyDown);
  bindCanvasEvents();
  bindCoopEvents();
}

function onKeyDown(e) {
  if (document.getElementById("reviewView").classList.contains("hidden")) return;
  if (["INPUT", "TEXTAREA", "SELECT"].includes(e.target.tagName)) return;

  const key = e.key.toLowerCase();
  if (key === "a") acceptCurrent();
  else if (key === "d") rejectCurrent();
  else if (e.key === "Delete") deleteSelectedBox();
  else if (/^[1-9]$/.test(e.key)) {
    const idx = parseInt(e.key, 10) - 1;
    if (idx < state.classes.length) selectClass(idx);
  }
}

// ------------------------------------------------------------
// Spiele / Dropdown
// ------------------------------------------------------------

function renderGameDropdown() {
  const sel = document.getElementById("gameDropdown");
  sel.innerHTML = "";
  state.games.forEach((g) => {
    const opt = document.createElement("option");
    opt.value = g;
    opt.textContent = g;
    if (g === state.currentGame) opt.selected = true;
    sel.appendChild(opt);
  });
}

function updateReviewBadge(count) {
  document.getElementById("reviewBtn").textContent =
    count === 0 ? "🧾 Review Queue (0)" : `🧾 Review Queue (${count})`;
}

// ------------------------------------------------------------
// Add-Game-Modal
// ------------------------------------------------------------

async function openEditGameModal() {
  if (!state.currentGame) return;
  const info = await apiGet(`/api/game_info?name=${encodeURIComponent(state.currentGame)}`);
  if (!info.ok) { showToast(info.error, "error"); return; }
  state.editTarget = info.name;
  document.getElementById("editGameTitle").textContent = `Spiel bearbeiten – ${info.name}`;
  document.getElementById("editGameInfo").textContent =
    `Modell: ${info.hasModel ? "vorhanden" : "noch keins"}\n` +
    `Bilder: ${info.train} train, ${info.val} val, ${info.review} in der Review Queue`;
  document.getElementById("editGameClasses").value = info.classes.join(", ");
  document.getElementById("editGameAdaptive").checked = !!info.adaptiveThresholds;
  const st = info.stage;
  const autoTxt = st.auto_threshold <= 1 ? st.auto_threshold.toFixed(2) : "aus";
  document.getElementById("editGameAdaptiveHint").textContent =
    `An: Auto-Training und Review-Grenzen wachsen mit den gelabelten Bildern (Start <100, Aufbau <500, Reif <2000, Stabil darüber). ` +
    `Aus: deine festen ML-Einstellungen gelten. Aktuelle Stufe bei ${info.withBoxes} gelabelten Bildern: ` +
    `${st.stage} (Auto-Training ${autoTxt}, Review ab ${st.review_min.toFixed(2)}, max. ${st.max_review} Bilder pro Video).`;
  document.getElementById("editGameHint").textContent = info.classesLocked
    ? "Es gibt schon ein Modell bzw. gelabelte Bilder: Bestehende Klassen können nicht umbenannt, umsortiert " +
      "oder entfernt werden. Neue Klassen nur am Ende ergänzen (z.B. „..., neue_klasse“)."
    : "Noch keine Labels und kein Modell: Klassen können frei geändert werden.";
  document.getElementById("editGameModal").classList.remove("hidden");
}

function closeEditGameModal() {
  document.getElementById("editGameModal").classList.add("hidden");
}

async function saveEditGame() {
  const classes = document.getElementById("editGameClasses").value
    .split(",").map((c) => c.trim()).filter(Boolean);
  const res = await apiPost("/api/edit_game", {
    name: state.editTarget,
    classes,
    adaptiveThresholds: document.getElementById("editGameAdaptive").checked,
  });
  if (res.ok) {
    applyState(res.state);
    closeEditGameModal();
    showToast(`Spiel '${state.editTarget}' wurde aktualisiert.`, "success");
  } else {
    showToast(res.error, "error");
  }
}

async function openDeleteGameModal() {
  if (!state.currentGame) return;
  const info = await apiGet(`/api/game_info?name=${encodeURIComponent(state.currentGame)}`);
  if (!info.ok) { showToast(info.error, "error"); return; }
  if (info.isLast) { showToast("Das letzte Spiel kann nicht gelöscht werden.", "warn"); return; }

  state.deleteTarget = info.name;
  document.getElementById("deleteGameInfo").textContent =
    `Spiel: ${info.name}\n` +
    `Modell: ${info.hasModel ? "vorhanden" : "keins"}\n` +
    `Datensatz: ${info.train} Trainings- und ${info.val} Validierungsbilder\n` +
    `Review Queue: ${info.review} Bilder\n` +
    `Speicherplatz: ca. ${info.sizeMb} MB\n\n` +
    `Das Spiel verschwindet aus der Liste. Modell, Datensatz und Review Queue werden in den Ordner ` +
    `„_deleted_games“ im Projekt verschoben (nicht sofort unwiderruflich gelöscht).`;
  document.getElementById("deleteGameConfirmLabel").textContent =
    `Zur Bestätigung den Spielnamen eingeben: ${info.name}`;
  const input = document.getElementById("deleteGameConfirmInput");
  input.value = "";
  document.getElementById("confirmDeleteGameBtn").disabled = true;
  document.getElementById("deleteGameModal").classList.remove("hidden");
  input.focus();
}

function closeDeleteGameModal() {
  document.getElementById("deleteGameModal").classList.add("hidden");
}

async function confirmDeleteGame() {
  const name = state.deleteTarget;
  const res = await apiPost("/api/delete_game", {
    name,
    confirmName: document.getElementById("deleteGameConfirmInput").value.trim(),
  });
  if (!res.ok) { showToast(res.error, "error"); return; }

  closeDeleteGameModal();
  applyState(res.state);
  showToast(
    `Spiel '${name}' gelöscht.` + (res.trashDir ? ` Dateien liegen in: ${res.trashDir}` : ""),
    "success");
  if (res.problems && res.problems.length) showToast(res.problems.join("; "), "warn");
}

function openAddGameModal() {
  document.getElementById("newGameName").value = "";
  document.getElementById("newGameModelPath").value = "";
  document.getElementById("newGameVideoPaths").value = "";
  document.getElementById("newGameClasses").value = "";
  state.newGameVideos = [];
  document.querySelector('input[name="gameSource"][value="model"]').checked = true;
  updateGameSourceRows();
  updateAddGameInfo();
  document.getElementById("addGameModal").classList.remove("hidden");
}

function closeAddGameModal() {
  document.getElementById("addGameModal").classList.add("hidden");
}

function updateGameSourceRows() {
  const source = document.querySelector('input[name="gameSource"]:checked').value;
  document.getElementById("sourceModelRow").classList.toggle("hidden", source !== "model");
  document.getElementById("sourceVideoRow").classList.toggle("hidden", source !== "video");
}

async function openTrainOverview() {
  const o = await apiGet("/api/training_overview");
  if (!o.ok) { showToast(o.error, "error"); return; }

  const now = o.now, last = o.last;
  const esc = (s) => String(s).replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));
  const delta = (a, b) => {
    if (b === null || b === undefined) return "–";
    const d = a - b;
    return d > 0 ? `+${d}` : String(d);
  };
  const row = (label, nowVal, lastVal) =>
    `<tr><td>${esc(label)}</td><td class="num">${lastVal ?? "–"}</td><td class="num">${nowVal}</td>` +
    `<td class="num">${delta(nowVal, lastVal)}</td></tr>`;

  document.getElementById("trainOverviewTitle").textContent =
    o.firstModel ? `Erstes Modell trainieren – ${o.game}` : `Modell neu trainieren – ${o.game}`;
  document.getElementById("trainOverviewSummary").textContent = last
    ? `Letztes Training: ${o.lastTimestamp} (insgesamt ${o.trainingCount} erfasst)\n` +
      `Seit dem letzten Training: ${o.added} neue und ${o.removed} entfernte Bilder.`
    : o.firstModel
      ? "Das ist das erste Training für dieses Spiel."
      : "Für dieses Spiel ist noch kein früherer Trainingsstand erfasst – ab jetzt wird jeder Stand gespeichert, " +
        "der nächste Vergleich ist dann möglich.";

  let rows = row("Trainingsbilder", now.train, last?.train) + row("Validierungsbilder", now.val, last?.val) +
    row("Bilder gesamt", now.total, last?.total) + row("davon mit Boxen", now.with_boxes, last?.with_boxes) +
    row("Boxen gesamt", now.boxes, last?.boxes);
  const names = [...new Set([...Object.keys(now.per_class), ...Object.keys(last?.per_class ?? {})])];
  names.forEach((n) => { rows += row(`Boxen „${n}“`, now.per_class[n] ?? 0, last ? (last.per_class[n] ?? 0) : null); });
  document.getElementById("trainOverviewRows").innerHTML = rows;

  const hints = [];
  if (o.reviewPending) hints.push(`${o.reviewPending} Bilder warten noch in der Review Queue und werden NICHT mittrainiert.`);
  if (last && o.added === 0) hints.push("Keine neuen Daten seit dem letzten Training – ein erneutes Training bringt vermutlich nichts.");
  if (o.problem) hints.push(o.problem);
  const hintEl = document.getElementById("trainOverviewHint");
  hintEl.textContent = hints.join("\n");
  hintEl.classList.toggle("hidden", !hints.length);

  document.getElementById("trainOverviewStartBtn").disabled = !!o.problem;
  document.getElementById("trainFromScratch").checked = false;
  document.getElementById("trainOverviewModal").classList.remove("hidden");
}

function closeTrainOverview() {
  document.getElementById("trainOverviewModal").classList.add("hidden");
}

function openTestModelModal() {
  document.getElementById("testModelGameInfo").textContent =
    `Spiel: ${state.currentGame}\nModell: ${state.modelPath || "-"}`;
  const confInput = document.querySelector('#settingsBody [data-attr="yolo_confidence"]');
  if (confInput && confInput.value) document.getElementById("testConfidence").value = confInput.value;
  showTestForm();
  document.getElementById("testModelModal").classList.remove("hidden");
}

function closeTestModelModal() {
  document.getElementById("testModelModal").classList.add("hidden");
}

function showTestForm() {
  document.getElementById("testModelForm").classList.remove("hidden");
  document.getElementById("testModelResult").classList.add("hidden");
}

function onModelTestResult(r) {
  const pct = (a, b) => (b ? ((a / b) * 100).toFixed(0) : "0");
  const rangeText = (r.startMinute > 0 || r.endMinute > 0)
    ? `Getesteter Bereich: ${r.startMinute.toFixed(1)} - ${r.endMinute.toFixed(1)} min\n` : "";
  document.getElementById("testResultSummary").textContent =
    `Spiel: ${r.game}\n` +
    rangeText +
    `Geprüfte Frames: ${r.framesChecked} (jeder ${r.sampleEveryN}., Mindest-Konfidenz ${r.confidence})\n` +
    `Frames mit Erkennung: ${r.framesWithDetection} (${pct(r.framesWithDetection, r.framesChecked)} %)\n` +
    `Erkennungen gesamt: ${r.detections}, Ø Konfidenz: ${r.avgConfidence.toFixed(2)}\n` +
    (r.firstTimes.length ? `Erste Erkennungen bei: ${r.firstTimes.map((t) => t + "s").join(", ")}\n` : "") +
    `Test-Video: ${r.outputPath}`;

  const esc = (s) => String(s).replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));
  document.getElementById("testResultClasses").innerHTML = r.classes.length
    ? r.classes.map((c) =>
        `<tr><td>${esc(c.name)}</td><td class="num">${c.count}</td>` +
        `<td class="hint">Ø ${c.avg.toFixed(2)} (min ${c.min.toFixed(2)}, max ${c.max.toFixed(2)})</td></tr>`).join("")
    : `<tr><td colspan="3" class="hint">Keine Erkennungen. Konfidenz senken oder anderes Video testen.</td></tr>`;
  document.getElementById("testResultBuckets").innerHTML = r.buckets.map((b) =>
    `<tr><td>${esc(b.label)}</td><td class="num">${b.count}</td><td></td></tr>`).join("");

  document.getElementById("testModelForm").classList.add("hidden");
  document.getElementById("testModelResult").classList.remove("hidden");
  document.getElementById("testModelModal").classList.remove("hidden");
}

function onFirstModelReady({ game, modelPath, versionsDir }) {
  document.getElementById("firstModelInfo").textContent =
    `Das erste Modell für '${game}' wurde trainiert und gespeichert.\n\n` +
    `Modell:  ${modelPath}\n` +
    `Trainingsläufe (Kurven, Metriken, weitere Gewichte):  ${versionsDir}\n\n` +
    `Ab jetzt läuft alles wie gewohnt: Video auswählen, ML Pipeline + FCPXML starten, ` +
    `Review Queue labeln und bei Bedarf neu trainieren.`;
  document.getElementById("firstModelModal").classList.remove("hidden");
}

function updateAddGameInfo() {
  const name = document.getElementById("newGameName").value.trim() || "<Spielname>";
  document.getElementById("newGamePathsInfo").textContent =
    "Wird angelegt unter:\n" +
    `  Modell:        models/${name}/current.pt\n` +
    `  Dataset:       datasets/${name}\n` +
    `  Review-Queue:  review_queue/${name}`;
}

// ------------------------------------------------------------
// Video-Liste
// ------------------------------------------------------------

function addVideo(path) {
  if (!state.videos.includes(path)) {
    state.videos.push(path);
    renderVideoList();
  }
}

function renderVideoList() {
  const ul = document.getElementById("videoList");
  ul.innerHTML = "";
  state.videos.forEach((v, i) => {
    const name = v.split(/[\\/]/).pop();

    const li = document.createElement("li");
    li.className = "video-item";
    li.title = v;

    const img = document.createElement("img");
    img.loading = "lazy";
    img.alt = name;
    img.src = `/api/video_thumb?path=${encodeURIComponent(v)}`;
    img.addEventListener("error", () => li.classList.add("no-thumb"));
    li.appendChild(img);

    const fallback = document.createElement("div");
    fallback.className = "video-fallback";
    fallback.textContent = "🎬";
    li.appendChild(fallback);

    const caption = document.createElement("div");
    caption.className = "video-caption";
    caption.textContent = name;
    li.appendChild(caption);

    const rm = document.createElement("button");
    rm.textContent = "✕";
    rm.className = "video-remove";
    rm.title = "Aus der Liste entfernen";
    rm.addEventListener("click", () => {
      state.videos.splice(i, 1);
      renderVideoList();
    });
    li.appendChild(rm);

    ul.appendChild(li);
  });
}

// ------------------------------------------------------------
// Popup "Timelines benennen": ein Eingabefeld pro Video, vorbelegt mit dem Standard-Namensformat
// ------------------------------------------------------------

const tnState = { kind: null, videos: [], combine: false, defaults: [], timer: null, token: 0 };

// Einstieg der FCPXML-Buttons: bei mehreren Videos zuerst die Reihenfolge bestaetigen
async function startFcpxmlFlow(kind) {
  if (state.busy) return;
  if (!state.videos.length) { showToast("Keine Videos ausgewählt.", "warn"); return; }
  if (state.videos.length === 1) { openTimelineNamesModal(kind); return; }
  await openVideoOrderModal(kind);
}

async function openTimelineNamesModal(kind, videosInOrder = null, combine = false) {
  if (state.busy) return;
  if (!state.videos.length) { showToast("Keine Videos ausgewählt.", "warn"); return; }

  const videos = videosInOrder ? [...videosInOrder] : [...state.videos];
  const res = await apiPost("/api/timeline_names", { videos, combine });
  if (!res.ok) { showToast(res.error || "Namen konnten nicht berechnet werden.", "error"); return; }

  Object.assign(tnState, { kind, videos, combine, defaults: res.defaults, eventClasses: res.eventClasses || [] });
  document.getElementById("timelineNamesHint").textContent = combine
    ? "Name der gemeinsamen Timeline, ohne Endung. Er gilt für die FCPXML und ihre Log-Dateien und ist auch der Timeline-Name in DaVinci Resolve."
    : "Dateiname je Video, ohne Endung. Er gilt für die FCPXML und ihre Log-Dateien und ist auch der Timeline-Name in DaVinci Resolve.";
  renderTimelineEventChoices();
  const list = document.getElementById("timelineNamesList");
  list.innerHTML = "";
  // Gemeinsame Timeline: eine Zeile mit allen Videos, sonst eine Zeile je Video
  const rows = combine ? [videos] : videos.map((v) => [v]);
  rows.forEach((group, i) => {
    const row = document.createElement("div");
    row.className = "tn-row";

    const img = document.createElement("img");
    img.className = "tn-thumb";
    img.alt = "";
    img.src = `/api/video_thumb?path=${encodeURIComponent(group[0])}`;
    img.addEventListener("error", () => img.classList.add("no-thumb"));
    row.appendChild(img);

    const main = document.createElement("div");
    main.className = "tn-main";
    const label = document.createElement("div");
    label.className = "tn-video";
    label.textContent = group.map((v, n) => `${group.length > 1 ? `${n + 1}. ` : ""}${v.split(/[\\/]/).pop()}`).join("  →  ");
    const input = document.createElement("input");
    input.type = "text";
    input.className = "tn-input";
    input.maxLength = 110;
    input.autocomplete = "off";
    input.spellcheck = false;
    input.value = res.defaults[i];
    input.addEventListener("input", refreshTimelineNameNotes);
    const note = document.createElement("div");
    note.className = "tn-note";
    main.append(label, input, note);
    row.appendChild(main);
    list.appendChild(row);
  });

  document.getElementById("timelineNamesModal").classList.remove("hidden");
  const first = list.querySelector(".tn-input");
  if (first) { first.focus(); first.select(); }
  refreshTimelineNameNotes();
}

function closeTimelineNamesModal() {
  document.getElementById("timelineNamesModal").classList.add("hidden");
}

// ------------------------------------------------------------
// Popup "Gespraeche auswaehlen" (Gespraechsmodus, Beta): Themen + Saetze vor der finalen Timeline
// ------------------------------------------------------------

const convState = {
  topics: [], hasEvents: false, saved: null,   // topics: [{data, box, details, summary, count, sentences: [{data, box, row, textEl}]}]
  undo: [], lastState: null, anchor: null, cursor: null, estimateSeq: 0, estimateTimer: null,
  token: 0, submitting: false,   // token: zaehlt geoeffnete Dialoge (verhindert, dass eine alte Antwort einen neuen Dialog schliesst)
};

// ---- Auswahl-Zustand: Rueckgaengig ----

function convSnapshot() {
  return convState.topics.map((t) => t.sentences.map((s) => (s.box.checked ? "1" : "0")).join("")).join("|");
}

function convRestore(snapshot) {
  const parts = snapshot.split("|");
  convState.topics.forEach((t, i) => {
    t.sentences.forEach((s, j) => {
      const on = parts[i][j] === "1";
      s.box.checked = on;
      s.row.classList.toggle("off", !on);
    });
    refreshConvTopic(t);
  });
}

// Jede Aenderung der Auswahl laeuft hier durch: Undo-Stand merken, Zusammenfassung + Laengen-Schaetzung aktualisieren
function afterSelectionChange() {
  const snap = convSnapshot();
  if (convState.lastState !== null && snap !== convState.lastState) {
    convState.undo.push(convState.lastState);
    if (convState.undo.length > 100) convState.undo.shift();
  }
  convState.lastState = snap;
  document.getElementById("convUndoBtn").disabled = convState.undo.length === 0;
  updateConvSummary();
  applyConvView();
  scheduleConvEstimate();
}

function undoConvSelection() {
  if (!convState.undo.length) return;
  const snap = convState.undo.pop();
  convRestore(snap);
  convState.lastState = snap;
  document.getElementById("convUndoBtn").disabled = convState.undo.length === 0;
  updateConvSummary();
  applyConvView();
  scheduleConvEstimate();
}

// ---- Laenge nach Jump-Cuts (Server rechnet mit derselben Logik wie der Export) ----

function convSelectionPayload() {
  const selected = {};
  convState.topics.forEach((t) => {
    selected[t.data.id] = t.sentences.filter((s) => s.box.checked).map((s) => s.data.id);
  });
  return selected;
}

function scheduleConvEstimate() {
  clearTimeout(convState.estimateTimer);
  const seq = ++convState.estimateSeq;
  convState.estimateTimer = setTimeout(async () => {
    const res = await apiPost("/api/conversation_estimate", { selected: convSelectionPayload() });
    if (seq !== convState.estimateSeq) return;  // neuere Auswahl ist schon unterwegs
    const el = document.getElementById("convEstimate");
    el.textContent = res.ok ? `≈ ${formatClock(res.seconds)} nach Jump-Cuts (${res.clips} Clips)` : "";
  }, 350);
}

// ---- Vorhoeren ----

const convAudio = new Audio();
let convPlayingBtn = null;

function stopConvAudio() {
  convAudio.pause();
  if (convPlayingBtn) { convPlayingBtn.textContent = "▶"; convPlayingBtn.classList.remove("playing"); }
  convPlayingBtn = null;
}

function playConvSnippet(btn, start, end) {
  const wasThis = convPlayingBtn === btn;
  stopConvAudio();
  if (wasThis) return;
  convPlayingBtn = btn;
  btn.textContent = "…";
  btn.classList.add("playing");
  convAudio.src = `/api/conversation_audio?start=${encodeURIComponent(start)}&end=${encodeURIComponent(end)}`;
  convAudio.onplaying = () => { if (convPlayingBtn === btn) btn.textContent = "⏸"; };
  convAudio.onended = () => { if (convPlayingBtn === btn) stopConvAudio(); };
  convAudio.onerror = () => {
    if (convPlayingBtn === btn) { stopConvAudio(); showToast("Vorhören nicht möglich (ffmpeg/Audiospur?).", "warn"); }
  };
  convAudio.play().catch(() => {});
}

function makeConvPlayBtn(start, end, title) {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "conv-play";
  btn.textContent = "▶";
  btn.title = title;
  btn.addEventListener("click", (e) => {
    e.preventDefault();  // kein Auf-/Zuklappen bzw. Anhaken durch den umgebenden Eintrag
    e.stopPropagation();
    playConvSnippet(btn, start, end);
  });
  return btn;
}

// ---- Benachrichtigung, wenn der Dialog wartet und der Tab im Hintergrund ist ----

let convTitleTimer = null;
const convBaseTitle = document.title;

function stopConvNotify() {
  clearInterval(convTitleTimer);
  convTitleTimer = null;
  document.title = convBaseTitle;
}

function notifyConvWaiting() {
  if (!document.hidden && document.hasFocus()) return;
  try {
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    [0, 0.22].forEach((delay) => {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.frequency.value = 880;
      gain.gain.value = 0.08;
      osc.connect(gain).connect(ctx.destination);
      osc.start(ctx.currentTime + delay);
      osc.stop(ctx.currentTime + delay + 0.15);
    });
  } catch (e) { /* Ton ist nur ein Extra */ }
  clearInterval(convTitleTimer);
  let on = false;
  convTitleTimer = setInterval(() => {
    on = !on;
    document.title = on ? "🔔 Auswahl wartet!" : convBaseTitle;
  }, 900);
}

window.addEventListener("focus", stopConvNotify);
document.addEventListener("visibilitychange", () => { if (!document.hidden) stopConvNotify(); });

// ---- Tastatur: Cursor ueber sichtbare Themen/Saetze ----

function convCursorItems() {
  const items = [];
  convState.topics.forEach((t) => {
    if (t.details.classList.contains("conv-hidden")) return;
    items.push({ kind: "topic", t, el: t.summary });
    if (t.details.open) {
      t.sentences.forEach((s) => { if (!s.row.classList.contains("conv-hidden")) items.push({ kind: "sentence", t, s, el: s.row }); });
    }
  });
  // in DOM-Reihenfolge (Sortierung kann von der Erzeugungsreihenfolge abweichen)
  const order = [...document.querySelectorAll("#convTopicList summary, #convTopicList .conv-sentence")];
  return items.sort((a, b) => order.indexOf(a.el) - order.indexOf(b.el));
}

function setConvCursor(item) {
  document.querySelectorAll("#convTopicList .conv-cursor").forEach((el) => el.classList.remove("conv-cursor"));
  convState.cursor = item ? item.el : null;
  if (item) {
    item.el.classList.add("conv-cursor");
    item.el.scrollIntoView({ block: "nearest" });
  }
}

function moveConvCursor(delta) {
  const items = convCursorItems();
  if (!items.length) return;
  const idx = items.findIndex((it) => it.el === convState.cursor);
  setConvCursor(items[idx === -1 ? 0 : Math.max(0, Math.min(items.length - 1, idx + delta))]);
}

function currentConvItem() {
  return convCursorItems().find((it) => it.el === convState.cursor) || null;
}

function toggleConvItem(item) {
  if (item.kind === "sentence") {
    item.s.box.checked = !item.s.box.checked;
    item.s.row.classList.toggle("off", !item.s.box.checked);
    refreshConvTopic(item.t);
  } else {
    const on = !(item.t.box.checked);
    item.t.sentences.forEach((s) => { s.box.checked = on; s.row.classList.toggle("off", !on); });
    refreshConvTopic(item.t);
  }
  afterSelectionChange();
}

function onConvKeydown(e) {
  if (document.getElementById("conversationReviewModal").classList.contains("hidden")) return;
  const typing = e.target.matches && e.target.matches("input[type='search'], select");
  const mod = e.ctrlKey || e.metaKey;

  if (mod && e.key === "Enter") { e.preventDefault(); submitConversationReview(false); return; }
  if (mod && e.key.toLowerCase() === "z" && !typing) { e.preventDefault(); undoConvSelection(); return; }
  if (e.key === "Escape" && e.target.id === "convSearch") {
    e.target.value = "";
    e.target.blur();
    applyConvView();
    return;
  }
  if (typing) {
    if (e.key === "ArrowDown") { e.preventDefault(); e.target.blur(); moveConvCursor(1); }
    return;
  }
  // Fokus auf einem Haken/Knopf in der Liste wuerde Leertaste/Enter doppelt ausloesen
  if (e.target.closest && e.target.closest("#convTopicList") && e.target !== e.currentTarget) e.target.blur();
  if (e.key === "/") { e.preventDefault(); document.getElementById("convSearch").focus(); return; }

  const item = currentConvItem();
  switch (e.key) {
    case "ArrowDown": e.preventDefault(); moveConvCursor(1); break;
    case "ArrowUp": e.preventDefault(); moveConvCursor(-1); break;
    case " ": if (item) { e.preventDefault(); toggleConvItem(item); } break;
    case "ArrowRight":
      if (item && item.kind === "topic") { e.preventDefault(); item.t.details.open = true; }
      break;
    case "ArrowLeft":
      if (item && item.kind === "sentence") { e.preventDefault(); setConvCursor({ el: item.t.summary }); }
      else if (item && item.kind === "topic") { e.preventDefault(); item.t.details.open = false; }
      break;
    case "Enter":
      if (item && item.kind === "topic") { e.preventDefault(); item.t.details.open = !item.t.details.open; }
      break;
    case "p": case "P":
      if (item) {
        e.preventDefault();
        const btn = item.el.querySelector(".conv-play");
        if (btn) btn.click();
      }
      break;
    default: break;
  }
}

function convSentenceSeconds(s) {
  return Math.max(0, s.data.end - s.data.start);
}

// "kill ×2" je Klasse; abgedeckte Events (liegen in einem Gameplay-Clip) sind gedimmt
function makeConvEventChips(events) {
  const wrap = document.createElement("div");
  wrap.className = "conv-events";
  const groups = new Map();
  events.forEach((ev) => {
    const key = `${ev.c}|${ev.covered}`;
    if (!groups.has(key)) groups.set(key, { c: ev.c, covered: ev.covered, times: [] });
    groups.get(key).times.push(ev.t);
  });
  groups.forEach((g) => {
    const chip = document.createElement("span");
    chip.className = "conv-ev" + (g.covered ? " covered" : " lost");
    chip.textContent = `🎯 ${g.c}${g.times.length > 1 ? ` ×${g.times.length}` : ""}`;
    chip.title = (g.covered
      ? "Bleibt auch ohne diesen Satz erhalten (liegt in einem Gameplay-Clip). "
      : "Fällt weg, wenn dieser Satz nicht gewählt wird (kein Gameplay-Clip deckt es ab). ")
      + "Zeiten: " + g.times.map(formatClock).join(", ");
    wrap.appendChild(chip);
  });
  return wrap;
}

function convEventCounts(sentences) {
  let total = 0, lost = 0;
  sentences.forEach((s) => s.data.events.forEach((ev) => { total += 1; if (!ev.covered) lost += 1; }));
  return { total, lost };
}

function updateConvSummary() {
  let topics = 0, sentences = 0, seconds = 0, kept = 0, dropped = 0, droppedSuggested = 0;
  convState.topics.forEach((t) => {
    t.sentences.forEach((s) => {
      s.data.events.forEach((ev) => {
        if (s.box.checked) kept += 1;
        else if (!ev.covered) dropped += 1;
      });
    });
    const picked = t.sentences.filter((s) => s.box.checked);
    if (picked.length) topics += 1;
    else if (t.data.suggested) droppedSuggested += 1;
    sentences += picked.length;
    picked.forEach((s) => { seconds += convSentenceSeconds(s); });
  });
  let text = `${topics} Themen, ${sentences} Sätze ausgewählt (ca. ${formatClock(seconds)} Sprechzeit)`;
  if (convState.hasEvents) text += `  ·  🎯 ${kept} Events enthalten, ${dropped} fallen weg`;
  if (droppedSuggested) text += `  ·  ${droppedSuggested} Vorschläge abgewählt`;
  const el = document.getElementById("convSummary");
  el.textContent = text;
  el.classList.toggle("warn", convState.hasEvents && dropped > 0);
}

function refreshConvTopic(t) {
  const picked = t.sentences.filter((s) => s.box.checked).length;
  t.box.checked = picked === t.sentences.length && picked > 0;
  t.box.indeterminate = picked > 0 && picked < t.sentences.length;
  t.details.classList.toggle("off", picked === 0);
  t.count.textContent = `${picked}/${t.sentences.length} Sätze`;
}

function setConvSelection(mode) {
  convState.topics.forEach((t) => {
    const savedIds = convState.saved ? convState.saved.selection[String(t.data.id)] : null;
    t.sentences.forEach((s) => {
      let on = false;
      if (mode === "all") on = true;
      else if (mode === "suggested") on = !!t.data.suggested;
      else if (mode === "saved") on = !!savedIds && savedIds.includes(s.data.id);
      s.box.checked = on;
      s.row.classList.toggle("off", !on);
    });
    refreshConvTopic(t);
  });
  afterSelectionChange();
}

// Sortierung, Suche und "Fuellstoff ausblenden". Ausgeblendet werden nur Themen unter der Vorschlags-Schwelle,
// die aktuell NICHT angehakt sind - angehakte Themen bleiben immer sichtbar. Bei aktiver Suche bleiben nur
// Themen/Saetze mit Treffer sichtbar (Themen mit Treffer klappen auf).
function applyConvView() {
  const list = document.getElementById("convTopicList");
  const bySort = document.getElementById("convSort").value;
  const hideLow = document.getElementById("convHideLow").checked;
  const query = document.getElementById("convSearch").value.trim().toLowerCase();
  const ordered = [...convState.topics];
  if (bySort === "score") ordered.sort((a, b) => b.data.score - a.data.score || a.data.start - b.data.start);
  else ordered.sort((a, b) => a.data.start - b.data.start);

  let hidden = 0;
  ordered.forEach((t) => {
    let hide = false;
    if (query) {
      const titleHit = (t.data.title + " " + t.data.reason).toLowerCase().includes(query);
      let anyHit = false;
      t.sentences.forEach((s) => {
        const hit = s.data.text.toLowerCase().includes(query);
        s.row.classList.toggle("conv-hidden", !hit && !titleHit);
        s.row.classList.toggle("conv-match", hit);
        anyHit = anyHit || hit;
      });
      hide = !titleHit && !anyHit;
      if (anyHit) t.details.open = true;
    } else {
      t.sentences.forEach((s) => { s.row.classList.remove("conv-hidden", "conv-match"); });
      const anyChecked = t.sentences.some((s) => s.box.checked);
      hide = hideLow && !t.data.suggested && !anyChecked;
    }
    t.details.classList.toggle("conv-hidden", hide);
    if (hide) hidden += 1;
    list.appendChild(t.details);
  });
  document.getElementById("convHiddenInfo").textContent = hidden ? `${hidden} Themen ausgeblendet` : "";
}

function openConversationReview(items) {
  const list = document.getElementById("convTopicList");
  list.innerHTML = "";
  stopConvAudio();
  clearTimeout(convState.estimateTimer);
  convState.token += 1;
  convState.topics = [];
  convState.undo = [];
  convState.lastState = null;
  convState.anchor = null;
  convState.cursor = null;
  convState.hasEvents = !!items.has_events;
  convState.saved = items.saved || null;
  document.getElementById("convSearch").value = "";
  document.getElementById("convEstimate").textContent = "";

  items.topics.forEach((topic) => {
    const details = document.createElement("details");
    details.className = "conv-topic";

    const summary = document.createElement("summary");
    const box = document.createElement("input");
    box.type = "checkbox";
    const head = document.createElement("div");
    const title = document.createElement("span");
    title.className = "conv-title";
    title.textContent = topic.title;
    const badge = document.createElement("span");
    badge.className = "conv-badge" + (topic.suggested ? " suggest" : "");
    badge.textContent = `Score ${topic.score}${topic.suggested ? " · Vorschlag" : ""}`;
    head.append(title, badge);
    const meta = document.createElement("div");
    meta.className = "conv-meta";
    const count = document.createElement("span");
    meta.append(`${formatClock(topic.start)} – ${formatClock(topic.end)}  ·  Humor ${topic.humor} · Interesse ${topic.interest}  ·  `, count);
    meta.append(" ", makeConvPlayBtn(topic.start, Math.min(topic.end, topic.start + 60),
      "Thema vorhören (die ersten 60 Sekunden, Taste P)"));
    const reason = document.createElement("div");
    reason.className = "conv-reason";
    reason.textContent = topic.reason;
    summary.append(box, head, meta, reason);
    if (convState.hasEvents) {
      const all = convEventCounts(topic.sentences.map((s) => ({ data: s })));
      const evLine = document.createElement("div");
      evLine.className = "conv-reason";
      const byClass = {};
      topic.sentences.forEach((s) => s.events.forEach((ev) => { byClass[ev.c] = (byClass[ev.c] || 0) + 1; }));
      const classText = Object.entries(byClass).map(([c, n]) => `${c} ${n}`).join(", ");
      evLine.textContent = all.total
        ? `🎯 ${all.total} Events (${classText}) – ${all.lost} davon nur hier, ${all.total - all.lost} auch in Gameplay-Clips`
        : "🎯 keine Events in diesem Thema";
      summary.appendChild(evLine);
    }

    const body = document.createElement("div");
    body.className = "conv-sentences";
    const entry = { data: topic, box, details, summary, count, sentences: [] };
    summary.addEventListener("click", () => setConvCursor({ el: summary }));

    topic.sentences.forEach((sentence) => {
      const row = document.createElement("label");
      row.className = "conv-sentence";
      const sBox = document.createElement("input");
      sBox.type = "checkbox";
      const time = document.createElement("span");
      time.className = "conv-time";
      time.textContent = formatClock(sentence.start);
      const textWrap = document.createElement("div");
      const text = document.createElement("span");
      text.textContent = sentence.text;
      textWrap.appendChild(text);
      if (sentence.events.length) textWrap.appendChild(makeConvEventChips(sentence.events));
      row.append(sBox, time, textWrap,
        makeConvPlayBtn(sentence.start, sentence.end + 0.3, "Satz vorhören (Taste P)"));
      body.appendChild(row);

      const s = { data: sentence, box: sBox, row };
      entry.sentences.push(s);
      sBox.addEventListener("click", (e) => {
        setConvCursor({ el: row });
        // Shift+Klick: alle Saetze zwischen dem zuletzt angeklickten und diesem uebernehmen den neuen Zustand
        if (e.shiftKey && convState.anchor && convState.anchor !== s) {
          const flat = convState.topics
            .filter((t) => !t.details.classList.contains("conv-hidden"))
            .flatMap((t) => t.sentences.filter((x) => !x.row.classList.contains("conv-hidden")));
          const a = flat.indexOf(convState.anchor), b = flat.indexOf(s);
          if (a !== -1 && b !== -1) {
            flat.slice(Math.min(a, b), Math.max(a, b) + 1).forEach((x) => {
              x.box.checked = sBox.checked;
              x.row.classList.toggle("off", !sBox.checked);
            });
            convState.topics.forEach(refreshConvTopic);
          }
        }
        convState.anchor = s;
      });
      sBox.addEventListener("change", () => {
        row.classList.toggle("off", !sBox.checked);
        refreshConvTopic(entry);
        afterSelectionChange();
      });
    });

    box.addEventListener("change", () => {
      entry.sentences.forEach((s) => {
        s.box.checked = box.checked;
        s.row.classList.toggle("off", !box.checked);
      });
      refreshConvTopic(entry);
      afterSelectionChange();
    });

    details.append(summary, body);
    list.appendChild(details);
    convState.topics.push(entry);
  });

  const pos = items.position && items.position.total > 1 ? `Video ${items.position.index} von ${items.position.total} – ` : "";
  document.getElementById("convReviewHint").textContent =
    `${pos}${items.video}: ${items.topics.length} Themen gefunden. Hake an, was in die Timeline soll – ganze Themen oder einzelne ` +
    `Sätze (Thema aufklappen). Die Jump-Cuts werden nur über die gewählten Sätze gelegt.` +
    (convState.saved ? ` Deine gespeicherte Auswahl vom ${convState.saved.saved_at} ist vorausgewählt.` : "");

  document.getElementById("convSavedBtn").classList.toggle("hidden", !convState.saved);
  document.getElementById("convSort").value = "time";
  const hideLow = document.getElementById("convHideLow");
  hideLow.checked = false;
  hideLow.disabled = items.threshold === null || items.threshold === undefined;
  document.getElementById("convHideLowText").textContent = hideLow.disabled
    ? "Themen unter der Vorschlags-Schwelle ausblenden"
    : `Themen unter Score ${Math.round(items.threshold)} ausblenden (angehakte bleiben sichtbar)`;

  setConvSelection(convState.saved ? "saved" : "suggested");
  document.getElementById("convUndoBtn").disabled = true;
  document.getElementById("conversationReviewModal").classList.remove("hidden");
  syncBusyOverlay();
  const first = convCursorItems()[0];
  if (first) setConvCursor(first);
  notifyConvWaiting();
}

function closeConversationReview() {
  document.getElementById("conversationReviewModal").classList.add("hidden");
  stopConvAudio();
  stopConvNotify();
  clearTimeout(convState.estimateTimer);
  convState.topics = [];
  syncBusyOverlay();
}

async function submitConversationReview(cancel) {
  if (convState.submitting) return;  // Doppelklick / Strg+Enter waehrend die Antwort noch unterwegs ist
  convState.submitting = true;
  const token = convState.token;
  try {
    const res = await apiPost("/api/conversation_review", { selected: convSelectionPayload(), cancel });
    if (!res.ok) { showToast(res.error || "Auswahl konnte nicht gesendet werden.", "error"); return; }
    // Der Server schickt den Dialog fuer das naechste Video oft schon, bevor diese Antwort ankommt - dann
    // ist inzwischen ein neuer Dialog offen und darf nicht mitgeschlossen werden.
    if (convState.token === token) closeConversationReview();
  } finally {
    convState.submitting = false;
  }
}

// ------------------------------------------------------------
// Popup "Reihenfolge der Videos": nur bei mehreren Videos, vor dem Benennen
// ------------------------------------------------------------

const ovState = { kind: null, items: [], mismatch: null, dragIdx: null };

function videoOrderCombine() {
  return document.querySelector('input[name="videoOrderMode"]:checked').value === "combine";
}

async function openVideoOrderModal(kind) {
  const res = await apiPost("/api/video_info", { videos: [...state.videos] });
  if (!res.ok) { showToast(res.error || "Video-Infos konnten nicht gelesen werden.", "error"); return; }
  Object.assign(ovState, { kind, items: res.videos, mismatch: res.mismatch, dragIdx: null });
  document.querySelector('input[name="videoOrderMode"][value="combine"]').checked = true;
  renderVideoOrder();
  document.getElementById("videoOrderModal").classList.remove("hidden");
}

function closeVideoOrderModal() {
  document.getElementById("videoOrderModal").classList.add("hidden");
}

function moveVideoOrderItem(from, to) {
  if (from === to || from < 0 || to < 0 || from >= ovState.items.length || to >= ovState.items.length) return;
  const [item] = ovState.items.splice(from, 1);
  ovState.items.splice(to, 0, item);
  renderVideoOrder();
}

// Aelteste Aufnahme zuerst; Videos ohne Datum ans Ende (stabile Sortierung)
function sortVideoOrderByDate() {
  ovState.items.sort((a, b) => (a.created ?? Infinity) - (b.created ?? Infinity));
  renderVideoOrder();
}

function renderVideoOrder() {
  const combine = videoOrderCombine();
  const list = document.getElementById("videoOrderList");
  list.innerHTML = "";
  list.classList.toggle("vo-list-disabled", !combine);
  document.getElementById("videoOrderSortBtn").disabled = !combine;

  ovState.items.forEach((item, i) => {
    const row = document.createElement("div");
    row.className = "vo-row";
    row.draggable = combine;

    const pos = document.createElement("div");
    pos.className = "vo-pos";
    pos.textContent = String(i + 1);

    const img = document.createElement("img");
    img.className = "tn-thumb";
    img.alt = "";
    img.draggable = false;
    img.src = `/api/video_thumb?path=${encodeURIComponent(item.path)}`;
    img.addEventListener("error", () => img.classList.add("no-thumb"));

    const main = document.createElement("div");
    const name = document.createElement("div");
    name.className = "vo-name";
    name.textContent = item.name;
    name.title = item.path;
    const meta = document.createElement("div");
    meta.className = "vo-meta";
    if (item.error) {
      meta.classList.add("error");
      meta.textContent = `⚠ ${item.error}`;
    } else {
      const parts = [formatClock(item.duration), item.format];
      if (item.created) parts.push(new Date(item.created * 1000).toLocaleString("de-DE", { dateStyle: "short", timeStyle: "short" }));
      meta.textContent = parts.join("  ·  ");
    }
    main.append(name, meta);

    const buttons = document.createElement("div");
    buttons.className = "vo-buttons";
    const up = document.createElement("button");
    up.textContent = "▲";
    up.title = "Nach oben";
    up.disabled = !combine || i === 0;
    up.addEventListener("click", () => moveVideoOrderItem(i, i - 1));
    const down = document.createElement("button");
    down.textContent = "▼";
    down.title = "Nach unten";
    down.disabled = !combine || i === ovState.items.length - 1;
    down.addEventListener("click", () => moveVideoOrderItem(i, i + 1));
    buttons.append(up, down);

    row.append(pos, img, main, buttons);

    if (combine) {
      row.addEventListener("dragstart", (e) => {
        ovState.dragIdx = i;
        row.classList.add("dragging");
        e.dataTransfer.effectAllowed = "move";
        e.dataTransfer.setData("text/plain", String(i));
      });
      row.addEventListener("dragend", () => {
        ovState.dragIdx = null;
        list.querySelectorAll(".vo-row").forEach((r) => r.classList.remove("dragging", "drop-before", "drop-after"));
      });
      row.addEventListener("dragover", (e) => {
        if (ovState.dragIdx === null) return;
        e.preventDefault();
        const rect = row.getBoundingClientRect();
        const after = e.clientY > rect.top + rect.height / 2;
        row.classList.toggle("drop-after", after);
        row.classList.toggle("drop-before", !after);
      });
      row.addEventListener("dragleave", () => row.classList.remove("drop-before", "drop-after"));
      row.addEventListener("drop", (e) => {
        e.preventDefault();
        const from = ovState.dragIdx;
        if (from === null) return;
        const after = row.classList.contains("drop-after");
        // Zielindex nach dem Entfernen des gezogenen Elements
        let to = i + (after ? 1 : 0);
        if (from < to) to -= 1;
        ovState.dragIdx = null;
        moveVideoOrderItem(from, to);
      });
    }
    list.appendChild(row);
  });

  const unreadable = ovState.items.some((it) => it.error);
  const blocked = combine && (ovState.mismatch || unreadable);
  const warning = document.getElementById("videoOrderWarning");
  warning.classList.toggle("hidden", !blocked);
  if (blocked) {
    warning.textContent = (ovState.mismatch || "Mindestens ein Video konnte nicht gelesen werden.")
      + "\n\nWähle „Einzelne Timelines“ oder entferne die abweichenden Videos aus der Liste.";
  }
  document.getElementById("videoOrderNextBtn").disabled = !!blocked;
}

function confirmVideoOrder() {
  const combine = videoOrderCombine();
  const paths = ovState.items.map((it) => it.path);
  closeVideoOrderModal();
  if (combine) {
    state.videos = paths;
    renderVideoList();
  }
  openTimelineNamesModal(ovState.kind, combine ? paths : null, combine);
}

// Eine Checkbox je YOLO-Event-Klasse des Spiels, alle vorausgewaehlt
function renderTimelineEventChoices() {
  const box = document.getElementById("timelineEventsBox");
  const list = document.getElementById("timelineEventsList");
  list.innerHTML = "";
  box.classList.toggle("hidden", !tnState.eventClasses.length);
  tnState.eventClasses.forEach((name) => {
    const label = document.createElement("label");
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = true;
    cb.value = name;
    label.append(cb, document.createTextNode(name));
    list.appendChild(label);
  });
}

// Zeigt je Zeile den tatsaechlichen Dateinamen (nach Bereinigung) und warnt vor dem Ueberschreiben vorhandener Dateien
function refreshTimelineNameNotes() {
  clearTimeout(tnState.timer);
  tnState.timer = setTimeout(async () => {
    const inputs = [...document.querySelectorAll("#timelineNamesList .tn-input")];
    if (!inputs.length) return;
    const token = ++tnState.token;
    const res = await apiPost("/api/timeline_names", {
      videos: tnState.videos,
      combine: tnState.combine,
      names: inputs.map((i) => i.value.trim()),
    });
    if (token !== tnState.token || !res.ok) return;
    document.querySelectorAll("#timelineNamesList .tn-note").forEach((note, i) => {
      const typed = inputs[i].value.trim();
      const stem = res.stems[i];
      note.className = "tn-note";
      if (res.exists[i]) {
        note.classList.add("warn");
        note.textContent = `⚠ ${stem}.fcpxml existiert schon im Ausgabeordner und wird überschrieben`;
      } else if (typed && typed !== stem) {
        note.classList.add("changed");
        note.textContent = `→ wird gespeichert als ${stem}.fcpxml`;
      } else {
        note.textContent = `→ ${stem}.fcpxml`;
      }
    });
  }, 150);
}

async function startFcpxmlWithNames() {
  if (state.busy) return;
  const names = [...document.querySelectorAll("#timelineNamesList .tn-input")].map((i) => i.value.trim());
  const videos = tnState.videos;
  if (!videos.length || names.length !== (tnState.combine ? 1 : videos.length)) return;

  const eventClasses = [...document.querySelectorAll("#timelineEventsList input:checked")].map((cb) => cb.value);
  if (tnState.eventClasses.length && !eventClasses.length && !confirm(
    "Es ist kein YOLO-Event ausgewählt. Die Timeline wird dann nur anhand der Audio-Analyse erstellt.\n\nTrotzdem starten?")) {
    return;
  }

  closeTimelineNamesModal();
  setBusy(true);
  const body = {
    videos, timelineNames: names, combine: tnState.combine,
    eventClasses: tnState.eventClasses.length ? eventClasses : null,
  };
  const res = tnState.kind === "export"
    ? await apiPost("/api/export_fcpxml", body)
    : await apiPost("/api/run_ml_pipeline", { ...body, exportFcpxml: true });
  if (!res.ok) { setBusy(false); showToast(res.error, "error"); }
}


// ------------------------------------------------------------
// Einstellungen
// ------------------------------------------------------------

function updateSettingsHeader(customized) {
  document.getElementById("settingsGameLabel").textContent = state.currentGame
    ? ` – ${state.currentGame}${customized ? " (angepasst)" : " (Standard)"}`
    : "";
}

function renderSettings(schema) {
  const lists = {
    ml: document.getElementById("settingsListMl"),
    cutter: document.getElementById("settingsListCutter"),
    ai: document.getElementById("settingsListAi"),
    conversation: document.getElementById("settingsListConv"),
  };
  Object.values(lists).forEach((el) => { el.innerHTML = ""; });
  schema.forEach((item) => {
    const body = lists[item.group] || lists.cutter;
    const row = document.createElement("div");
    row.className = item.type === "text" ? "setting-row wide" : "setting-row";
    row.dataset.setting = item.attr;
    if (CUT_ONLY_SETTINGS.includes(item.attr)) row.classList.add("cut-hidden");
    const label = document.createElement("label");
    const labelText = document.createElement("span");
    labelText.textContent = item.label;
    label.appendChild(labelText);
    const tipText = item.global ? `${item.desc} [gilt für alle Spiele]` : item.desc;
    if (tipText) label.appendChild(makeInfoIcon(tipText));
    row.appendChild(label);

    let input;
    if (item.type === "bool") {
      input = document.createElement("input");
      input.type = "checkbox";
      input.checked = !!item.value;
    } else if (item.type === "choice") {
      input = document.createElement("select");
      (item.options || []).forEach((opt) => {
        const optionEl = document.createElement("option");
        optionEl.value = opt;
        optionEl.textContent = opt;
        if (opt === item.value) optionEl.selected = true;
        input.appendChild(optionEl);
      });
    } else if (item.type === "text") {
      input = document.createElement("input");
      input.type = "text";
      input.value = item.value ?? "";
    } else {
      input = document.createElement("input");
      input.type = "number";
      input.step = item.type === "int" ? "1" : "0.01";
      input.value = item.value;
    }
    input.dataset.attr = item.attr;
    input.dataset.type = item.type;
    row.appendChild(input);

    body.appendChild(row);
  });

  const ignoreAudio = document.querySelector('#settingsBody [data-attr="ignore_audio"]');
  if (ignoreAudio) ignoreAudio.addEventListener("change", updateAudioSettingsVisibility);
  updateAudioSettingsVisibility();
  setupConversationSettings();
}

// ML-Einstellungen sind selten noetig: standardmaessig eingeklappt, der Zustand wird im Browser gemerkt
function setupMlSettingsToggle() {
  const section = document.getElementById("mlSettingsSection");
  const toggle = document.getElementById("mlSettingsToggle");
  const stored = localStorage.getItem("mlSettingsCollapsed");
  section.classList.toggle("collapsed", stored === null ? true : stored === "1");
  const flip = () => {
    const collapsed = section.classList.toggle("collapsed");
    localStorage.setItem("mlSettingsCollapsed", collapsed ? "1" : "0");
  };
  toggle.addEventListener("click", flip);
  toggle.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); flip(); }
  });
}

// Jump-Cut-Stile: setzen Pausen-Schwelle und Padding gemeinsam (die Einzelwerte bleiben frei aenderbar)
const JUMPCUT_PRESETS = {
  straff: { conversation_cut_gap_sec: 0.35, conversation_pad_sec: 0.10 },
  normal: { conversation_cut_gap_sec: 0.6, conversation_pad_sec: 0.2 },
  locker: { conversation_cut_gap_sec: 1.0, conversation_pad_sec: 0.3 },
};

function setupConversationSettings() {
  const master = document.querySelector('#settingsListConv [data-attr="enable_conversation_mode"]');
  if (!master) return;
  const gapInput = document.querySelector('#settingsListConv [data-attr="conversation_cut_gap_sec"]');
  const padInput = document.querySelector('#settingsListConv [data-attr="conversation_pad_sec"]');

  // Ohne aktivierten Gesprächsmodus sind alle weiteren Gesprächs-Einstellungen ausgeblendet
  const applyVisibility = () => {
    document.querySelectorAll("#settingsListConv .setting-row").forEach((row) => {
      if (row.dataset.setting !== "enable_conversation_mode") row.classList.toggle("conv-off", !master.checked);
    });
  };
  master.addEventListener("change", applyVisibility);
  applyVisibility();

  if (!gapInput || !padInput) return;
  const row = document.createElement("div");
  row.className = "setting-row wide";
  row.dataset.setting = "jumpcut_preset";
  const label = document.createElement("label");
  const labelText = document.createElement("span");
  labelText.textContent = "Gespräch: Jump-Cut-Stil";
  label.append(labelText, makeInfoIcon(
    "Schnellwahl für Pausen-Schwelle und Padding: straff (0,35 s / 0,10 s) schneidet fast jede Atempause, " +
    "normal (0,6 s / 0,2 s), locker (1,0 s / 0,3 s) lässt natürliche Pausen stehen. Die Einzelwerte darunter bleiben änderbar; " +
    "weichen sie ab, steht hier „eigene“. Gilt erst nach „Übernehmen“."));
  const select = document.createElement("select");
  ["straff", "normal", "locker", "eigene"].forEach((name) => {
    const option = document.createElement("option");
    option.value = name;
    option.textContent = name;
    select.appendChild(option);
  });
  row.append(label, select);
  gapInput.closest(".setting-row").before(row);
  applyVisibility();

  const sync = () => {
    const gap = parseFloat(gapInput.value), pad = parseFloat(padInput.value);
    const match = Object.entries(JUMPCUT_PRESETS).find(([, p]) =>
      Math.abs(p.conversation_cut_gap_sec - gap) < 0.005 && Math.abs(p.conversation_pad_sec - pad) < 0.005);
    select.value = match ? match[0] : "eigene";
  };
  select.addEventListener("change", () => {
    const preset = JUMPCUT_PRESETS[select.value];
    if (!preset) return;
    gapInput.value = preset.conversation_cut_gap_sec;
    padInput.value = preset.conversation_pad_sec;
  });
  gapInput.addEventListener("input", sync);
  padInput.addEventListener("input", sync);
  sync();
}

// Einstellungen fuer das tatsaechliche Schneiden/Rendern per ffmpeg (Encoding, parallele Schnitte).
// Die Schneiden-Buttons sind ausgeblendet (nur FCPXML-Export), deshalb sind diese Felder ebenfalls versteckt.
// Die Werte bleiben erhalten; zum Wieder-Einblenden die Liste leeren.
const CUT_ONLY_SETTINGS = ["use_gpu_encoding", "nvenc_cq", "crf", "max_parallel_cuts"];

// Einstellungen, die bei "Nur YOLO-Events (Audio ignorieren)" keine Wirkung haben, werden ausgeblendet
// (die Werte bleiben erhalten und werden weiter gespeichert)
const AUDIO_ONLY_SETTINGS = [
  "audio_threshold_percentile", "audio_pre_buffer_sec",
  "loud_threshold_percentile", "loud_growth_per_sec", "loud_growth_max_sec",
  "discard_isolated_audio_points",
  "enable_internal_gap_removal", "internal_silence_threshold_percentile", "internal_min_gap_sec", "internal_gap_padding_sec",
  "enable_micro_trim", "micro_trim_search_window_sec", "micro_trim_silence_percentile",
];

function updateAudioSettingsVisibility() {
  const ignoreAudio = document.querySelector('#settingsBody [data-attr="ignore_audio"]');
  const hide = !!(ignoreAudio && ignoreAudio.checked);
  document.querySelectorAll("#settingsBody .setting-row[data-setting]").forEach((row) => {
    if (AUDIO_ONLY_SETTINGS.includes(row.dataset.setting)) row.classList.toggle("audio-hidden", hide);
  });
}

// "i"-Symbol mit Hover-Tooltip (ein gemeinsames Tooltip-Element, damit es nie vom scrollbaren Bereich abgeschnitten wird)
function makeInfoIcon(text) {
  const icon = document.createElement("span");
  icon.className = "info-icon";
  icon.textContent = "i";
  icon.tabIndex = 0;
  icon.setAttribute("aria-label", text);
  icon.addEventListener("mouseenter", () => showInfoTip(icon, text));
  icon.addEventListener("mouseleave", hideInfoTip);
  icon.addEventListener("focus", () => showInfoTip(icon, text));
  icon.addEventListener("blur", hideInfoTip);
  return icon;
}

function showInfoTip(anchor, text) {
  const tip = document.getElementById("infoTip");
  tip.textContent = text;
  tip.classList.remove("hidden");
  const a = anchor.getBoundingClientRect();
  const t = tip.getBoundingClientRect();
  const margin = 8;
  let left = a.left + a.width / 2 - t.width / 2;
  left = Math.max(margin, Math.min(left, window.innerWidth - t.width - margin));
  let top = a.bottom + 8;
  if (top + t.height > window.innerHeight - margin) top = a.top - t.height - 8;
  tip.style.left = `${left}px`;
  tip.style.top = `${Math.max(margin, top)}px`;
}

function hideInfoTip() {
  document.getElementById("infoTip").classList.add("hidden");
}

function collectSettingsValues() {
  const values = {};
  document.querySelectorAll("#settingsBody [data-attr]").forEach((input) => {
    if (input.dataset.type === "bool") values[input.dataset.attr] = input.checked;
    else if (input.dataset.type === "choice" || input.dataset.type === "text") values[input.dataset.attr] = input.value;
    else values[input.dataset.attr] = parseFloat(input.value);
  });
  return values;
}

// ------------------------------------------------------------
// Verarbeitung: Callbacks aus den Server-Sent-Events
// ------------------------------------------------------------

function onLog(msg) {
  const el = document.getElementById("logConsole");
  el.textContent += msg;
  el.scrollTop = el.scrollHeight;
  const coopEl = document.getElementById("coopLogConsole");
  coopEl.textContent += msg;
  coopEl.scrollTop = coopEl.scrollHeight;
}

// Restzeit-Schaetzung pro Phase: aus der bisher verstrichenen Zeit und dem Fortschritt hochgerechnet
const progressTrack = { phase: null, t0: 0 };

function formatEta(seconds) {
  const s = Math.max(1, Math.round(seconds));
  return s >= 60 ? `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")} min` : `${s} s`;
}

function onProgress(phase, pct) {
  const now = Date.now();
  if (progressTrack.phase !== phase || pct < 1) {
    progressTrack.phase = phase;
    progressTrack.t0 = now;
  }
  let text = `Phase: ${phase} (${pct.toFixed(0)}%)`;
  const elapsed = (now - progressTrack.t0) / 1000;
  if (pct >= 8 && pct < 100 && elapsed >= 3) text += ` – noch ca. ${formatEta(elapsed * (100 - pct) / pct)}`;
  document.getElementById("phaseLabel").textContent = text;
  document.getElementById("subProgress").style.width = `${pct}%`;
  document.getElementById("coopPhaseLabel").textContent = text;
  document.getElementById("coopSubProgress").style.width = `${pct}%`;
}

function onOverallProgress(idx, total) {
  const pct = total ? (idx / total) * 100 : 0;
  document.getElementById("overallProgress").style.width = `${pct}%`;
}

function onStatus(text) {
  document.getElementById("statusLine").textContent = text;
  document.getElementById("coopStatusLine").textContent = text;
}

function onBusy(busy) {
  setBusy(busy);
}

function onDone(result) {
  setBusy(false);
  showToast(result.message || "Fertig.", "success");
}

function onError(msg) {
  setBusy(false);
  closeConversationReview();
  showToast("Fehler: " + msg, "error");
}

function onCancelled(msg) {
  setBusy(false);
  closeConversationReview();
  onStatus("Abgebrochen");
  showToast(msg || "Vorgang abgebrochen.", "warn");
}

function onReviewCount(count) {
  updateReviewBadge(count);
}

function onMlReport(report) {
  const fill = (id, rowsHtml) => { document.getElementById(id).innerHTML = rowsHtml; };
  const esc = (s) => String(s).replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));
  fill("mlReportRows", report.rows.map((r) =>
    `<tr><td>${esc(r.label)}</td><td class="num">${r.value}</td><td class="hint">${esc(r.hint)}</td></tr>`).join(""));
  fill("mlReportBuckets", report.buckets.map((b) =>
    `<tr><td>${esc(b.label)}</td><td class="num">${b.count}</td><td></td></tr>`).join(""));
  document.getElementById("mlReportPanel").classList.remove("hidden");
}

function setBusy(busy) {
  state.busy = busy;
  syncBusyOverlay();
  updateActionButtons();
}

// ------------------------------------------------------------
// Feedback-Import (fertige Resolve-Timeline vs. Export)
// ------------------------------------------------------------

const FEEDBACK_STATUS = {
  kept: "behalten", adjusted: "angepasst", split: "gesplittet", merged: "verbunden", deleted: "gelöscht",
};

async function importFeedback() {
  if (!state.currentGame) { showToast("Bitte zuerst ein Spiel auswählen.", "warn"); return; }
  const picked = await apiPost("/api/pick_files", { kind: "fcpxml" });
  if (!picked.ok || !picked.paths.length) return;
  const res = await apiPost("/api/feedback_import", { path: picked.paths[0] });
  if (!res.ok) { showToast(res.error, "error"); return; }
  renderFeedbackReport(res.report, res.overview);
  const s = res.report.summary;
  showToast(`Import: ${s.kept} behalten, ${s.adjusted} angepasst, ${s.deleted} gelöscht, ${s.added} ergänzt.`, "success");
}

function fmtDelta(v) {
  return v === null || v === undefined ? "-" : `${v > 0 ? "+" : ""}${v.toFixed(2)} s`;
}

function renderFeedbackReport(report, overview) {
  const esc = (s) => String(s).replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));
  const s = report.summary;
  const pct = (v) => (v === null || v === undefined ? "-" : `${Math.round(v * 100)} %`);
  const rows = [
    ["Exportierte Clips", s.exported_clips, `Run: ${report.run_timeline_name} (Übereinstimmung ${pct(report.match_score)})`],
    ["Unverändert behalten", s.kept, pct(s.unchanged_rate)],
    ["Angepasst (Anfang/Ende verschoben)", s.adjusted, `Ø Anfang ${fmtDelta(s.mean_start_delta)}, Ø Ende ${fmtDelta(s.mean_end_delta)}`],
    ["Gesplittet (Teile entfernt)", s.split, ""],
    ["Mit Nachbar verbunden", s.merged, ""],
    ["Gelöscht", s.deleted, ""],
    ["Selbst ergänzt", s.added, s.added ? `${s.added_seconds.toFixed(1)} s` : ""],
  ];
  document.getElementById("feedbackRunInfo").textContent =
    `Gespeichert für ${report.game}: ${overview.runs_imported} von ${overview.runs} Exporten haben Feedback ` +
    `(${overview.clips_with_feedback} Clips).`;
  document.getElementById("feedbackReportRows").innerHTML = rows.map((r) =>
    `<tr><td>${esc(r[0])}</td><td class="num">${r[1]}</td><td class="hint">${esc(r[2])}</td></tr>`).join("");
  document.getElementById("feedbackClipRows").innerHTML =
    report.clips.map((c) =>
      `<tr class="fb-${c.status}"><td>${esc(c.label)}</td><td>${FEEDBACK_STATUS[c.status]}</td>` +
      `<td class="hint">Anfang ${fmtDelta(c.start_delta)}</td><td class="hint">Ende ${fmtDelta(c.end_delta)}</td></tr>`).join("") +
    report.added.map((a) =>
      `<tr class="fb-added"><td>${esc(a.video)}</td><td>ergänzt</td>` +
      `<td class="hint" colspan="2">${a.start.toFixed(1)} s - ${a.end.toFixed(1)} s</td></tr>`).join("");
  const notes = [];
  const foreign = report.skipped.foreign + report.skipped.generators;
  if (foreign) notes.push(`${foreign} fremde Element(e) (Intro, Memes, Musik, Generatoren ...) wurden ignoriert.`);
  if (report.videos_not_in_edit.length) notes.push(`Nicht in der Timeline: ${report.videos_not_in_edit.join(", ")} (nicht als gelöscht gewertet).`);
  if (report.skipped.retimed) notes.push(`${report.skipped.retimed} Clip(s) mit Zeitlupe/Retiming wurden ignoriert.`);
  if (report.skipped.unsupported.length) notes.push(`${report.skipped.unsupported.length} nicht unterstützte Clip(s) ignoriert (Compound/Multicam).`);
  document.getElementById("feedbackNotes").textContent = notes.join(" ");
  document.getElementById("feedbackReportPanel").classList.remove("hidden");
}

// Lade-Kreis + Abdunkelung nur, wenn etwas laeuft UND kein Dialog auf eine Eingabe wartet
function syncBusyOverlay() {
  const dialogOpen = !document.getElementById("conversationReviewModal").classList.contains("hidden");
  document.getElementById("busyOverlay").classList.toggle("hidden", !state.busy || dialogOpen);
}

// ------------------------------------------------------------
// Toasts
// ------------------------------------------------------------

function showToast(msg, type = "info") {
  const container = document.getElementById("toastContainer");
  const el = document.createElement("div");
  el.className = `toast toast-${type}`;
  el.textContent = msg;
  container.appendChild(el);
  requestAnimationFrame(() => el.classList.add("show"));
  setTimeout(() => {
    el.classList.remove("show");
    setTimeout(() => el.remove(), 300);
  }, 4500);
}

// ------------------------------------------------------------
// View-Umschaltung
// ------------------------------------------------------------

function showReviewView() {
  document.getElementById("mainView").classList.add("hidden");
  document.getElementById("reviewView").classList.remove("hidden");
}

function showMainView() {
  document.getElementById("reviewView").classList.add("hidden");
  document.getElementById("datasetView").classList.add("hidden");
  document.getElementById("coopView").classList.add("hidden");
  document.getElementById("mainView").classList.remove("hidden");
  refreshState();
}

// ------------------------------------------------------------
// Dataset-Ansicht: alle Train-/Val-Bilder mit ihren Boxen (ansehen; optional bearbeiten)
// ------------------------------------------------------------

const dsCanvas = document.getElementById("datasetCanvas");
const dsCtx = dsCanvas.getContext("2d");
const dataset = {
  all: [], items: [], index: 0, classes: [], boxesPerClass: {}, loadToken: 0, preload: new Image(),
  editing: false, img: null, meta: null, busy: false,
};

const DATASET_SPLIT_LABELS = { train: "Train", val: "Val", golden: "Golden" };
function splitLabel(split) {
  return DATASET_SPLIT_LABELS[split] ?? split;
}

function datasetViewVisible() {
  return !document.getElementById("datasetView").classList.contains("hidden");
}

function datasetEditing() {
  return dataset.editing && datasetViewVisible();
}

function updateDatasetBadge() {
  const st = state.datasetStats || {};
  const total = (st.train ?? 0) + (st.val ?? 0) + (st.golden ?? 0);
  document.getElementById("datasetBtn").textContent = `🗂 Dataset (${total})`;
}

function setDatasetEditing(on) {
  dataset.editing = on;
  mouseState = {};
  state.selectedBox = null;
  document.getElementById("datasetEditToggle").checked = on;
  document.getElementById("datasetEditBar").classList.toggle("hidden", !on);
  dsCanvas.classList.toggle("editing", on);
  const badge = document.getElementById("datasetModeBadge");
  badge.textContent = on ? "Bearbeiten" : "Nur Ansicht";
  badge.classList.toggle("editing", on);
  paintDataset();
}

async function openDataset() {
  if (!state.currentGame) { showToast("Kein Spiel ausgewählt.", "warn"); return; }
  const res = await apiGet("/api/dataset/list");
  if (!res.ok) { showToast(res.error || "Dataset konnte nicht geladen werden.", "error"); return; }

  dataset.all = res.items;
  dataset.img = null;
  dataset.classes = res.classes;
  dataset.boxesPerClass = res.boxesPerClass;
  state.classes = res.classes;
  state.selectedClass = 0;
  renderClassButtons();
  document.getElementById("datasetGame").textContent = `– ${res.game}`;

  const classSel = document.getElementById("datasetClass");
  classSel.innerHTML = '<option value="all">alle</option>';
  res.classes.forEach((name, i) => {
    const opt = document.createElement("option");
    opt.value = String(i);
    opt.textContent = `${i + 1}: ${name}`;
    classSel.appendChild(opt);
  });
  document.getElementById("datasetSplit").value = "all";
  document.getElementById("datasetBoxes").value = "all";

  renderDatasetLegend();
  document.getElementById("mainView").classList.add("hidden");
  document.getElementById("reviewView").classList.add("hidden");
  document.getElementById("datasetView").classList.remove("hidden");
  setDatasetEditing(false);
  applyDatasetFilters(false);
}

function renderDatasetLegend() {
  const counts = { train: 0, val: 0, golden: 0 };
  dataset.all.forEach((it) => { counts[it.split] += 1; });
  const box = document.getElementById("datasetLegend");
  box.innerHTML = "";
  const addChip = (text, small, color) => {
    const chip = document.createElement("span");
    chip.className = "legend-chip";
    chip.style.background = color;
    chip.textContent = text + " ";
    const s = document.createElement("small");
    s.textContent = small;
    chip.appendChild(s);
    box.appendChild(chip);
  };
  addChip("Train", `${counts.train} Bilder`, "#3a4256");
  addChip("Val", `${counts.val} Bilder`, "#3a4256");
  addChip("Golden", `${counts.golden} Bilder`, "#3a4256");
  const ids = new Set(dataset.classes.map((_, i) => String(i)));
  Object.keys(dataset.boxesPerClass).forEach((k) => ids.add(k));
  [...ids].sort((a, b) => Number(a) - Number(b)).forEach((k) => {
    const i = Number(k);
    addChip(`${i + 1}: ${dataset.classes[i] ?? `cls${i}`}`, `${dataset.boxesPerClass[k] ?? 0} Boxen`, classColor(i));
  });
}

function applyDatasetFilters(keepCurrent = true) {
  const split = document.getElementById("datasetSplit").value;
  const cls = document.getElementById("datasetClass").value;
  const boxes = document.getElementById("datasetBoxes").value;
  const currentId = keepCurrent ? dataset.items[dataset.index]?.id : null;

  dataset.items = dataset.all.filter((it) =>
    (split === "all" || it.split === split) &&
    (cls === "all" || it.cls.includes(Number(cls))) &&
    (boxes === "all" || (boxes === "with" ? it.n > 0 : it.n === 0)));

  const keep = currentId ? dataset.items.findIndex((it) => it.id === currentId) : -1;
  dataset.index = keep >= 0 ? keep : 0;
  document.getElementById("datasetJump").max = String(Math.max(1, dataset.items.length));
  loadDatasetImage();
}

function datasetGo(index) {
  if (!dataset.items.length) return;
  dataset.index = Math.max(0, Math.min(dataset.items.length - 1, index));
  loadDatasetImage();
}

function formatClock(sec) {
  const s = Math.max(0, Math.round(sec));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

function drawDatasetMessage(text) {
  dsCanvas.width = 1000;
  dsCanvas.height = 563;
  dsCtx.fillStyle = "#000";
  dsCtx.fillRect(0, 0, dsCanvas.width, dsCanvas.height);
  dsCtx.fillStyle = "#fff";
  dsCtx.font = "22px sans-serif";
  dsCtx.textAlign = "center";
  dsCtx.fillText(text, dsCanvas.width / 2, dsCanvas.height / 2);
}

function drawDatasetBoxes(boxes) {
  const W = dsCanvas.width, H = dsCanvas.height;
  dsCtx.font = "bold 13px sans-serif";
  dsCtx.textAlign = "left";
  dsCtx.textBaseline = "alphabetic";
  boxes.forEach((b) => {
    const x = b.x * W, y = b.y * H, w = b.w * W, h = b.h * H;
    const color = classColor(b.cls);
    dsCtx.strokeStyle = color;
    dsCtx.lineWidth = 2;
    dsCtx.strokeRect(x - w / 2, y - h / 2, w, h);

    const text = dataset.classes[b.cls] ?? `cls${b.cls}`;
    const tw = dsCtx.measureText(text).width + 8;
    const ty = Math.max(16, y - h / 2);
    dsCtx.fillStyle = color;
    dsCtx.fillRect(x - w / 2, ty - 16, tw, 16);
    dsCtx.fillStyle = "#fff";
    dsCtx.fillText(text, x - w / 2 + 4, ty - 4);
  });
}

async function loadDatasetImage() {
  const total = dataset.items.length;
  const entry = dataset.items[dataset.index];
  document.getElementById("datasetCounter").textContent = `Bild ${total ? dataset.index + 1 : 0} / ${total}`;
  document.getElementById("datasetJump").value = total ? dataset.index + 1 : "";

  const info = document.getElementById("datasetInfo");
  if (!entry) {
    dataset.img = null;
    state.reviewBoxes = [];
    drawDatasetMessage(dataset.all.length ? "Keine Bilder für diesen Filter" : "Dieses Spiel hat noch keine Trainingsbilder");
    info.textContent = "";
    return;
  }

  const token = ++dataset.loadToken;
  const base = `${entry.split}/${encodeURIComponent(entry.id)}`;
  const img = new Image();
  const imgLoaded = new Promise((resolve, reject) => { img.onload = resolve; img.onerror = reject; });
  img.src = `/api/dataset/image/${base}`;
  const [labels] = await Promise.all([apiGet(`/api/dataset/labels/${base}`), imgLoaded.catch(() => null)]);
  if (token !== dataset.loadToken) return; // zwischenzeitlich weitergeblaettert

  if (!img.naturalWidth) {
    dataset.img = null;
    state.reviewBoxes = [];
    drawDatasetMessage("Bild konnte nicht geladen werden");
    info.textContent = entry.id;
    return;
  }
  dsCanvas.width = 1000;
  dsCanvas.height = Math.round(1000 * img.naturalHeight / img.naturalWidth);
  dataset.img = img;
  dataset.meta = labels.ok ? labels.meta : null;
  state.reviewBoxes = labels.ok ? labels.boxes : [];
  state.selectedBox = null;
  mouseState = {};
  entry.saved = state.reviewBoxes.map((b) => ({ ...b })); // Stand auf der Platte, fuer die Box-Zaehler beim Speichern
  paintDataset();
  updateDatasetInfo();

  // naechstes Bild schon vorladen, damit das Blaettern flott bleibt
  const next = dataset.items[dataset.index + 1];
  if (next) dataset.preload.src = `/api/dataset/image/${next.split}/${encodeURIComponent(next.id)}`;
}

function paintDataset() {
  if (!dataset.img) return;
  dsCtx.clearRect(0, 0, dsCanvas.width, dsCanvas.height);
  dsCtx.drawImage(dataset.img, 0, 0, dsCanvas.width, dsCanvas.height);
  if (datasetEditing()) state.reviewBoxes.forEach((b, i) => drawBox(b, i));
  else drawDatasetBoxes(state.reviewBoxes);
}

function updateDatasetInfo() {
  const entry = dataset.items[dataset.index];
  if (!entry) return;
  const n = state.reviewBoxes.length;
  const lines = [`${entry.id}  ·  ${splitLabel(entry.split)}  ·  ${n} ${n === 1 ? "Box" : "Boxen"}`];
  const m = dataset.meta;
  if (m) {
    const parts = [];
    if (m.video) parts.push(`Video: ${m.video}`);
    if (m.timestampSec) parts.push(`bei ${formatClock(m.timestampSec)}`);
    if (typeof m.confidence === "number" && m.confidence > 0) parts.push(`Modell-Konfidenz ${m.confidence.toFixed(2)}`);
    if (parts.length) lines.push(parts.join("  ·  "));
  }
  document.getElementById("datasetInfo").textContent = lines.join("\n");
}

function addBoxCounts(boxes, sign) {
  boxes.forEach((b) => {
    const k = String(b.cls);
    const v = (dataset.boxesPerClass[k] ?? 0) + sign;
    if (v > 0) dataset.boxesPerClass[k] = v;
    else delete dataset.boxesPerClass[k];
  });
}

function adjustDatasetStats(entry, delta) {
  const st = state.datasetStats;
  if (!st) return;
  st[entry.split] = Math.max(0, (st[entry.split] ?? 0) + delta);
  updateDatasetBadge();
}

async function saveDatasetLabels() {
  const entry = dataset.items[dataset.index];
  if (!entry) return;
  const boxes = state.reviewBoxes.map((b) => ({ ...b }));
  const res = await apiPost(`/api/dataset/labels/${entry.split}/${encodeURIComponent(entry.id)}`, { boxes });
  if (!res.ok) { showToast(res.error || "Speichern fehlgeschlagen.", "error"); return; }

  const hadBoxes = entry.n > 0;
  addBoxCounts(entry.saved ?? [], -1);
  addBoxCounts(res.boxes, 1);
  entry.saved = res.boxes;
  entry.n = res.n;
  entry.cls = res.cls;
  if (state.datasetStats && hadBoxes !== (res.n > 0)) {
    state.datasetStats.with_boxes = Math.max(0, (state.datasetStats.with_boxes ?? 0) + (res.n > 0 ? 1 : -1));
  }
  renderDatasetLegend();
  updateDatasetInfo();
}

async function deleteDatasetImage() {
  const entry = dataset.items[dataset.index];
  if (!entry || dataset.busy) return;
  if (!confirm(`Bild ${entry.id} (${splitLabel(entry.split)}) aus dem Dataset entfernen?\n\nEs wird samt Label in den Ordner „discarded“ verschoben (nicht endgültig gelöscht).`)) return;
  dataset.busy = true;
  try {
    const res = await apiPost(`/api/dataset/delete/${entry.split}/${encodeURIComponent(entry.id)}`);
    if (!res.ok) { showToast(res.error || "Löschen fehlgeschlagen.", "error"); return; }

    addBoxCounts(entry.saved ?? [], -1);
    adjustDatasetStats(entry, -1);
    if (state.datasetStats && entry.n > 0) state.datasetStats.with_boxes = Math.max(0, (state.datasetStats.with_boxes ?? 0) - 1);
    dataset.all = dataset.all.filter((it) => it !== entry);
    dataset.items.splice(dataset.index, 1);
    dataset.index = Math.min(dataset.index, Math.max(0, dataset.items.length - 1));
    document.getElementById("datasetJump").max = String(Math.max(1, dataset.items.length));
    renderDatasetLegend();
    loadDatasetImage();
  } finally {
    dataset.busy = false;
  }
}

function onDatasetKeyDown(e) {
  if (!datasetViewVisible()) return;
  if (["INPUT", "TEXTAREA", "SELECT"].includes(e.target.tagName)) return;
  if (e.key === "ArrowRight") { datasetGo(dataset.index + 1); e.preventDefault(); }
  else if (e.key === "ArrowLeft") { datasetGo(dataset.index - 1); e.preventDefault(); }
  else if (e.key === "Home") { datasetGo(0); e.preventDefault(); }
  else if (e.key === "End") { datasetGo(dataset.items.length - 1); e.preventDefault(); }
  else if (e.key === "Escape") showMainView();
  else if (datasetEditing() && e.key === "Delete") deleteSelectedBox();
  else if (datasetEditing() && /^[1-9]$/.test(e.key)) {
    const idx = parseInt(e.key, 10) - 1;
    if (idx < state.classes.length) selectClass(idx);
  }
}

// ------------------------------------------------------------
// Review / Labeling-Tool
// ------------------------------------------------------------

const canvas = document.getElementById("reviewCanvas");
const ctx = canvas.getContext("2d");
let currentImg = new Image();
let mouseState = { mode: null };

async function openReview() {
  const res = await apiPost("/api/review/open");
  state.reviewImages = res.images;
  state.classes = res.classes;
  state.reviewIndex = 0;
  state.selectedClass = 0;
  renderClassButtons();
  showReviewView();
  loadReviewImage();
}

function renderClassButtons() {
  ["classButtons", "datasetClassButtons"].forEach((id) => {
    const container = document.getElementById(id);
    container.innerHTML = "";
    state.classes.forEach((name, i) => {
      const btn = document.createElement("button");
      btn.className = "class-btn";
      btn.style.background = classColor(i);
      btn.textContent = `${i + 1}: ${name}`;
      btn.addEventListener("click", () => selectClass(i));
      container.appendChild(btn);
    });
  });
  updateClassButtonStyles();
}

function selectClass(i) {
  state.selectedClass = i;
  updateClassButtonStyles();
  if (state.selectedBox !== null && state.reviewBoxes[state.selectedBox]) {
    state.reviewBoxes[state.selectedBox].cls = i;
    redraw();
    saveLabels();
  }
}

function updateClassButtonStyles() {
  document.querySelectorAll(".class-btn").forEach((btn, i) => {
    btn.classList.toggle("active", i === state.selectedClass);
  });
}

function loadReviewImage() {
  const entry = state.reviewImages[state.reviewIndex];
  document.getElementById("reviewCounter").textContent =
    `Bild ${state.reviewImages.length ? state.reviewIndex + 1 : 0} / ${state.reviewImages.length}`;

  if (!entry) {
    state.reviewBoxes = [];
    state.selectedBox = null;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "#fff";
    ctx.font = "24px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Review Queue leer 🎉", canvas.width / 2, canvas.height / 2);
    return;
  }

  currentImg = new Image();
  currentImg.onload = async () => {
    const res = await apiGet(`/api/review/labels/${entry.id}`);
    state.reviewBoxes = res.boxes;
    state.selectedBox = null;
    redraw();
  };
  currentImg.src = `/api/review/image/${entry.id}?t=${Date.now()}`;
}

// Aktives Zeichenziel: Dataset-Canvas im Bearbeiten-Modus, sonst der Review-Canvas.
// Beide Ansichten teilen sich Box-Puffer (state.reviewBoxes), Auswahl und Klassenwahl - es ist immer nur eine sichtbar.
function editTarget() {
  return datasetEditing() ? { cv: dsCanvas, c: dsCtx } : { cv: canvas, c: ctx };
}

function redraw() {
  if (datasetEditing()) { paintDataset(); return; }
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (currentImg.complete && currentImg.naturalWidth) {
    ctx.drawImage(currentImg, 0, 0, canvas.width, canvas.height);
  }
  state.reviewBoxes.forEach((b, i) => drawBox(b, i));
}

function drawBox(b, i) {
  const { cv, c } = editTarget();
  const x = b.x * cv.width;
  const y = b.y * cv.height;
  const w = b.w * cv.width;
  const h = b.h * cv.height;
  const color = classColor(b.cls);

  c.strokeStyle = color;
  c.lineWidth = state.selectedBox === i ? 3 : 2;
  c.strokeRect(x - w / 2, y - h / 2, w, h);

  c.fillStyle = color;
  c.font = "bold 13px sans-serif";
  c.textAlign = "left";
  const name = state.classes[b.cls] ?? `cls${b.cls}`;
  c.fillText(name, x - w / 2 + 4, y - h / 2 - 6);

  if (state.selectedBox === i) {
    const corners = [
      [x - w / 2, y - h / 2], [x + w / 2, y - h / 2],
      [x - w / 2, y + h / 2], [x + w / 2, y + h / 2],
    ];
    c.fillStyle = "yellow";
    c.strokeStyle = "black";
    corners.forEach(([hx, hy]) => {
      c.fillRect(hx - HANDLE_SIZE, hy - HANDLE_SIZE, HANDLE_SIZE * 2, HANDLE_SIZE * 2);
      c.strokeRect(hx - HANDLE_SIZE, hy - HANDLE_SIZE, HANDLE_SIZE * 2, HANDLE_SIZE * 2);
    });
  }
}

function canvasPos(e) {
  const { cv } = editTarget();
  const rect = cv.getBoundingClientRect();
  const scaleX = cv.width / rect.width;
  const scaleY = cv.height / rect.height;
  return { x: (e.clientX - rect.left) * scaleX, y: (e.clientY - rect.top) * scaleY };
}

function findBox(x, y) {
  const { cv } = editTarget();
  // Bei ueberlappenden Boxen die kleinste getroffene waehlen, sonst ist eine Box in einer groesseren nie anklickbar
  let best = null, bestArea = Infinity;
  for (let i = 0; i < state.reviewBoxes.length; i++) {
    const b = state.reviewBoxes[i];
    const cx = b.x * cv.width, cy = b.y * cv.height;
    const w = b.w * cv.width, h = b.h * cv.height;
    if (x >= cx - w / 2 && x <= cx + w / 2 && y >= cy - h / 2 && y <= cy + h / 2 && w * h < bestArea) {
      best = i;
      bestArea = w * h;
    }
  }
  return best;
}

function hitTestHandle(idx, x, y) {
  if (idx === null || idx >= state.reviewBoxes.length) return null;
  const { cv } = editTarget();
  const b = state.reviewBoxes[idx];
  const cx = b.x * cv.width, cy = b.y * cv.height;
  const w = b.w * cv.width, h = b.h * cv.height;
  const corners = {
    tl: [cx - w / 2, cy - h / 2], tr: [cx + w / 2, cy - h / 2],
    bl: [cx - w / 2, cy + h / 2], br: [cx + w / 2, cy + h / 2],
  };
  for (const [name, [hx, hy]] of Object.entries(corners)) {
    if (Math.abs(x - hx) <= HANDLE_SIZE + 4 && Math.abs(y - hy) <= HANDLE_SIZE + 4) return name;
  }
  return null;
}

function resizeSelected(x, y, corner) {
  const { cv } = editTarget();
  const b = state.reviewBoxes[state.selectedBox];
  const cx = b.x * cv.width, cy = b.y * cv.height;
  const w = b.w * cv.width, h = b.h * cv.height;
  let left = cx - w / 2, top = cy - h / 2, right = cx + w / 2, bottom = cy + h / 2;

  if (corner.includes("l")) left = x;
  if (corner.includes("r")) right = x;
  if (corner.includes("t")) top = y;
  if (corner.includes("b")) bottom = y;

  if (right - left < 10 || bottom - top < 10) return;

  b.x = (left + right) / 2 / cv.width;
  b.y = (top + bottom) / 2 / cv.height;
  b.w = (right - left) / cv.width;
  b.h = (bottom - top) / cv.height;
}

function bindCanvasEvents() {
  [canvas, dsCanvas].forEach(bindEditorCanvas);
}

function bindEditorCanvas(cv) {
  // Der Dataset-Canvas reagiert nur im Bearbeiten-Modus, der Review-Canvas nur, solange kein Dataset-Edit aktiv ist
  const active = () => editTarget().cv === cv;

  cv.addEventListener("mousedown", (e) => {
    if (!active()) return;
    const { x, y } = canvasPos(e);

    if (state.selectedBox !== null) {
      const corner = hitTestHandle(state.selectedBox, x, y);
      if (corner) { mouseState = { mode: "resize", corner }; return; }
    }

    const hit = findBox(x, y);
    state.selectedBox = hit;

    if (hit !== null) {
      const b = state.reviewBoxes[hit];
      const cx = b.x * cv.width, cy = b.y * cv.height;
      mouseState = { mode: "drag", dragOffset: [cx - x, cy - y] };
    } else {
      mouseState = { mode: "create", startX: x, startY: y };
    }
    redraw();
  });

  cv.addEventListener("mousemove", (e) => {
    if (!active() || !mouseState.mode) return;
    const { x, y } = canvasPos(e);
    const { c } = editTarget();

    if (mouseState.mode === "resize") {
      resizeSelected(x, y, mouseState.corner);
      redraw();
    } else if (mouseState.mode === "drag" && state.selectedBox !== null) {
      const [dx, dy] = mouseState.dragOffset;
      state.reviewBoxes[state.selectedBox].x = (x + dx) / cv.width;
      state.reviewBoxes[state.selectedBox].y = (y + dy) / cv.height;
      redraw();
    } else if (mouseState.mode === "create") {
      redraw();
      c.strokeStyle = "lime";
      c.lineWidth = 2;
      c.strokeRect(mouseState.startX, mouseState.startY, x - mouseState.startX, y - mouseState.startY);
    }
  });

  cv.addEventListener("mouseup", async (e) => {
    if (!active()) return;
    const { x, y } = canvasPos(e);

    if (mouseState.mode === "resize" || mouseState.mode === "drag") {
      mouseState = {};
      await saveLabels();
      return;
    }

    if (mouseState.mode === "create") {
      const sx = mouseState.startX, sy = mouseState.startY;
      if (Math.abs(x - sx) > 8 && Math.abs(y - sy) > 8) {
        const left = Math.min(sx, x), right = Math.max(sx, x);
        const top = Math.min(sy, y), bottom = Math.max(sy, y);
        state.reviewBoxes.push({
          cls: state.selectedClass,
          x: (left + right) / 2 / cv.width,
          y: (top + bottom) / 2 / cv.height,
          w: (right - left) / cv.width,
          h: (bottom - top) / cv.height,
        });
        state.selectedBox = state.reviewBoxes.length - 1;
        await saveLabels();
      }
      mouseState = {};
      redraw();
    }
  });
}

async function saveLabels() {
  if (datasetEditing()) return saveDatasetLabels();
  const entry = state.reviewImages[state.reviewIndex];
  if (!entry) return;
  await apiPost(`/api/review/labels/${entry.id}`, { boxes: state.reviewBoxes });
}

function deleteSelectedBox() {
  if (state.selectedBox === null) return;
  state.reviewBoxes.splice(state.selectedBox, 1);
  state.selectedBox = null;
  redraw();
  saveLabels();
}

let reviewBusy = false;

// Accept/Reject nie parallel ausfuehren (Doppelklick, Tasten-Wiederholung bei gehaltener Taste)
async function reviewAction(kind) {
  if (reviewBusy) return;
  const entry = state.reviewImages[state.reviewIndex];
  if (!entry) return;
  reviewBusy = true;
  try {
    const res = await apiPost(`/api/review/${kind}/${entry.id}`);
    if (res.ok) removeCurrentFromList();
    else showToast(res.error || "Aktion fehlgeschlagen.", "error");
  } finally {
    reviewBusy = false;
  }
}

function acceptCurrent() { return reviewAction("accept"); }
function rejectCurrent() { return reviewAction("reject"); }

function removeCurrentFromList() {
  state.reviewImages.splice(state.reviewIndex, 1);
  if (state.reviewIndex >= state.reviewImages.length) {
    state.reviewIndex = Math.max(0, state.reviewImages.length - 1);
  }
  loadReviewImage();
  updateReviewBadge(state.reviewImages.length);
}

function nextImage() {
  if (state.reviewIndex < state.reviewImages.length - 1) {
    state.reviewIndex++;
    loadReviewImage();
  }
}

function prevImage() {
  if (state.reviewIndex > 0) {
    state.reviewIndex--;
    loadReviewImage();
  }
}

// ------------------------------------------------------------
// COOP-Multicam-Cutter (eigene, klar vom klassischen Workflow getrennte
// Ansicht - siehe docs/coop-multicam-cutter-roadmap.md)
// ------------------------------------------------------------

function coopEsc(s) {
  return String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
}

function coopViewVisible() {
  return !document.getElementById("coopView").classList.contains("hidden");
}

async function showCoopView() {
  document.getElementById("mainView").classList.add("hidden");
  document.getElementById("reviewView").classList.add("hidden");
  document.getElementById("datasetView").classList.add("hidden");
  document.getElementById("coopView").classList.remove("hidden");
  renderCoopPerspectives();
  await loadCoopSettings();
}

async function loadCoopSettings() {
  if (!state.currentGame) return;
  document.getElementById("coopGameLabel").textContent = `(${state.currentGame})`;
  document.getElementById("coopSettingsGameLabel").textContent = ` – ${state.currentGame}`;
  const info = await apiGet(`/api/game_info?name=${encodeURIComponent(state.currentGame)}`);
  if (!info.ok) { showToast(info.error, "error"); return; }
  state.coop.syncClass = info.coopSyncClass || "";
  state.coop.deathScreenClass = info.coopDeathScreenClass || "";
  state.coop.weights = info.coopEventWeights || {};
  // Regler "hoch bewertet ab Gewicht X" (R2/R5): beim Spielwechsel auf den
  // Config-Standard zuruecksetzen, sonst den zuletzt eingestellten Wert behalten.
  if (state.coop.highEventThresholdGame !== state.currentGame) {
    state.coop.highEventThreshold = info.coopHighEventThresholdDefault ?? 7;
    state.coop.highEventThresholdGame = state.currentGame;
  }
  renderCoopSettings();
}

function renderCoopHighEventThreshold() {
  const slider = document.getElementById("coopHighEventThreshold");
  const weights = Object.values(state.coop.weights || {}).filter((w) => typeof w === "number");
  const value = state.coop.highEventThreshold ?? 7;
  slider.max = String(Math.max(10, Math.ceil(Math.max(value, ...weights, 0))));
  slider.value = String(value);
  document.getElementById("coopHighEventThresholdValue").textContent = String(value);
}

function renderCoopSettings() {
  const classes = state.classes || [];
  const noneOption = '<option value="">— keine —</option>';

  const syncSelect = document.getElementById("coopSyncClassSelect");
  syncSelect.innerHTML = noneOption + classes.map((c) =>
    `<option value="${coopEsc(c)}" ${c === state.coop.syncClass ? "selected" : ""}>${coopEsc(c)}</option>`).join("");

  const deathSelect = document.getElementById("coopDeathScreenClassSelect");
  deathSelect.innerHTML = noneOption + classes.map((c) =>
    `<option value="${coopEsc(c)}" ${c === state.coop.deathScreenClass ? "selected" : ""}>${coopEsc(c)}</option>`).join("");

  renderCoopWeightsTable();
  renderCoopHighEventThreshold();
}

function renderCoopWeightsTable() {
  const deathClass = document.getElementById("coopDeathScreenClassSelect").value;
  const classes = (state.classes || []).filter((c) => c !== deathClass);
  const table = document.getElementById("coopWeightsTable");
  table.innerHTML = classes.map((c) => {
    const value = state.coop.weights[c] ?? 0;
    return `<div class="coop-weight-label">${coopEsc(c)}</div>` +
      `<input type="number" step="any" data-coop-class="${coopEsc(c)}" value="${value}">`;
  }).join("");
}

// Werte, die der Nutzer schon eingetippt hat, nicht verwerfen, nur weil die Tabelle
// (z.B. nach Wechsel der Death-Screen-Klasse) neu aufgebaut werden muss.
function collectCoopWeightsFromDom() {
  const weights = {};
  document.querySelectorAll("#coopWeightsTable input[data-coop-class]").forEach((input) => {
    const value = parseFloat(input.value);
    if (!Number.isNaN(value) && value !== 0) weights[input.dataset.coopClass] = value;
  });
  return weights;
}

function renderCoopPerspectives() {
  const list = document.getElementById("coopPerspectiveList");
  const empty = document.getElementById("coopPerspectiveEmpty");
  const perspectives = state.coop.perspectives;
  empty.style.display = perspectives.length ? "none" : "flex";

  // Die Anker-Perspektive (erste Zeile) kann nicht per Audio-Korrelation
  // synchronisiert werden (sie ist die Referenz) - falls eine Perspektive mit
  // diesem Modus per Umsortieren zum Anker wird, auf "Auto" zuruecksetzen.
  if (perspectives[0] && perspectives[0].syncMode === "audio_correlation") {
    perspectives[0].syncMode = "yolo_class";
  }

  list.innerHTML = perspectives.map((p, idx) => {
    const fileName = p.path.split(/[\\/]/).pop();
    const isAnchor = idx === 0;
    const manualVisible = p.syncMode === "manual_timecode";
    // Die Anker-Perspektive kann nicht per Audio-Korrelation synchronisiert werden -
    // sie IST die Referenz, gegen die alle anderen Perspektiven korreliert werden.
    // Stattdessen bekommt NUR der Anker eine Sammel-Aktion: einmal gewaehlt, wird
    // bei allen ANDEREN Zeilen direkt "Audio-Kalibrierung" eingestellt (kein
    // Zustand der Anker-Zeile selbst - die springt danach auf "Auto" zurueck).
    const audioOption = isAnchor
      ? (perspectives.length > 1
          ? `<option value="audio_correlation_bulk" title="Stellt bei allen anderen Perspektiven direkt 'Audio-Kalibrierung' ein">🎧 Audio-Kalibrierung fuer alle anderen uebernehmen</option>`
          : "")
      : `<option value="audio_correlation" ${p.syncMode === "audio_correlation" ? "selected" : ""}>Audio-Kalibrierung (automatisch)</option>`;
    return `
      <li class="coop-perspective-item ${isAnchor ? "is-anchor" : ""}" data-idx="${idx}">
        ${isAnchor ? '<span class="coop-anchor-badge">⚓ ANKER</span>' : `<span>#${idx + 1}</span>`}
        <span class="coop-perspective-name" title="${coopEsc(p.path)}">${coopEsc(fileName)}</span>
        <div class="coop-perspective-controls">
          <select class="coop-sync-mode-select">
            <option value="yolo_class" ${p.syncMode === "yolo_class" ? "selected" : ""}>Auto (Sync-Klasse)</option>
            <option value="manual_timecode" ${manualVisible ? "selected" : ""}>Manuell (MM:SS)</option>
            ${audioOption}
          </select>
          <input type="text" class="coop-manual-value" placeholder="MM:SS" value="${coopEsc(p.manualValue || "")}"
                 style="${manualVisible ? "" : "display:none"}">
          <button class="coop-order-btn" data-action="up" ${idx === 0 ? "disabled" : ""} title="Nach oben (Anker = erste Zeile)">▲</button>
          <button class="coop-order-btn" data-action="down" ${idx === perspectives.length - 1 ? "disabled" : ""} title="Nach unten">▼</button>
          <button class="coop-remove-btn" data-action="remove" title="Entfernen">✕</button>
        </div>
      </li>`;
  }).join("");

  list.querySelectorAll(".coop-perspective-item").forEach((li) => {
    const idx = parseInt(li.dataset.idx, 10);

    li.querySelector(".coop-sync-mode-select").addEventListener("change", (e) => {
      if (idx === 0 && e.target.value === "audio_correlation_bulk") {
        // Sammel-Aktion statt Zustand: alle ANDEREN Perspektiven direkt auf
        // Audio-Kalibrierung umstellen, der Anker selbst bleibt bei "Auto".
        state.coop.perspectives.forEach((p, i) => {
          if (i > 0) p.syncMode = "audio_correlation";
        });
        renderCoopPerspectives();
        return;
      }
      state.coop.perspectives[idx].syncMode = e.target.value;
      renderCoopPerspectives();
    });
    li.querySelector(".coop-manual-value").addEventListener("input", (e) => {
      state.coop.perspectives[idx].manualValue = e.target.value;
    });
    li.querySelectorAll("button[data-action]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const action = btn.dataset.action;
        if (action === "remove") {
          state.coop.perspectives.splice(idx, 1);
        } else if (action === "up" && idx > 0) {
          [state.coop.perspectives[idx - 1], state.coop.perspectives[idx]] =
            [state.coop.perspectives[idx], state.coop.perspectives[idx - 1]];
        } else if (action === "down" && idx < state.coop.perspectives.length - 1) {
          [state.coop.perspectives[idx + 1], state.coop.perspectives[idx]] =
            [state.coop.perspectives[idx], state.coop.perspectives[idx + 1]];
        }
        renderCoopPerspectives();
      });
    });
  });
}

function bindCoopEvents() {
  document.getElementById("openCoopBtn").addEventListener("click", showCoopView);
  document.getElementById("coopBackBtn").addEventListener("click", showMainView);

  document.getElementById("coopSettingsToggle").addEventListener("click", () => {
    document.getElementById("coopSettingsBody").classList.toggle("collapsed");
    document.querySelector("#coopSettingsToggle .chevron").classList.toggle("collapsed");
  });

  document.getElementById("coopDeathScreenClassSelect").addEventListener("change", () => {
    state.coop.weights = { ...state.coop.weights, ...collectCoopWeightsFromDom() };
    renderCoopWeightsTable();
  });

  document.getElementById("coopAddPerspectivesBtn").addEventListener("click", async () => {
    const res = await apiPost("/api/pick_files", { kind: "video" });
    if (!res.ok) return;
    const existing = new Set(state.coop.perspectives.map((p) => p.path));
    res.paths.filter((p) => !existing.has(p)).forEach((path) => {
      state.coop.perspectives.push({ path, syncMode: "yolo_class", manualValue: "" });
    });
    renderCoopPerspectives();
  });

  document.getElementById("coopSaveSettingsBtn").addEventListener("click", async () => {
    const res = await apiPost("/api/coop/save_settings", {
      name: state.currentGame,
      syncClass: document.getElementById("coopSyncClassSelect").value,
      deathScreenClass: document.getElementById("coopDeathScreenClassSelect").value,
      eventWeights: collectCoopWeightsFromDom(),
    });
    if (res.ok) {
      state.coop.syncClass = res.gameInfo.coopSyncClass || "";
      state.coop.deathScreenClass = res.gameInfo.coopDeathScreenClass || "";
      state.coop.weights = res.gameInfo.coopEventWeights || {};
      renderCoopSettings();
      showToast("COOP-Einstellungen gespeichert.", "success");
    } else {
      showToast(res.error, "error");
    }
  });

  document.getElementById("coopHighEventThreshold").addEventListener("input", (e) => {
    state.coop.highEventThreshold = parseFloat(e.target.value);
    document.getElementById("coopHighEventThresholdValue").textContent = e.target.value;
  });

  document.getElementById("coopExportBtn").addEventListener("click", async () => {
    const perspectives = state.coop.perspectives;
    if (perspectives.length < 2) {
      showToast("Bitte mindestens 2 Perspektiven auswählen.", "warn");
      return;
    }
    for (const p of perspectives) {
      if (p.syncMode === "manual_timecode" && !p.manualValue.trim()) {
        showToast(`Bitte eine Zeitangabe für '${p.path.split(/[\\/]/).pop()}' eingeben.`, "warn");
        return;
      }
    }
    setBusy(true);
    const res = await apiPost("/api/coop/export", {
      perspectives: perspectives.map((p) => ({ path: p.path, syncMode: p.syncMode, manualValue: p.manualValue })),
      outputName: document.getElementById("coopOutputName").value.trim(),
      debugSegmentTitles: document.getElementById("coopDebugSegmentTitles").checked,
      highEventThreshold: parseFloat(document.getElementById("coopHighEventThreshold").value),
    });
    if (!res.ok) { setBusy(false); showToast(res.error, "error"); }
    else showToast("COOP-Export gestartet.", "success");
  });

  document.getElementById("coopCancelBtn").addEventListener("click", async () => {
    const res = await apiPost("/api/cancel");
    if (res.ok) { onStatus("Abbruch wird ausgeführt..."); showToast("Abbruch angefordert.", "warn"); }
    else showToast(res.error, "warn");
  });
}

