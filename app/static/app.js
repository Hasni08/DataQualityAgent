/* Data Quality Investigation Agent — demonstration UI logic (vanilla JS).
   Talks to the FastAPI backend:
     GET  /health
     GET  /arena/manifest
     GET  /datasets/samples
     POST /datasets/upload
     POST /arena/run
*/

"use strict";

const state = {
  sessionId: localStorage.getItem("dq_session_id") || null,
  datasetId: localStorage.getItem("dq_dataset_id") || null,
  datasetLabel: localStorage.getItem("dq_dataset_label") || null,
  busy: false,
  stepsUsed: 0,
  stepBudget: null,
};

const el = (id) => document.getElementById(id);

/* ------------------------------ helpers ------------------------------ */

async function api(path, options = {}) {
  let response;
  try {
    response = await fetch(path, options);
  } catch (err) {
    throw new Error("Network error: cannot reach the backend.");
  }
  let body = null;
  try {
    body = await response.json();
  } catch (err) {
    /* non-JSON error */
  }
  if (!response.ok) {
    const detail = body && body.detail ? body.detail : `HTTP ${response.status}`;
    throw new Error(detail);
  }
  return body;
}

function setStatus(status) {
  const badge = el("status-badge");
  badge.textContent = status.replace(/_/g, " ");
  badge.className = `badge status-${status}`;
}

function setStepCounter(used) {
  const budget = state.stepBudget ?? "?";
  el("step-counter").textContent = `${used} / ${budget}`;
}

function showError(message) {
  el("error-card").classList.remove("hidden");
  const li = document.createElement("li");
  li.textContent = message;
  el("error-list").appendChild(li);
}

function clearErrors() {
  el("error-card").classList.add("hidden");
  el("error-list").innerHTML = "";
}

function addChat(role, text, meta = "") {
  const div = document.createElement("div");
  div.className = `msg ${role === "user" ? "user" : "agent"}`;
  div.textContent = text;
  if (meta) {
    const metaEl = document.createElement("span");
    metaEl.className = "msg-meta";
    metaEl.textContent = meta;
    div.appendChild(metaEl);
  }
  el("chat").appendChild(div);
  el("chat").scrollTop = el("chat").scrollHeight;
}

/* ------------------------------ startup ------------------------------ */

async function loadManifest() {
  try {
    const manifest = await api("/arena/manifest");
    const modelSelect = el("model-select");
    (manifest.models?.available || []).forEach((model) => {
      const option = document.createElement("option");
      option.value = model;
      option.textContent = model;
      if (model === manifest.models?.default) option.selected = true;
      modelSelect.appendChild(option);
    });

    const sampleSelect = el("sample-select");
    (manifest.sample_datasets || []).forEach((sample) => {
      const option = document.createElement("option");
      option.value = sample.dataset_id;
      option.textContent = `${sample.dataset_id} — ${sample.description || ""}`;
      sampleSelect.appendChild(option);
    });

    if (manifest.limits?.max_agent_steps) {
      state.stepBudget = manifest.limits.max_agent_steps;
      setStepCounter(state.stepsUsed);
    }
    el("model-badge").textContent = `model: ${manifest.models?.default || "default"}`;
  } catch (err) {
    showError(`Manifest: ${err.message}`);
  }

  try {
    const health = await api("/health");
    const demo = health.demo_mode ? " · DEMO MOCK MODE" : "";
    el("mode-badge").textContent = `api: ok${demo}`;
  } catch (err) {
    el("mode-badge").textContent = "api: unreachable";
  }
}

/* --------------------------- dataset input --------------------------- */

async function uploadFile(file) {
  clearErrors();
  const form = new FormData();
  form.append("file", file);
  try {
    const result = await api("/datasets/upload", { method: "POST", body: form });
    state.datasetId = result.dataset_id;
    state.datasetLabel = `${result.filename} (${result.rows} rows × ${result.columns} cols)`;
    persistSession();
    el("dataset-info").textContent = `Loaded: ${state.datasetLabel}`;
  } catch (err) {
    showError(`Upload failed: ${err.message}`);
  }
}

function onSamplePicked(name) {
  if (!name) return;
  state.datasetId = name;
  state.datasetLabel = `sample: ${name}`;
  persistSession();
  el("dataset-info").textContent = `Loaded: ${state.datasetLabel}`;
}

/* ----------------------------- the run ------------------------------- */

async function runInvestigation(task) {
  if (state.busy) return;
  clearErrors();
  state.busy = true;
  el("run-btn").disabled = true;
  el("send-btn").disabled = true;
  setStatus("running");

  const payload = {
    task,
    external_context: [],
    arena_config: {},
  };
  if (state.sessionId) payload.session_id = state.sessionId;
  if (state.datasetId) payload.dataset_id = state.datasetId;
  if (el("model-select").value) payload.model = el("model-select").value;

  try {
    const result = await api("/arena/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    state.sessionId = result.session_id;
    persistSession();

    addChat("user", task);
    addChat("agent", result.final_response, `status: ${result.status} · steps: ${result.steps}`);

    setStatus(result.status);
    state.stepsUsed = result.steps || 0;
    setStepCounter(state.stepsUsed);

    renderTrace(result);
    renderReport(result);
    renderUsage(result);

    if (result.errors && result.errors.length) {
      result.errors.forEach((e) => showError(e));
    }
  } catch (err) {
    setStatus("failed");
    showError(err.message);
  } finally {
    state.busy = false;
    el("run-btn").disabled = false;
    el("send-btn").disabled = false;
  }
}

/* ----------------------------- rendering ----------------------------- */

function renderTrace(result) {
  const trace = el("trace");
  if (trace.querySelector("em")) trace.innerHTML = "";

  const calls = result.tool_calls || [];
  const decisions = result.trace || [];

  decisions.forEach((decision, index) => {
    const call = calls.find((c) => c.step === decision.step);
    const div = document.createElement("div");
    div.className = "trace-step";

    const head = document.createElement("div");
    head.className = "head";

    const no = document.createElement("span");
    no.className = "step-no";
    no.textContent = `Step ${decision.step}`;
    head.appendChild(no);

    const action = document.createElement("span");
    action.className = "action";
    action.textContent = decision.action || decision.decision_status;
    head.appendChild(action);

    const statusChip = document.createElement("span");
    statusChip.className = `chip ${call ? (call.status === "ok" ? "ok" : "error") : "ok"}`;
    statusChip.textContent = call ? `tool ${call.status}` : decision.decision_status;
    head.appendChild(statusChip);

    if (decision.repair_attempts > 0) {
      const repairChip = document.createElement("span");
      repairChip.className = "chip repair";
      repairChip.textContent = `${decision.repair_attempts} repair(s)`;
      head.appendChild(repairChip);
    }

    if (decision.latency_ms != null) {
      const latency = document.createElement("span");
      latency.className = "chip";
      latency.textContent = `${decision.latency_ms} ms`;
      head.appendChild(latency);
    }

    div.appendChild(head);

    if (decision.reasoning_summary) {
      const reason = document.createElement("div");
      reason.className = "reason";
      reason.textContent = decision.reasoning_summary;
      div.appendChild(reason);
    }

    if (call) {
      const details = document.createElement("details");
      const summary = document.createElement("summary");
      summary.textContent = call.status === "ok" ? "observation" : `error: ${call.error || ""}`;
      details.appendChild(summary);
      const pre = document.createElement("pre");
      pre.textContent = JSON.stringify(
        call.status === "ok" ? call.observation : { error: call.error },
        null,
        2,
      ).slice(0, 3000);
      details.appendChild(pre);
      div.appendChild(details);
    }

    trace.appendChild(div);
  });

  const finalMsg = document.createElement("div");
  finalMsg.className = "trace-step";
  finalMsg.innerHTML =
    `<div class="head"><span class="step-no">STOP</span>` +
    `<span class="action">${result.stop_reason || result.status}</span></div>`;
  trace.appendChild(finalMsg);
}

function renderReport(result) {
  if (!result.report) {
    el("report-panel").classList.add("hidden");
    return;
  }
  const report = result.report;
  const container = el("report");
  container.innerHTML = "";

  const summary = document.createElement("p");
  summary.className = "summary";
  const ds = report.dataset_summary || {};
  summary.textContent =
    `Overall status: ${report.overall_status.toUpperCase()}` +
    (ds.rows ? ` · ${ds.rows} rows × ${ds.columns} columns` : "") +
    ` · ${report.findings.length} finding(s).`;
  container.appendChild(summary);

  if (report.findings.length) {
    const table = document.createElement("table");
    table.innerHTML =
      "<tr><th>Severity</th><th>Category</th><th>Column</th><th>Evidence</th><th>Recommendation</th></tr>";
    report.findings.forEach((f) => {
      const row = document.createElement("tr");
      row.innerHTML =
        `<td class="sev-${f.severity}">${f.severity}</td>` +
        `<td>${f.category}</td>` +
        `<td>${f.column || "—"}</td>` +
        `<td>${f.evidence}</td>` +
        `<td>${f.recommendation || ""}</td>`;
      table.appendChild(row);
    });
    container.appendChild(table);
  }

  const checks = document.createElement("h3");
  checks.textContent = "Checks performed / not performed";
  container.appendChild(checks);
  const checksList = document.createElement("ul");
  (report.checks_performed || []).forEach((c) => {
    const li = document.createElement("li");
    li.textContent = `✔ ${c}`;
    checksList.appendChild(li);
  });
  (report.checks_not_performed || []).forEach((c) => {
    const li = document.createElement("li");
    li.textContent = `✖ ${c} (not needed / not executed)`;
    checksList.appendChild(li);
  });
  container.appendChild(checksList);

  if (report.limitations && report.limitations.length) {
    const limTitle = document.createElement("h3");
    limTitle.textContent = "Limitations";
    container.appendChild(limTitle);
    const list = document.createElement("ul");
    report.limitations.forEach((l) => {
      const li = document.createElement("li");
      li.textContent = l;
      list.appendChild(li);
    });
    container.appendChild(list);
  }

  el("report-panel").classList.remove("hidden");
}

function renderUsage(result) {
  const usage = result.usage;
  if (!usage) {
    el("usage-line").textContent = "";
    return;
  }
  const parts = [];
  if (usage.input_tokens != null) parts.push(`in ${usage.input_tokens} tok`);
  if (usage.output_tokens != null) parts.push(`out ${usage.output_tokens} tok`);
  if (usage.estimated_cost_usd != null) parts.push(`~$${usage.estimated_cost_usd}`);
  parts.push(`model: ${result.model_used || "default"}`);
  el("usage-line").textContent = parts.join(" · ");
}

/* ---------------------------- session mgmt --------------------------- */

function persistSession() {
  if (state.sessionId) localStorage.setItem("dq_session_id", state.sessionId);
  else localStorage.removeItem("dq_session_id");
  if (state.datasetId) localStorage.setItem("dq_dataset_id", state.datasetId);
  else localStorage.removeItem("dq_dataset_id");
  if (state.datasetLabel) localStorage.setItem("dq_dataset_label", state.datasetLabel);
  else localStorage.removeItem("dq_dataset_label");
}

function newChat() {
  state.sessionId = null;
  state.datasetId = null;
  state.datasetLabel = null;
  state.stepsUsed = 0;
  persistSession();
  el("chat").innerHTML = "";
  el("trace").innerHTML = "<em>No run yet.</em>";
  el("report-panel").classList.add("hidden");
  el("dataset-info").textContent = "No dataset loaded yet.";
  el("sample-select").value = "";
  el("file-input").value = "";
  setStatus("idle");
  setStepCounter(0);
  clearErrors();
  addChat(
    "agent",
    "New session started. Attach a dataset and describe your investigation goal.",
  );
}

/* ------------------------------ wiring ------------------------------- */

document.addEventListener("DOMContentLoaded", () => {
  loadManifest();
  setStepCounter(state.stepsUsed);
  if (state.datasetLabel) {
    el("dataset-info").textContent = `Loaded: ${state.datasetLabel}`;
  }

  el("file-input").addEventListener("change", (event) => {
    const file = event.target.files[0];
    if (file) uploadFile(file);
  });
  el("sample-select").addEventListener("change", (event) => onSamplePicked(event.target.value));

  el("run-btn").addEventListener("click", () => {
    const goal = el("goal-input").value.trim();
    if (!goal) {
      showError("Please describe your investigation goal first.");
      return;
    }
    runInvestigation(goal);
  });

  el("send-btn").addEventListener("click", () => {
    const text = el("chat-input").value.trim();
    if (!text) return;
    el("chat-input").value = "";
    runInvestigation(text);
  });

  el("chat-input").addEventListener("keydown", (event) => {
    if (event.key === "Enter") el("send-btn").click();
  });

  el("new-chat-btn").addEventListener("click", newChat);

  addChat(
    "agent",
    "Hello! Attach a CSV (or pick a sample dataset), then press RUN INVESTIGATION. " +
      "If I need more information I will ask you here — answering continues the same session.",
  );
});
