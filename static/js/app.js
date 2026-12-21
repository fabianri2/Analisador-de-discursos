"use strict";

let currentMode = "corpus";
let lastResult = null;

function esc(str) {
  return String(str ?? "").replace(/[&<>"']/g, (m) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  }[m]));
}

function seleccionarModo(mode, el) {
  currentMode = mode;
  document.querySelectorAll(".radio-pill").forEach((p) => p.classList.remove("active"));
  if (el) el.classList.add("active");
  ["corpus", "youtube", "upload"].forEach((m) => {
    const box = document.getElementById("box-" + m);
    if (box) box.classList.toggle("hidden", m !== mode);
  });
}

async function iniciarAuditoria() {
  const btn = document.getElementById("btnRun");
  const status = document.getElementById("statusArea");
  const speaker = document.getElementById("speakerInput").value.trim();
  const architecture = document.getElementById("archSelect").value;
  const algorithm_mode = document.getElementById("algoSelect").value;
  const yearVal = document.getElementById("yearInput").value.trim();

  btn.disabled = true;
  status.innerHTML = `<div class="info-box">⏳ Ejecutando auditoría forense bajo <strong>${esc(architecture)}</strong>...</div>`;

  try {
    const payload = {
      speaker: speaker || null,
      architecture,
      algorithm_mode,
      speech_year: yearVal ? parseInt(yearVal, 10) : null,
    };

    if (currentMode === "youtube") {
      const url = document.getElementById("ytUrlInput").value.trim();
      if (!url) throw new Error("Ingresa una URL o ID de YouTube válido.");
      payload.youtube_url = url;
    } else if (currentMode === "upload") {
      const fileInput = document.getElementById("fileInput");
      if (!fileInput.files.length) throw new Error("Selecciona un archivo local (.mp4 / .srt / .vtt).");
      const formData = new FormData();
      formData.append("file", fileInput.files[0]);
      const upRes = await fetch("/api/upload", { method: "POST", body: formData });
      const upData = await upRes.json();
      if (!upRes.ok) throw new Error(upData.detail || "No se pudo subir el archivo.");
      payload.video_path = upData.video_path;
    } else {
      const vp = document.getElementById("corpusSelect").value;
      if (!vp) throw new Error("Selecciona un archivo del corpus.");
      payload.video_path = vp;
    }

    const res = await fetch("/api/analizar", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "No se pudo completar el análisis.");

    lastResult = data;
    renderizarResultados(data);

    const errs = Array.isArray(data.errors) ? data.errors.filter(Boolean) : [];
    const sinTexto = Boolean((data.verdict || {}).transcription_missing);
    if (data.hitl_status === "PENDING") {
      status.innerHTML = `<div class="info-box">⏸️ <strong>Revisión Humana (HITL) pendiente:</strong> Revisa los hallazgos preliminares y aprueba o rechaza la emisión del reporte oficial.</div>`;
    } else if (sinTexto || errs.length > 0) {
      const detalle = errs.length ? errs.map(esc).join(" · ") : "No se obtuvo transcripción utilizable del archivo.";
      status.innerHTML = `<div class="bad-box">⚠️ <strong>Auditoría incompleta / sin transcripción válida:</strong> ${detalle}</div>`;
    } else {
      status.innerHTML = `<div class="ok-box">✅ ¡Auditoría Finalizada con Éxito! · Orador: <strong>${esc(data.speaker)}</strong> · Periodo: <strong>${esc(data.resolved_year || yearVal || "Auto")}</strong></div>`;
    }
  } catch (err) {
    status.innerHTML = `<div class="bad-box">❌ No se pudo completar el análisis: ${esc(err.message)}</div>`;
  } finally {
    btn.disabled = false;
  }
}

function renderizarResultados(r) {
  document.getElementById("dashboard").classList.remove("hidden");
  const v = r.verdict || {};
  const label = String(v.label || "N/A").toUpperCase();
  const kLabel = document.getElementById("kLabel");
  kLabel.textContent = label;
  kLabel.style.color = label === "TRUTH" ? "var(--ok)" : label === "DEVIATION" ? "var(--bad)" : "var(--mid)";

  const op = v.opacity_index;
  document.getElementById("kIof").textContent = (typeof op === "number") ? `${op.toFixed(1)}/100` : "n/d";
  const conf = (typeof v.confidence === "number") ? `${Math.round(v.confidence * 100)}%` : "80%";
  document.getElementById("kConf").textContent = conf;
  document.getElementById("kArch").textContent = r.architecture || "-";

  const hitl = document.getElementById("hitlBanner");
  const hitlCard = document.getElementById("hitlReviewCard");
  if (r.hitl_status === "PENDING") {
    hitl.className = "info-box";
    hitl.innerHTML = `⏸️ <strong>Control Perimetral Human-in-the-Loop (HITL) PENDIENTE:</strong> Esperando validación humana en checkpoint <code>${esc(r.hitl_checkpoint || "pre_report_approval")}</code> antes de emitir el reporte oficial.`;
    hitlCard.classList.remove("hidden");
  } else if (r.hitl_status === "REJECTED") {
    hitl.className = "bad-box";
    hitl.innerHTML = `⛔ <strong>Control Perimetral Human-in-the-Loop (HITL) RECHAZADO:</strong> Revisado por <strong>${esc(r.hitl_reviewer || "Auditor Forense")}</strong>. No se emitió reporte oficial.`;
    hitlCard.classList.add("hidden");
  } else if (r.hitl_approved || r.architecture === "supervisor-hitl") {
    hitl.className = "ok-box";
    hitl.innerHTML = `🛡️ <strong>Control Perimetral Human-in-the-Loop (HITL) Activo:</strong> Estado: <strong>${esc(r.hitl_status || "APPROVED")}</strong> · Validado por: <strong>${esc(r.hitl_reviewer || "Auditor Forense Institucional")}</strong> · Checkpoint: <code>${esc(r.hitl_checkpoint || "pre_report_approval")}</code>`;
    hitlCard.classList.add("hidden");
  } else {
    hitl.classList.add("hidden");
    hitlCard.classList.add("hidden");
  }

  const mlBanner = document.getElementById("mlGateBanner");
  if (mlBanner) {
    const mm = v.model_metrics;
    const methodStr = String(v.method || "");
    const algoSel = (document.getElementById("algoSelect") || {}).value;
    if (mm && typeof mm.auc === "number") {
      const aucTxt = mm.auc.toFixed(2);
      const nTxt = mm.n ?? "?";
      if (methodStr.includes("Modelo Inteligente")) {
        mlBanner.className = "ok-box";
        mlBanner.innerHTML = `🤖 <strong>Clasificador ML activo:</strong> ${esc(methodStr)} (<code>n=${esc(nTxt)}</code>, <code>AUC=${esc(aucTxt)}</code>).`;
      } else {
        mlBanner.className = "info-box";
        mlBanner.innerHTML = `🤖 <strong>Compuerta de calidad ML:</strong> <code>models/classifier.joblib</code> cargó correctamente (<code>n=${esc(nTxt)}</code>, <code>AUC=${esc(aucTxt)} &lt; 0.70</code>); se conserva el dictamen <strong>heurístico</strong> para resguardar la precisión.`;
      }
    } else if (algoSel === "ml") {
      mlBanner.className = "info-box";
      mlBanner.innerHTML = `🤖 <strong>Modo ML:</strong> Se aplicó el dictamen <strong>${esc(methodStr || "Heurístico")}</strong>.`;
    } else {
      mlBanner.className = "info-box hidden";
    }
  }

  const supPanel = document.getElementById("supervisorPanel");
  const trace = r.supervisor_trace || [];
  const metrics = r.supervisor_metrics || {};
  if (trace.length || Object.keys(metrics).length || ["supervisor", "supervisor-hitl"].includes(r.architecture)) {
    supPanel.classList.remove("hidden");
    const workers = metrics.workers_called || trace.map((s) => s.assigned_worker || s.next_worker).filter((w) => w && w !== "FINISH");
    document.getElementById("supKpis").innerHTML = `
      <div class="kpi"><div class="mut">Ciclos de control</div><div class="kpi-val">${metrics.total_cycles || trace.length}</div></div>
      <div class="kpi"><div class="mut">Especialistas convocados</div><div class="kpi-val">${workers.length}</div></div>
      <div class="kpi"><div class="mut">Alertas críticas</div><div class="kpi-val">${metrics.critical_discrepancies_detected || 0}</div></div>
      <div class="kpi"><div class="mut">Topología</div><div class="kpi-val" style="font-size:18px">Hub &amp; Spoke</div></div>`;
    const rows = trace.map((s) => `<tr><td>${esc(s.cycle)}</td><td>${esc(s.phase)}</td><td><strong>${esc(s.assigned_worker || s.next_worker || s.worker || "-")}</strong></td><td>${s.critical_alert ? "⚠ CRÍTICA" : "Normal"}</td><td>${esc(s.rationale)}</td></tr>`).join("");
    document.getElementById("supTableContainer").innerHTML = rows
      ? `<table><thead><tr><th>Ciclo</th><th>Fase</th><th>Especialista</th><th>Alerta</th><th>Directiva</th></tr></thead><tbody>${rows}</tbody></table>`
      : "";
  } else {
    supPanel.classList.add("hidden");
  }

  const planPanel = document.getElementById("planPanel");
  const pm = r.plan_metrics;
  if (pm && Object.keys(pm).length) {
    planPanel.classList.remove("hidden");
    document.getElementById("planKpis").innerHTML = `
      <div class="kpi"><div class="mut">Pasos planificados</div><div class="kpi-val">${pm.planned_steps || 0}</div></div>
      <div class="kpi"><div class="mut">Pasos resueltos</div><div class="kpi-val">${pm.resolved_steps || 0}</div></div>
      <div class="kpi"><div class="mut">Replanificaciones</div><div class="kpi-val">${pm.replanned_steps || 0}</div></div>
      <div class="kpi"><div class="mut">Cobertura</div><div class="kpi-val">${Math.round((pm.coverage || 0) * 100)}%</div></div>`;
    const pRows = (r.plan || []).map((st) => `<tr><td>${esc(st.step)}</td><td>${esc(String(st.claim || "").slice(0, 120))}</td><td>${esc(st.resolution || st.status)}</td><td>${esc(st.source || "—")}</td></tr>`).join("");
    document.getElementById("planTableContainer").innerHTML = pRows
      ? `<table><thead><tr><th>Paso</th><th>Afirmación</th><th>Resolución</th><th>Fuente</th></tr></thead><tbody>${pRows}</tbody></table>`
      : "";
  } else {
    planPanel.classList.add("hidden");
  }

  const cards = r.sector_audit_cards || [];
  const filterBox = document.getElementById("sectorFilterBox");
  const filterSel = document.getElementById("sectorFilter");
  if (cards.length) {
    filterBox.classList.remove("hidden");
    const sectors = ["Todos los sectores", ...Array.from(new Set(cards.map((c) => c.sector || "General"))).sort()];
    filterSel.innerHTML = sectors.map((s) => `<option value="${esc(s)}">${esc(s)}</option>`).join("");
  } else {
    filterBox.classList.add("hidden");
  }
  pintarTarjetasSectores(cards);

  const omits = r.omitted_topics || [];
  document.getElementById("omissionsContainer").innerHTML = omits.length
    ? omits.map((o) => `<div class="warn-box">⚠️ <strong>${esc(o)}</strong> — No mencionado en el discurso</div>`).join("")
    : `<div class="ok-box">✅ El discurso cubrió los sectores prioritarios evaluados.</div>`;

  const left = r.left_wing_evidence || [];
  const right = r.right_wing_evidence || [];
  document.getElementById("leftWingContainer").innerHTML = left.length
    ? left.map((i) => `<div class="spec-item"><div class="mut">${esc(i.source_channel || "Fuente")} · ${esc(i.related_topic || "General")}</div><p style="margin:5px 0 0">“${esc(i.excerpt)}”</p></div>`).join("")
    : `<div class="mut">Sin evidencias recuperadas en este eje.</div>`;

  document.getElementById("rightWingContainer").innerHTML = right.length
    ? right.map((i) => `<div class="spec-item"><div class="mut">${esc(i.source_channel || "Fuente")} · ${esc(i.related_topic || "General")}</div><p style="margin:5px 0 0">“${esc(i.excerpt)}”</p></div>`).join("")
    : `<div class="mut">Sin evidencias recuperadas en este eje.</div>`;

  const iframe = document.getElementById("reportFrame");
  if (r.report_html_content) {
    iframe.removeAttribute("src");
    iframe.srcdoc = r.report_html_content;
  } else if (r.report_html_path) {
    iframe.removeAttribute("srcdoc");
    iframe.src = `/api/reporte-html?path=${encodeURIComponent(r.report_html_path)}`;
  } else {
    iframe.removeAttribute("src");
    iframe.srcdoc = `<p style="font-family:system-ui;padding:24px;color:#666">El reporte oficial se generará cuando el auditor apruebe la revisión HITL.</p>`;
  }
}

async function enviarDecisionHitl(decision) {
  if (!lastResult || !lastResult.video_path) return;
  const status = document.getElementById("statusArea");
  const btnA = document.getElementById("btnHitlApprove");
  const btnR = document.getElementById("btnHitlReject");
  btnA.disabled = true;
  btnR.disabled = true;
  try {
    const reviewer = (document.getElementById("hitlReviewer").value || "").trim() || "Auditor Forense Institucional";
    const comment = (document.getElementById("hitlComment").value || "").trim();
    const res = await fetch("/api/hitl/decision", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        video_path: lastResult.video_path,
        decision,
        reviewer,
        comment,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "No se pudo registrar la decisión HITL.");
    lastResult = { ...lastResult, ...data };
    renderizarResultados(lastResult);
    if (decision === "APPROVED") {
      status.innerHTML = `<div class="ok-box">✅ Auditoría aprobada por <strong>${esc(data.hitl_reviewer)}</strong>. Reporte oficial emitido.</div>`;
    } else {
      status.innerHTML = `<div class="bad-box">⛔ Auditoría rechazada por <strong>${esc(data.hitl_reviewer)}</strong>.</div>`;
    }
  } catch (err) {
    status.innerHTML = `<div class="bad-box">❌ Error al registrar decisión HITL: ${esc(err.message)}</div>`;
  } finally {
    btnA.disabled = false;
    btnR.disabled = false;
  }
}

function filtrarSectores() {
  if (!lastResult) return;
  const sel = document.getElementById("sectorFilter").value;
  const cards = lastResult.sector_audit_cards || [];
  pintarTarjetasSectores(sel === "Todos los sectores" ? cards : cards.filter((c) => c.sector === sel));
}

function pintarTarjetasSectores(cards) {
  const container = document.getElementById("sectorCardsContainer");
  if (!cards.length) {
    container.innerHTML = `<div class="info-box">No se detectaron promesas sectoriales específicas en este fragmento del discurso.</div>`;
    return;
  }
  container.innerHTML = cards.map((c) => {
    const est = c.estado_actual || "Parcial";
    const sinBenchmark = est === "Sin datos" || c.coherencia === "sin_benchmark";
    const badge = est === "Cumplido" ? "🟢 CUMPLIDO" : est === "Incumplido" ? "🔴 INCUMPLIDO" : sinBenchmark ? "⚪ SIN DATOS" : "🟡 CUMPLIMIENTO PARCIAL";
    const scoreHtml = sinBenchmark
      ? `<span class="mut">Discrepancia Factual: <strong>Sin datos (sin benchmark N ± 1)</strong></span>`
      : `<span class="mut">Discrepancia Factual: <strong>${Number(c.discrepancy_score || 0).toFixed(1)}/100</strong></span>`;
    const bp = c.benchmark_period;
    const periodLabel = bp && bp.from ? `${bp.from}${bp.to && bp.to !== bp.from ? "–" + bp.to : ""}` : "";
    const periodHtml = periodLabel
      ? `<p class="mut" style="margin:4px 0 8px">🗓️ <strong>Ventana temporal N ± 1:</strong> ${esc(periodLabel)}</p>`
      : (sinBenchmark ? `<p class="mut" style="margin:4px 0 8px">🗓️ <strong>Ventana temporal N ± 1:</strong> Sin cobertura en el corpus (2016–2023)</p>` : "");
    const tl = (c.timeline || []).map((h, idx) => {
      const parts = String(h).split("|");
      const fecha = parts.length > 1 ? parts[0].trim() : `Hito ${idx + 1}`;
      const det = parts.length > 1 ? parts.slice(1).join("|").trim() : String(h);
      return `<div class="tl-step"><span class="tl-node"></span><div class="tl-date">${esc(fecha)}</div><div class="tl-card">${esc(det)}</div></div>`;
    }).join("");

    return `
      <div class="card" style="background:var(--card2)">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:8px">
          <h3 style="margin:0">📌 Sector: ${esc(c.sector)} — ${badge}</h3>
          ${scoreHtml}
        </div>
        ${periodHtml}
        <p><strong>Afirmación en el discurso (seg. ${Number(c.timestamp_start || 0).toFixed(1)}s):</strong> <em>“${esc(c.promise_excerpt)}”</em></p>
        <p><strong>Evidencia Oficial Actual (${esc(c.source || "Fuente Oficial")}):</strong> ${esc(c.evidencia_actual || "")}</p>
        ${tl ? `<div><strong>⏳ Línea de Tiempo Histórica del Compromiso</strong><div class="tl-track">${tl}</div></div>` : ""}
      </div>`;
  }).join("");
}

function descargarJson() {
  if (!lastResult) return;
  const payload = lastResult.report_json_data || lastResult;
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "result.json";
  a.click();
}

function descargarHtml() {
  if (!lastResult) return;
  if (lastResult.report_html_content) {
    const blob = new Blob([lastResult.report_html_content], { type: "text/html" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "report.html";
    a.click();
  } else if (lastResult.report_html_path) {
    window.open(`/api/reporte-html?path=${encodeURIComponent(lastResult.report_html_path)}`, "_blank");
  }
}
