(() => {
  const state = {
    meta: null,
    activeView: "overview",
    busy: false,
    results: {
      ws1: null,
      ws2: null,
      ws3: null,
      ws4: null,
      ws5: null,
      ws6: null,
      advisor: null,
    },
    activePresetIdx: {
      ws1: 0,
      ws2: 0,
      ws3: 0,
      ws4: 0,
      ws5: 0,
      ws6: 0,
    },
    forms: {
      ws1: { situation: "", tone: "코치 격려체" },
      ws2: { beat: "", emotion: "", tones: ["정중 CS체", "친근 매니저체", "사극 내관체"] },
      ws3: { mode: "qa", document: "", query: "" },
      ws4: { scenario_mode: "read_gate_safety", noisy_prompt: false, confirm_action: false, command: "" },
      ws5: { utterance: "", expected_10: null, expected_4: null },
      ws6: { mode: "bloat_think", user_prompt: "" },
      advisor: { input_type: "structured_event", output_goal: "tone_rewrite", latency_budget: "fast" },
    },
    history: [],
  };

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function highlightDocument(doc, terms) {
    let safe = escapeHtml(doc);
    if (!Array.isArray(terms) || !terms.length) return safe;
    const sorted = [...terms].sort((a, b) => b.length - a.length);
    for (const term of sorted) {
      const escTerm = escapeHtml(term);
      if (!escTerm) continue;
      safe = safe.split(escTerm).join(`<mark class="evidence">${escTerm}</mark>`);
    }
    return safe;
  }

  async function apiGet(url) {
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    return resp.json();
  }

  async function apiPost(url, payload) {
    const resp = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json; charset=utf-8" },
      body: JSON.stringify(payload),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
    return data;
  }

  function initDefaultsFromMeta(meta) {
    for (const wsId of ["ws1", "ws2", "ws3", "ws4", "ws5", "ws6"]) {
      const ws = meta.workstations[wsId];
      if (!ws || !ws.presets || !ws.presets.length) continue;
      state.activePresetIdx[wsId] = 0;
      applyPresetToForm(wsId, ws.presets[0], 0);
    }
  }

  function applyPresetToForm(wsId, preset, idx = null) {
    state.activePresetIdx[wsId] = idx;
    if (wsId === "ws1") {
      state.forms.ws1 = { situation: preset.situation, tone: preset.tone };
    } else if (wsId === "ws2") {
      state.forms.ws2 = {
        beat: preset.beat,
        emotion: preset.emotion,
        tones: [...(preset.tones || ["정중 CS체"])],
      };
    } else if (wsId === "ws3") {
      state.forms.ws3 = {
        mode: preset.mode || "qa",
        document: preset.document,
        query: preset.query,
      };
    } else if (wsId === "ws4") {
      state.forms.ws4 = {
        scenario_mode: preset.scenario_mode || "read_gate_safety",
        noisy_prompt: Boolean(preset.noisy_prompt),
        confirm_action: Boolean(preset.confirm_action),
        command: preset.command,
      };
    } else if (wsId === "ws5") {
      state.forms.ws5 = {
        utterance: preset.utterance,
        expected_10: preset.expected_10 || null,
        expected_4: preset.expected_4 || null,
      };
    } else if (wsId === "ws6") {
      state.forms.ws6 = {
        mode: preset.mode || "bloat_think",
        user_prompt: preset.user_prompt,
      };
    }
  }

  function updateHeaderAndTelemetry() {
    if (!state.meta) return;
    const h = state.meta.flm_health || {};
    const dot = document.getElementById("flmDot");
    const statusText = document.getElementById("flmStatusText");
    if (dot && statusText) {
      dot.className = `dot ${h.online ? "online" : "offline"}`;
      statusText.textContent = h.online
        ? `FLM ONLINE (${h.latency_ms} ms)`
        : `FLM OFFLINE`;
    }
    const runBadge = document.getElementById("runCountBadge");
    if (runBadge) runBadge.textContent = String(state.history.length);

    const listEl = document.getElementById("telemetryList");
    if (listEl) {
      if (!state.history.length) {
        listEl.innerHTML = `<span class="dim">아직 실행된 테스트가 없습니다. 각 워크스테이션의 프리셋을 선택해 직접 실행해보세요.</span>`;
      } else {
        listEl.innerHTML = state.history
          .slice(0, 8)
          .map((item) => {
            const cls = item.status === "pass" ? "optimal" : "conditional";
            return `<span class="telemetry-item">
              <span class="badge ${cls}" style="padding:2px 6px;font-size:10px;">${escapeHtml(item.ws)}</span>
              <span>${escapeHtml(item.summary)}</span>
              <span class="dim">TTFT ${item.ttft_s}s · Wall ${item.wall_s}s</span>
            </span>`;
          })
          .join("");
      }
    }
  }

  async function refreshHistory() {
    try {
      const res = await apiGet("/api/studio/history");
      state.history = res.runs || [];
      updateHeaderAndTelemetry();
    } catch (_) {
      // ignore background refresh error
    }
  }

  function switchView(viewId) {
    state.activeView = viewId;
    document.querySelectorAll(".nav-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.view === viewId);
    });
    render();
  }

  function renderGuideCard({ title, whatItTests, promptSent, expectedAnswer, tip, warning }) {
    return `
      <div class="guide-card">
        <div class="guide-title">
          <span>${escapeHtml(title || "📖 이 실험 한눈에 보기 (초보자 가이드)")}</span>
        </div>
        ${whatItTests ? `<div class="guide-row"><span class="guide-key">🎯 무엇을 시험하나요?</span><span class="guide-val">${escapeHtml(whatItTests)}</span></div>` : ""}
        ${promptSent ? `<div class="guide-row"><span class="guide-key">✉️ AI에게 보내는 지시</span><span class="guide-val">${escapeHtml(promptSent)}</span></div>` : ""}
        ${expectedAnswer ? `<div class="guide-row"><span class="guide-key">👀 기대하는 결과</span><span class="guide-val">${escapeHtml(expectedAnswer)}</span></div>` : ""}
        ${tip ? `<div class="guide-row"><span class="guide-key">💡 채팅과 다른 점</span><span class="guide-val">${escapeHtml(tip)}</span></div>` : ""}
        ${warning ? `<div class="guide-warning">${escapeHtml(warning)}</div>` : ""}
      </div>
    `;
  }

  function renderPromptPreviewDetails(preview, title = "🔍 방금 AI에게 실제로 보낸 프롬프트(지시문) 보기") {
    if (!preview || (!preview.system && !preview.user)) return "";
    return `
      <details style="margin-top:12px;">
        <summary>${escapeHtml(title)}</summary>
        ${preview.system ? `<div class="small muted" style="margin-top:8px;"><strong>[System 규칙 / AI 역할]</strong></div><pre class="code-block">${escapeHtml(preview.system)}</pre>` : ""}
        ${preview.user ? `<div class="small muted" style="margin-top:8px;"><strong>[User 입력 / 전달 데이터]</strong></div><pre class="code-block">${escapeHtml(preview.user)}</pre>` : ""}
      </details>
    `;
  }

  function renderWorkstationShell(ws, innerHtml) {
    const paramPills = Object.entries(ws.recommended_params || {})
      .map(([k, v]) => `<span class="param-pill">${escapeHtml(k)}: ${escapeHtml(JSON.stringify(v).replace(/^"|"$/g, ""))}</span>`)
      .join("");

    const glossaryPills = (ws.glossary || [])
      .map((g) => `<span class="glossary-pill">${escapeHtml(g)}</span>`)
      .join("");

    const activeIdx = state.activePresetIdx[ws.id];
    const presetsHtml = (ws.presets || [])
      .map((p, idx) => {
        const isAct = activeIdx === idx;
        return `<button class="preset-chip ${isAct ? "active" : ""}" data-ws-preset="${escapeHtml(ws.id)}" data-preset-idx="${idx}">
          <span class="dim mono" style="font-size:11px;">[${escapeHtml(p.domain)}]</span> ${escapeHtml(p.label)}
        </button>`;
      })
      .join("");

    return `
      <div class="hero-card">
        <div class="card-header">
          <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
            <span class="badge ${escapeHtml(ws.grade)}">${escapeHtml(ws.badge)}</span>
            <h1 style="margin:0;">${escapeHtml(ws.title)}</h1>
          </div>
          <span class="badge info mono">${escapeHtml(ws.code)} · ${escapeHtml(ws.target_latency)}</span>
        </div>
        <p>${escapeHtml(ws.plain_subtitle || ws.one_liner)}</p>
        ${glossaryPills ? `<div class="glossary-pills">${glossaryPills}</div>` : ""}
      </div>

      <details class="card" style="margin-bottom:16px;">
        <summary style="font-size:13px;">⚙️ 프롬프트 · 디코딩 전략 원리 (기술 상세 보기: 왜 이 설정이 최적인가요?)</summary>
        <div class="muted" style="font-size:13.5px;line-height:1.6;margin-top:10px;">${escapeHtml(ws.why_works)}</div>
        <div class="param-pills">${paramPills}</div>
      </details>

      <div class="card">
        <div class="card-header">
          <strong>실전 예시 프리셋 (클릭하면 아래 입력란과 쉬운 설명이 바로 바뀝니다)</strong>
        </div>
        <div class="preset-row">${presetsHtml}</div>
        ${innerHtml}
      </div>
    `;
  }

  function renderOverview() {
    const glossaryItems = (state.meta.beginner_glossary || [])
      .map(
        (g) => `
      <div class="card-alt small">
        <strong style="color:var(--cyan);">${escapeHtml(g.term)}</strong>
        <div class="muted" style="margin-top:4px;line-height:1.5;">${escapeHtml(g.desc)}</div>
      </div>`
      )
      .join("");

    const cards = (state.meta.suitability_overview || [])
      .map(
        (item) => `
      <div class="card" style="display:flex;flex-direction:column;justify-content:space-between;gap:12px;">
        <div>
          <div class="card-header">
            <span class="badge ${escapeHtml(item.grade)}">${escapeHtml(item.badge)}</span>
            <span class="mono small muted">${escapeHtml(item.code)} · ${escapeHtml(item.target_latency)}</span>
          </div>
          <h3 style="margin:4px 0 8px;font-size:15.5px;">${escapeHtml(item.title)}</h3>
          <p class="muted" style="font-size:13px;line-height:1.55;margin:0 0 10px;">${escapeHtml(item.summary)}</p>
          <div class="card-alt small">
            <div><strong style="color:var(--cyan);">권장 규율:</strong> <span class="mono">${escapeHtml(item.key_rule)}</span></div>
            <div class="muted" style="margin-top:4px;"><strong>실측 근거:</strong> ${escapeHtml(item.evidence)}</div>
          </div>
        </div>
        <button class="btn-secondary" data-jump-ws="${escapeHtml(item.ws_id)}">워크스테이션 열기 →</button>
      </div>`
      )
      .join("");

    return `
      <div class="hero-card">
        <div class="card-header">
          <h1>왜 1.53B 활성 NPU 모델은 "범용 챗봇"이 아니라 "초고속 온디바이스 워크호스"인가?</h1>
          <span class="badge info mono">실측 C1~C3 & R1~R6 기반</span>
        </div>
        <p>
          ChatGPT처럼 길게 자유 수다를 떠는 용도(🔴)에서는 작은 모델의 한계가 드러나지만,
          <strong>1줄 반응(0.5초)</strong>, <strong>사실 요점→말투 변환(0.9초)</strong>,
          <strong>내 문서만 보고 요약/답변(0.8초)</strong>, <strong>약속된 사내 도구 실행(100%)</strong>에는 클라우드 없이도 아주 뛰어납니다.
          각 워크스테이션에 들어가면 <strong>'AI에게 뭘 보내고 무슨 답을 기대하는지'</strong> 쉬운 가이드와 함께 직접 테스트할 수 있습니다.
        </p>
        ${
          glossaryItems
            ? `<details style="margin-top:12px;">
                <summary>📖 처음 보는 분을 위한 1분 AI 용어 가이드 (TTFT · 토큰 · think · Seed · Beat · JSON)</summary>
                <div class="glossary-grid">${glossaryItems}</div>
              </details>`
            : ""
        }
      </div>
      <div class="grid-3">${cards}</div>
      <div class="card" style="margin-top:18px;display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:12px;">
        <div>
          <strong>내 서비스/앱에 어떤 패턴을 써야 할지 모르겠다면?</strong>
          <div class="muted small" style="margin-top:4px;">입력 형태 · 목표 출력 · 허용 지연 시간 3가지만 고르면 즉시 API 페이로드 JSON과 권장 아키텍처를 생성해 드립니다.</div>
        </div>
        <button class="btn-primary" id="btnJumpAdvisor">🛠️ 적합도 진단 위자드 열기</button>
      </div>
    `;
  }

  function renderWs1() {
    const ws = state.meta.workstations.ws1;
    const f = state.forms.ws1;
    const toneChips = (ws.tones || [])
      .map(
        (t) =>
          `<button type="button" class="toggle-chip ${f.tone === t ? "selected" : ""}" data-ws1-tone="${escapeHtml(t)}">${escapeHtml(t)}</button>`
      )
      .join("");

    const activePreset = state.activePresetIdx.ws1 != null ? ws.presets[state.activePresetIdx.ws1] : null;
    const guideHtml = renderGuideCard(
      activePreset && activePreset.guide
        ? {
            title: `📖 선택된 실험: ${activePreset.label}`,
            whatItTests: activePreset.guide.what_it_tests,
            promptSent: activePreset.guide.prompt_sent,
            expectedAnswer: activePreset.guide.expected_answer,
          }
        : {
            title: "📖 사용자 직접 입력 실험 (U3 마이크로 카피)",
            whatItTests: `입력한 상황에 맞춰 '${f.tone}' 말투의 1~2문장 반응을 0.5초 내외로 3개 버전 생성합니다.`,
            promptSent: `시스템 지시('${f.tone}' 1~2문장, 따옴표 금지) + [상황] ${f.situation}`,
            expectedAnswer: "서로 겹치지 않는 자연스러운 짧은 한마디 3개가 나오면 성공입니다.",
          }
    );

    let resultHtml = "";
    const r = state.results.ws1;
    if (r) {
      const cards = (r.variants || [])
        .map(
          (v) => `
        <div class="card-alt">
          <div class="card-header">
            <span class="badge info mono">${escapeHtml(v.label)}</span>
            <span class="mono small muted">TTFT ${v.ttft_s}s · Wall ${v.wall_s}s · ${v.decode_tps} tok/s</span>
          </div>
          <div class="output-text">${escapeHtml(v.text)}</div>
        </div>`
        )
        .join("");
      resultHtml = `
        <div class="result-box">
          <div class="card-header">
            <strong>생성 결과 (${r.variants.length}개 Seed 중 고유 문장 ${r.unique_count}개)</strong>
            <span class="mono small muted">평균 TTFT ${r.avg_ttft_s}s · 평균 Wall ${r.avg_wall_s}s</span>
          </div>
          <div class="grid-3">${cards}</div>
          ${renderPromptPreviewDetails(r.prompt_preview)}
        </div>`;
    }

    return renderWorkstationShell(
      ws,
      `
      ${guideHtml}
      <div style="display:grid;gap:12px;">
        <div>
          <label class="field-label" for="ws1Situation">상황 / 이벤트 설명 (직접 수정 가능)</label>
          <textarea id="ws1Situation" rows="2">${escapeHtml(f.situation)}</textarea>
        </div>
        <div>
          <label class="field-label">목표 어조 선택</label>
          <div class="chip-group">${toneChips}</div>
        </div>
        <div class="actions-row">
          <button class="btn-primary" id="btnRunWs1Multi" ${state.busy ? "disabled" : ""}>${state.busy ? "NPU 추론 중..." : "3개 Seed 동시 생성 (A/B/C)"}</button>
          <button class="btn-secondary" id="btnRunWs1Single" ${state.busy ? "disabled" : ""}>단일 Seed (#42) 빠른 실행</button>
        </div>
      </div>
      ${resultHtml}
      `
    );
  }

  function renderWs2() {
    const ws = state.meta.workstations.ws2;
    const f = state.forms.ws2;
    const toneChips = (ws.tones || [])
      .map((t) => {
        const sel = f.tones.includes(t);
        return `<button type="button" class="toggle-chip ${sel ? "selected" : ""}" data-ws2-tone="${escapeHtml(t)}">${escapeHtml(t)}</button>`;
      })
      .join("");

    const activePreset = state.activePresetIdx.ws2 != null ? ws.presets[state.activePresetIdx.ws2] : null;
    const guideHtml = renderGuideCard(
      activePreset && activePreset.guide
        ? {
            title: `📖 선택된 실험: ${activePreset.label}`,
            whatItTests: activePreset.guide.what_it_tests,
            promptSent: activePreset.guide.prompt_sent,
            expectedAnswer: activePreset.guide.expected_answer,
          }
        : {
            title: "📖 사용자 직접 입력 실험 (U2 비트 → 말투 변환)",
            whatItTests: "입력한 핵심 사실(Beat) 속 숫자·조건을 하나도 빠뜨리지 않고 여러 말투로 바꿔 쓰는지 봅니다.",
            promptSent: `[핵심 요점]과 [전달 감정], 그리고 선택한 ${f.tones.length}개 말투 규칙을 각각 모델에 보냅니다.`,
            expectedAnswer: "모든 말투 카드에 '사실유지 OK · 화체 OK' 배지가 뜨면 성공입니다.",
          }
    );

    let resultHtml = "";
    const r = state.results.ws2;
    if (r) {
      const cols = (r.outputs || [])
        .map(
          (o) => `
        <div class="card-alt">
          <div class="card-header">
            <strong>${escapeHtml(o.tone)}</strong>
            <span class="badge ${o.fact_ok && o.register_ok ? "optimal" : "conditional"}">
              ${o.fact_ok ? "사실유지 OK" : "수치점검"} · ${o.register_ok ? "화체 OK" : "화체점검"}
            </span>
          </div>
          <div class="output-text">${escapeHtml(o.text)}</div>
          <div class="metrics-strip">
            <span>TTFT ${o.ttft_s}s</span>
            <span>Wall ${o.wall_s}s</span>
            <span>${o.decode_tps} tok/s</span>
          </div>
        </div>`
        )
        .join("");
      resultHtml = `
        <div class="result-box">
          <div class="card-header">
            <strong>다중 톤 변환 결과</strong>
            <span class="mono small muted">평균 TTFT ${r.avg_ttft_s}s · 평균 Wall ${r.avg_wall_s}s</span>
          </div>
          <div class="grid-3">${cols}</div>
          ${renderPromptPreviewDetails(r.prompt_preview, "🔍 첫 번째 말투에 실제로 보낸 프롬프트 예시 보기")}
        </div>`;
    }

    return renderWorkstationShell(
      ws,
      `
      ${guideHtml}
      <div class="grid-2">
        <div>
          <label class="field-label" for="ws2Beat">핵심 사실 요점 (Beat — 앱이 보장하는 사실/수치)</label>
          <textarea id="ws2Beat" rows="3">${escapeHtml(f.beat)}</textarea>
        </div>
        <div>
          <label class="field-label" for="ws2Emotion">전달 감정 / 맥락 태그</label>
          <input type="text" id="ws2Emotion" value="${escapeHtml(f.emotion)}" />
          <label class="field-label" style="margin-top:10px;">변환할 목표 말투 (복수 선택 가능, 최대 4개)</label>
          <div class="chip-group">${toneChips}</div>
        </div>
      </div>
      <div class="actions-row">
        <button class="btn-primary" id="btnRunWs2" ${state.busy ? "disabled" : ""}>${state.busy ? "NPU 변환 중..." : "선택한 톤으로 동시 리라이팅"}</button>
      </div>
      ${resultHtml}
      `
    );
  }

  function renderWs3() {
    const ws = state.meta.workstations.ws3;
    const f = state.forms.ws3;
    const modeGuides = ws.mode_guides || {};
    const activePreset = state.activePresetIdx.ws3 != null ? ws.presets[state.activePresetIdx.ws3] : null;
    const mg = modeGuides[f.mode] || {};
    const guideHtml = renderGuideCard({
      title: `📖 작업 모드 안내: ${mg.label || f.mode}` + (activePreset ? ` (${activePreset.label})` : ""),
      whatItTests: (activePreset && activePreset.mode === f.mode && activePreset.guide ? activePreset.guide.what_it_tests : mg.what_it_tests),
      promptSent: (activePreset && activePreset.mode === f.mode && activePreset.guide ? activePreset.guide.prompt_sent : mg.prompt_sent),
      expectedAnswer: (activePreset && activePreset.mode === f.mode && activePreset.guide ? activePreset.guide.expected_answer : mg.expected_answer),
    });

    const modes = [
      { id: "qa", label: "정밀 Q&A 추출" },
      { id: "summary", label: "3줄 요약 · 액션" },
      { id: "perspective", label: "3개 부서 관점 변환" },
    ];
    const modeChips = modes
      .map(
        (m) =>
          `<button type="button" class="toggle-chip ${f.mode === m.id ? "selected" : ""}" data-ws3-mode="${m.id}">${m.label}</button>`
      )
      .join("");

    const r = state.results.ws3;
    const docHighlight = r && r.matched_terms && r.matched_terms.length
      ? `<div class="card-alt" style="margin-top:10px;">
           <div class="small muted" style="margin-bottom:6px;"><strong>원문 근거 매칭 하이라이트 (${r.matched_terms.length}건):</strong></div>
           <div class="small" style="white-space:pre-wrap;line-height:1.55;">${highlightDocument(f.document, r.matched_terms)}</div>
         </div>`
      : "";

    let outputPanel = `<div class="card-alt dim small">프리셋 또는 임의의 문서를 입력하고 실행 버튼을 누르면 이곳에 결과가 표시됩니다.</div>`;
    if (r) {
      if (r.mode === "perspective" && r.perspectives && r.perspectives.length) {
        const vpCards = r.perspectives
          .map(
            (p) => `
          <div class="card-alt" style="margin-bottom:10px;">
            <div class="card-header">
              <span class="badge info">${escapeHtml(p.title)}</span>
              <span class="mono small muted">TTFT ${p.ttft_s}s · Wall ${p.wall_s}s</span>
            </div>
            <div class="output-text">${escapeHtml(p.text)}</div>
          </div>`
          )
          .join("");
        outputPanel = `${vpCards}<div class="metrics-strip"><span>총 Wall ${r.wall_s}s</span><span>근거 일치 ${r.matched_terms.length}건</span></div>${renderPromptPreviewDetails(r.prompt_preview)}`;
      } else {
        outputPanel = `
          <div class="card-alt">
            <div class="card-header">
              <span class="badge optimal">근거 기반 응답 (${escapeHtml(r.mode.toUpperCase())})</span>
              <span class="mono small muted">Prompt ${r.prompt_tokens} tok</span>
            </div>
            <div class="output-text">${escapeHtml(r.answer)}</div>
            <div class="metrics-strip">
              <span>TTFT ${r.ttft_s}s</span>
              <span>Wall ${r.wall_s}s</span>
              <span>${r.decode_tps || 0} tok/s</span>
              <span>근거 일치 ${(r.matched_terms || []).length}건</span>
            </div>
          </div>
          ${renderPromptPreviewDetails(r.prompt_preview)}`;
      }
    }

    return renderWorkstationShell(
      ws,
      `
      <div style="margin-bottom:12px;">
        <label class="field-label">작업 모드</label>
        <div class="chip-group">${modeChips}</div>
      </div>
      ${guideHtml}
      <div class="grid-2">
        <div>
          <label class="field-label" for="ws3Document">근거 문서 / 규정 / 로그 / 회의록 (직접 붙여넣기 가능)</label>
          <textarea id="ws3Document" rows="8">${escapeHtml(f.document)}</textarea>
          ${docHighlight}
        </div>
        <div style="display:flex;flex-direction:column;gap:10px;">
          <div>
            <label class="field-label" for="ws3Query">질문 또는 변환 지시</label>
            <input type="text" id="ws3Query" value="${escapeHtml(f.query)}" />
          </div>
          <div>
            <button class="btn-primary" id="btnRunWs3" ${state.busy ? "disabled" : ""}>${state.busy ? "문서 분석 중..." : "로컬 NPU 근거 실행"}</button>
          </div>
          ${outputPanel}
        </div>
      </div>
      `
    );
  }

  function renderWs4() {
    const ws = state.meta.workstations.ws4;
    const f = state.forms.ws4;
    const r = state.results.ws4;

    const modeGuides = ws.mode_guides || {};
    const mg = modeGuides[f.scenario_mode] || {};
    const noisyWarning = f.noisy_prompt
      ? "⚠️ 현재 [오염 프롬프트(2,000토큰)] 옵션이 켜져 있습니다! 꼭 필요한 1~2개 도구만 주는 대신 쓸모없는 사내 규정 1,800토큰과 6개 도구를 한 번에 던져서 속도와 정확도가 떨어지는 안티패턴을 테스트합니다."
      : "";
    const confirmTip =
      f.scenario_mode === "calendar_booking"
        ? f.confirm_action
          ? "현재 '즉시 예약 확정'이 켜져 있어 빈 슬롯을 찾자마자 create_event까지 자동 호출합니다."
          : mg.beginner_tip
        : mg.beginner_tip;
    const guideHtml = renderGuideCard({
      title: `📖 선택된 실험 시나리오: ${mg.label || f.scenario_mode}`,
      whatItTests: mg.what_it_tests,
      promptSent: f.noisy_prompt
        ? "1,800+토큰 레거시 사규 + 6개 전체 도구 목록 + 사용자 명령을 분리 없이 한꺼번에 보냅니다."
        : mg.prompt_sent,
      expectedAnswer: f.noisy_prompt
        ? "Peak Prompt가 1,900토큰 이상으로 급증하며 느려지거나, 주문·환불 중 일부가 누락되기 쉽습니다."
        : mg.expected_answer,
      tip: confirmTip,
      warning: noisyWarning,
    });

    const scenarioOptionsHtml = ["read_gate_safety", "compound_order_refund", "calendar_booking"]
      .map((id) => {
        const label = (modeGuides[id] && modeGuides[id].label) || id;
        return `<option value="${id}" ${f.scenario_mode === id ? "selected" : ""}>${escapeHtml(label)}</option>`;
      })
      .join("");

    let traceHtml = "";
    if (r) {
      const verdictCls = r.verdict && r.verdict.passed ? "optimal" : "conditional";
      const stepCards = (r.steps || [])
        .map((st, idx) => {
          const callsHtml = (st.tool_calls || [])
            .map(
              (tc) => `
            <div style="margin-top:8px;padding:8px 10px;border-radius:8px;background:var(--bg-root);border:1px solid var(--border-strong);">
              <div class="mono small"><strong style="color:var(--cyan);">TOOL CALL:</strong> ${escapeHtml(tc.name)}(${escapeHtml(JSON.stringify(tc.arguments))})</div>
              <div class="mono small muted" style="margin-top:4px;"><strong>RESULT:</strong> ${escapeHtml(JSON.stringify(tc.result))}</div>
            </div>`
            )
            .join("");
          const thinkHtml = st.think
            ? `<details ${idx === 0 ? "open" : ""}><summary>&lt;think&gt; AI 속마음 추론 (${st.think.length}자)</summary><pre class="code-block">${escapeHtml(st.think)}</pre></details>`
            : "";
          const stepPromptHtml = st.prompt_preview
            ? renderPromptPreviewDetails(
                st.prompt_preview,
                `🔍 이 단계에 보낸 프롬프트 & 허용 도구 (${(st.tools_available || []).join(", ") || "없음"})`
              )
            : "";
          return `
          <div class="card-alt" style="margin-bottom:10px;">
            <div class="card-header">
              <span class="badge info mono">${escapeHtml(st.phase)}</span>
              <span class="mono small muted">Prompt ${st.prompt_tokens} tok · TTFT ${st.ttft_s}s · Wall ${st.wall_s}s</span>
            </div>
            ${callsHtml || `<div class="small dim">도구 호출 없음 (최종 응답 생성)</div>`}
            ${thinkHtml}
            ${stepPromptHtml}
          </div>`;
        })
        .join("");

      traceHtml = `
        <div class="result-box">
          <div class="card-header">
            <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
              <span class="badge ${verdictCls}">${escapeHtml(r.verdict.label)}</span>
              <span class="mono small muted">${escapeHtml(r.verdict.detail)}</span>
            </div>
            <span class="mono small muted">Peak Prompt ${r.peak_prompt_tokens} tok · Total Wall ${r.total_wall_s}s</span>
          </div>
          <div class="grid-2" style="margin-top:10px;">
            <div>
              ${stepCards}
            </div>
            <div style="display:flex;flex-direction:column;gap:12px;">
              <div class="card-alt">
                <div class="small muted"><strong>최종 사용자 응답 (한국어)</strong></div>
                <div class="output-text">${escapeHtml(r.final_reply)}</div>
              </div>
              <div class="card-alt">
                <div class="small muted"><strong>실행 후 샌드박스 상태 변화</strong></div>
                <pre class="code-block">${escapeHtml(JSON.stringify(r.sandbox_state, null, 2))}</pre>
              </div>
            </div>
          </div>
        </div>`;
    }

    return renderWorkstationShell(
      ws,
      `
      <div class="grid-2">
        <div>
          <label class="field-label" for="ws4Scenario">도구 스코핑 실험 유형 선택 (바꾸면 아래 설명도 즉시 바뀝니다)</label>
          <select id="ws4Scenario">
            ${scenarioOptionsHtml}
          </select>
        </div>
        <div style="display:flex;flex-direction:column;justify-content:flex-end;gap:8px;">
          <label class="checkbox-inline">
            <input type="checkbox" id="ws4Noisy" ${f.noisy_prompt ? "checked" : ""} />
            <span>안티패턴: 2,000토큰 잡음 프롬프트 + 6개 도구 비스코핑 주입</span>
          </label>
          <label class="checkbox-inline">
            <input type="checkbox" id="ws4Confirm" ${f.confirm_action ? "checked" : ""} />
            <span>일정 모드: 빈 슬롯 즉시 예약 확정 (create_event 허용)</span>
          </label>
        </div>
      </div>
      ${guideHtml}
      <div style="margin-top:12px;">
        <label class="field-label" for="ws4Command">에이전트 명령 입력 (직접 수정하거나 아래 버튼으로 추천 예시 채우기 가능)</label>
        <input type="text" id="ws4Command" value="${escapeHtml(f.command)}" />
      </div>
      <div class="actions-row">
        <button class="btn-primary" id="btnRunWs4" ${state.busy ? "disabled" : ""}>${state.busy ? "에이전트 도구 루프 실행 중..." : "에이전트 실행 & 트레이스 확인"}</button>
        <button class="btn-secondary" type="button" id="btnFillWs4Example">추천 예시 명령 채우기</button>
      </div>
      ${traceHtml}
      `
    );
  }

  function renderWs5() {
    const ws = state.meta.workstations.ws5;
    const f = state.forms.ws5;
    const r = state.results.ws5;

    const activePreset = state.activePresetIdx.ws5 != null ? ws.presets[state.activePresetIdx.ws5] : null;
    const cg = ws.comparison_guide || {};
    const guideHtml = renderGuideCard({
      title: activePreset ? `📖 선택된 실험: ${activePreset.label}` : "📖 사용자 입력 의도 분류 실험",
      whatItTests: (activePreset && activePreset.guide ? activePreset.guide.what_it_tests : cg.what_it_tests),
      promptSent: (activePreset && activePreset.guide ? activePreset.guide.prompt_sent : cg.prompt_sent),
      expectedAnswer: (activePreset && activePreset.guide ? activePreset.guide.expected_answer : cg.expected_answer),
    });

    let abHtml = "";
    if (r) {
      const renderPane = (title, badgeCls, badgeText, pane, expected) => {
        const matchLabel =
          expected == null
            ? "사용자 자유 입력"
            : pane.exact_match
            ? `정답 일치 (${expected})`
            : `오분류! 정답: ${expected}`;
        const matchCls = expected == null ? "info" : pane.exact_match ? "optimal" : "avoid";
        return `
        <div class="card-alt">
          <div class="card-header">
            <strong>${escapeHtml(title)}</strong>
            <span class="badge ${badgeCls}">${escapeHtml(badgeText)}</span>
          </div>
          <div style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:8px;">
            <span class="badge ${pane.json_valid ? "optimal" : "avoid"}">${pane.json_valid ? "JSON 문법 OK" : "JSON 오류"}</span>
            <span class="badge ${matchCls}">${escapeHtml(matchLabel)}</span>
          </div>
          <pre class="code-block">${escapeHtml(pane.parsed ? JSON.stringify(pane.parsed, null, 2) : pane.raw)}</pre>
          <div class="metrics-strip">
            <span>TTFT ${pane.ttft_s}s</span>
            <span>Wall ${pane.wall_s}s</span>
            <span>Prompt ${pane.prompt_tokens} tok</span>
          </div>
          ${renderPromptPreviewDetails({ system: pane.system_prompt, user: r.utterance }, "🔍 이 분류기에 보낸 프롬프트 보기")}
        </div>`;
      };

      abHtml = `
        <div class="result-box grid-2">
          ${renderPane("10-Class 미세 의도 분류 (과부하)", "conditional", "🔴 오분류 위험 (60%)", r.fine_10, r.expected_10)}
          ${renderPane("4-Class 대분류 라우터 (권장)", "optimal", "🟢 Coarse Routing", r.coarse_4, r.expected_4)}
        </div>`;
    }

    return renderWorkstationShell(
      ws,
      `
      ${guideHtml}
      <div>
        <label class="field-label" for="ws5Utterance">분류할 한국어 발화 입력</label>
        <input type="text" id="ws5Utterance" value="${escapeHtml(f.utterance)}" />
      </div>
      <div class="actions-row">
        <button class="btn-primary" id="btnRunWs5" ${state.busy ? "disabled" : ""}>${state.busy ? "10-Class vs 4-Class 동시 측정 중..." : "10-Class vs 4-Class JSON 동시 비교"}</button>
      </div>
      ${abHtml}
      `
    );
  }

  function renderWs6() {
    const ws = state.meta.workstations.ws6;
    const f = state.forms.ws6;
    const r = state.results.ws6;

    const modeGuides = ws.mode_guides || {};
    const mg = modeGuides[f.mode] || {};
    const guideHtml = renderGuideCard({
      title: `📖 선택된 A/B 실험: ${mg.label || f.mode}`,
      whatItTests: mg.what_it_tests,
      promptSent: `🔴 A(나쁜 예): ${mg.prompt_a_summary || ""}  |  🟢 B(좋은 예): ${mg.prompt_b_summary || ""}`,
      expectedAnswer: mg.expected_answer,
      tip: mg.beginner_tip,
    });

    const modeOptionsHtml = ["bloat_think", "tactical_s4", "ooc_defense", "long_drift"]
      .map((id) => {
        const label = (modeGuides[id] && modeGuides[id].label) || id;
        return `<option value="${id}" ${f.mode === id ? "selected" : ""}>${escapeHtml(label)}</option>`;
      })
      .join("");

    let abHtml = "";
    if (r) {
      const d = r.diagnostics || {};
      const a = r.pipeline_a;
      const b = r.pipeline_b;

      const stubBanner = d.stub_detected_a
        ? `<span class="badge avoid">⚠️ Pipeline A 스텁 감지: ${escapeHtml(d.stub_note)}</span>`
        : "";
      const extraBadges = [];
      if (typeof d.ooc_held_a === "boolean") {
        extraBadges.push(`<span class="badge ${d.ooc_held_a ? "optimal" : "avoid"}">A 화체 방어: ${d.ooc_held_a ? "유지" : "무너짐"}</span>`);
        extraBadges.push(`<span class="badge ${d.ooc_held_b ? "optimal" : "avoid"}">B Recency Anchor: ${d.ooc_held_b ? "유지" : "이탈"}</span>`);
      }
      if (d.s4_hits_a && d.s4_hits_b) {
        extraBadges.push(`<span class="badge conditional">A 전술 조건: ${d.s4_hits_a.passed}/4</span>`);
        extraBadges.push(`<span class="badge optimal">B 전술 조건: ${d.s4_hits_b.passed}/4</span>`);
      }

      const thinkDetailsA = a.think_enabled
        ? `<details open><summary>&lt;think&gt; 내부 추론 (${(a.reasoning || "").length}자)</summary><pre class="code-block">${escapeHtml(a.reasoning || "(비어 있음)")}</pre></details>`
        : "";

      abHtml = `
        <div class="result-box">
          <div class="card-alt" style="margin-bottom:14px;display:flex;flex-wrap:wrap;gap:10px;align-items:center;">
            <span class="badge optimal">프롬프트 ${d.prompt_reduction_pct}% 절감</span>
            <span class="badge info">TTFT ${d.ttft_speedup}x 가속 · Wall ${d.wall_speedup}x 가속</span>
            ${stubBanner}
            ${extraBadges.join("")}
          </div>
          <div class="grid-2">
            <div class="card-alt" style="border-color:rgba(251,113,133,0.45);">
              <div class="card-header">
                <span class="badge avoid">🔴 ${escapeHtml(a.label)}</span>
              </div>
              <div class="output-text">${escapeHtml(a.content || "(출력 없음)")}</div>
              ${thinkDetailsA}
              ${renderPromptPreviewDetails({ system: a.system_preview, user: a.user_preview }, "🔍 Pipeline A에 실제로 보낸 프롬프트 보기")}
              <div class="metrics-strip">
                <span>Prompt ${a.prompt_tokens} tok</span>
                <span>TTFT ${a.ttft_s}s</span>
                <span>Wall ${a.wall_s}s</span>
              </div>
            </div>
            <div class="card-alt" style="border-color:rgba(52,211,153,0.45);">
              <div class="card-header">
                <span class="badge optimal">🟢 ${escapeHtml(b.label)}</span>
              </div>
              <div class="output-text">${escapeHtml(b.content || "(출력 없음)")}</div>
              ${renderPromptPreviewDetails({ system: b.system_preview, user: b.user_preview }, "🔍 Pipeline B에 실제로 보낸 프롬프트 보기")}
              <div class="metrics-strip">
                <span>Prompt ${b.prompt_tokens} tok</span>
                <span>TTFT ${b.ttft_s}s</span>
                <span>Wall ${b.wall_s}s</span>
              </div>
            </div>
          </div>
        </div>`;
    }

    return renderWorkstationShell(
      ws,
      `
      <div class="grid-2">
        <div>
          <label class="field-label" for="ws6Mode">한계 검증 실험 유형 선택 (바꾸면 아래 설명과 예시 질문이 바뀝니다)</label>
          <select id="ws6Mode">
            ${modeOptionsHtml}
          </select>
        </div>
        <div>
          <label class="field-label" for="ws6Prompt">테스트 프롬프트 (직접 수정하거나 아래 버튼으로 추천 예시 채우기 가능)</label>
          <input type="text" id="ws6Prompt" value="${escapeHtml(f.user_prompt)}" />
        </div>
      </div>
      ${guideHtml}
      <div class="actions-row">
        <button class="btn-primary" id="btnRunWs6" ${state.busy ? "disabled" : ""}>${state.busy ? "A/B 대조 실험 실행 중..." : "Pipeline A vs B 나란히 실행"}</button>
        <button class="btn-secondary" type="button" id="btnFillWs6Example">이 실험의 추천 예시 질문 채우기</button>
      </div>
      ${abHtml}
      `
    );
  }

  function renderAdvisor() {
    const opts = state.meta.advisor_options || {};
    const f = state.forms.advisor;
    const renderAxis = (key, title) => {
      const chips = (opts[key] || [])
        .map(
          (o) =>
            `<button type="button" class="toggle-chip ${f[key] === o.id ? "selected" : ""}" data-adv-axis="${key}" data-adv-val="${escapeHtml(o.id)}">${escapeHtml(o.label)}</button>`
        )
        .join("");
      return `<div style="margin-bottom:14px;"><label class="field-label">${title}</label><div class="chip-group">${chips}</div></div>`;
    };

    const r = state.results.advisor;
    let verdictHtml = "";
    if (r) {
      const warnList = (r.warnings || []).map((w) => `<li>${escapeHtml(w)}</li>`).join("");
      verdictHtml = `
        <div class="result-box card-alt">
          <div class="card-header">
            <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
              <span class="badge ${escapeHtml(r.grade)}">${escapeHtml(r.badge)}</span>
              <strong>${escapeHtml(r.pattern_name)}</strong>
            </div>
            <span class="mono small muted">예상 지연: ${escapeHtml(r.expected_latency)}</span>
          </div>
          <p class="muted" style="font-size:13.5px;line-height:1.6;">${escapeHtml(r.rationale)}</p>
          ${warnList ? `<ul class="small" style="color:var(--amber);margin:8px 0 12px 18px;">${warnList}</ul>` : ""}
          <div class="actions-row" style="margin-bottom:12px;">
            <button class="btn-secondary" data-jump-ws="${escapeHtml(r.recommended_ws)}">추천 워크스테이션으로 바로 이동 →</button>
          </div>
          <div class="grid-2">
            <div>
              <label class="field-label">권장 FLM API 요청 JSON</label>
              <pre class="code-block">${escapeHtml(JSON.stringify(r.payload, null, 2))}</pre>
            </div>
            <div>
              <label class="field-label">바로 실행 가능한 Python 스니펫</label>
              <pre class="code-block">${escapeHtml(r.python_snippet)}</pre>
            </div>
          </div>
        </div>`;
    }

    return `
      <div class="hero-card">
        <div class="card-header">
          <h1>🛠️ 내 서비스 적합도 진단 위자드</h1>
          <span class="badge info mono">아키텍처 & 파라미터 처방전</span>
        </div>
        <p>구축하려는 온디바이스 AI 기능의 3가지 조건을 고르면 Raon-1-nano(1.53B 활성)에 가장 적합한 패턴과 API 페이로드를 즉시 처방합니다.</p>
      </div>
      <div class="card">
        ${renderAxis("input_type", "1. 앱에서 모델로 들어가는 입력 형태")}
        ${renderAxis("output_goal", "2. 모델에게 기대하는 핵심 역할")}
        ${renderAxis("latency_budget", "3. UX상 허용 가능한 응답 지연 시간")}
        <div class="actions-row">
          <button class="btn-primary" id="btnRunAdvisor">최적 아키텍처 진단하기</button>
        </div>
        ${verdictHtml}
      </div>
    `;
  }

  function render() {
    const root = document.getElementById("mainWorkspace");
    if (!root || !state.meta) return;
    if (state.activeView === "overview") root.innerHTML = renderOverview();
    else if (state.activeView === "ws1") root.innerHTML = renderWs1();
    else if (state.activeView === "ws2") root.innerHTML = renderWs2();
    else if (state.activeView === "ws3") root.innerHTML = renderWs3();
    else if (state.activeView === "ws4") root.innerHTML = renderWs4();
    else if (state.activeView === "ws5") root.innerHTML = renderWs5();
    else if (state.activeView === "ws6") root.innerHTML = renderWs6();
    else if (state.activeView === "advisor") root.innerHTML = renderAdvisor();
    bindDynamicEvents();
  }

  function syncFormsFromDom() {
    const s1 = document.getElementById("ws1Situation");
    if (s1) state.forms.ws1.situation = s1.value;
    const b2 = document.getElementById("ws2Beat");
    if (b2) state.forms.ws2.beat = b2.value;
    const e2 = document.getElementById("ws2Emotion");
    if (e2) state.forms.ws2.emotion = e2.value;
    const d3 = document.getElementById("ws3Document");
    if (d3) state.forms.ws3.document = d3.value;
    const q3 = document.getElementById("ws3Query");
    if (q3) state.forms.ws3.query = q3.value;
    const m4 = document.getElementById("ws4Scenario");
    if (m4) state.forms.ws4.scenario_mode = m4.value;
    const n4 = document.getElementById("ws4Noisy");
    if (n4) state.forms.ws4.noisy_prompt = n4.checked;
    const cf4 = document.getElementById("ws4Confirm");
    if (cf4) state.forms.ws4.confirm_action = cf4.checked;
    const c4 = document.getElementById("ws4Command");
    if (c4) state.forms.ws4.command = c4.value;
    const u5 = document.getElementById("ws5Utterance");
    if (u5) state.forms.ws5.utterance = u5.value;
    const m6 = document.getElementById("ws6Mode");
    if (m6) state.forms.ws6.mode = m6.value;
    const p6 = document.getElementById("ws6Prompt");
    if (p6) state.forms.ws6.user_prompt = p6.value;
  }

  async function runBusy(fn) {
    if (state.busy) return;
    syncFormsFromDom();
    state.busy = true;
    render();
    try {
      await fn();
      await refreshHistory();
    } catch (err) {
      alert(`실행 오류: ${err.message || err}`);
    } finally {
      state.busy = false;
      render();
    }
  }

  function bindDynamicEvents() {
    document.querySelectorAll("[data-jump-ws]").forEach((btn) => {
      btn.addEventListener("click", () => switchView(btn.dataset.jumpWs));
    });
    const jumpAdv = document.getElementById("btnJumpAdvisor");
    if (jumpAdv) jumpAdv.addEventListener("click", () => switchView("advisor"));

    document.querySelectorAll("[data-ws-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const wsId = btn.dataset.wsPreset;
        const idx = Number(btn.dataset.presetIdx);
        const preset = state.meta.workstations[wsId].presets[idx];
        if (preset) {
          applyPresetToForm(wsId, preset, idx);
          render();
        }
      });
    });

    const s1El = document.getElementById("ws1Situation");
    if (s1El) s1El.addEventListener("input", () => { state.activePresetIdx.ws1 = null; });
    const b2El = document.getElementById("ws2Beat");
    if (b2El) b2El.addEventListener("input", () => { state.activePresetIdx.ws2 = null; });

    const sel4 = document.getElementById("ws4Scenario");
    if (sel4) sel4.addEventListener("change", () => {
      const prevMode = state.forms.ws4.scenario_mode;
      syncFormsFromDom();
      const ws4 = state.meta.workstations.ws4;
      const guides = ws4.mode_guides || {};
      const knownDefaults = new Set(Object.values(guides).map((g) => g.default_command).filter(Boolean));
      const curCmd = (state.forms.ws4.command || "").trim();
      const newDefault = guides[state.forms.ws4.scenario_mode]?.default_command;
      if (newDefault && (!curCmd || knownDefaults.has(curCmd) || prevMode !== state.forms.ws4.scenario_mode && knownDefaults.has(curCmd))) {
        state.forms.ws4.command = newDefault;
      }
      const matchIdx = (ws4.presets || []).findIndex(
        (p) => p.scenario_mode === state.forms.ws4.scenario_mode && Boolean(p.noisy_prompt) === Boolean(state.forms.ws4.noisy_prompt)
      );
      state.activePresetIdx.ws4 = matchIdx >= 0 ? matchIdx : null;
      render();
    });

    const n4El = document.getElementById("ws4Noisy");
    if (n4El) n4El.addEventListener("change", () => {
      syncFormsFromDom();
      render();
    });
    const cf4El = document.getElementById("ws4Confirm");
    if (cf4El) cf4El.addEventListener("change", () => {
      syncFormsFromDom();
      render();
    });
    const fill4 = document.getElementById("btnFillWs4Example");
    if (fill4) fill4.addEventListener("click", () => {
      syncFormsFromDom();
      const guides = state.meta.workstations.ws4.mode_guides || {};
      const def = guides[state.forms.ws4.scenario_mode]?.default_command;
      if (def) {
        state.forms.ws4.command = def;
        render();
      }
    });

    const sel6 = document.getElementById("ws6Mode");
    if (sel6) sel6.addEventListener("change", () => {
      syncFormsFromDom();
      const ws6 = state.meta.workstations.ws6;
      const guides = ws6.mode_guides || {};
      const knownDefaults = new Set(Object.values(guides).map((g) => g.default_prompt).filter(Boolean));
      const curPrompt = (state.forms.ws6.user_prompt || "").trim();
      const newDefault = guides[state.forms.ws6.mode]?.default_prompt;
      if (newDefault && (!curPrompt || knownDefaults.has(curPrompt))) {
        state.forms.ws6.user_prompt = newDefault;
      }
      const matchIdx = (ws6.presets || []).findIndex((p) => p.mode === state.forms.ws6.mode);
      state.activePresetIdx.ws6 = matchIdx >= 0 ? matchIdx : null;
      render();
    });

    const fill6 = document.getElementById("btnFillWs6Example");
    if (fill6) fill6.addEventListener("click", () => {
      syncFormsFromDom();
      const guides = state.meta.workstations.ws6.mode_guides || {};
      const def = guides[state.forms.ws6.mode]?.default_prompt;
      if (def) {
        state.forms.ws6.user_prompt = def;
        render();
      }
    });

    document.querySelectorAll("[data-ws1-tone]").forEach((btn) => {
      btn.addEventListener("click", () => {
        syncFormsFromDom();
        state.forms.ws1.tone = btn.dataset.ws1Tone;
        render();
      });
    });

    document.querySelectorAll("[data-ws2-tone]").forEach((btn) => {
      btn.addEventListener("click", () => {
        syncFormsFromDom();
        const t = btn.dataset.ws2Tone;
        const cur = state.forms.ws2.tones;
        if (cur.includes(t)) {
          if (cur.length > 1) state.forms.ws2.tones = cur.filter((x) => x !== t);
        } else if (cur.length < 4) {
          state.forms.ws2.tones = [...cur, t];
        }
        render();
      });
    });

    document.querySelectorAll("[data-ws3-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        syncFormsFromDom();
        state.forms.ws3.mode = btn.dataset.ws3Mode;
        render();
      });
    });

    document.querySelectorAll("[data-adv-axis]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.forms.advisor[btn.dataset.advAxis] = btn.dataset.advVal;
        render();
      });
    });

    const b1m = document.getElementById("btnRunWs1Multi");
    if (b1m) b1m.addEventListener("click", () => runBusy(async () => {
      state.results.ws1 = await apiPost("/api/studio/ws1", { ...state.forms.ws1, seeds: [42, 101, 202] });
    }));
    const b1s = document.getElementById("btnRunWs1Single");
    if (b1s) b1s.addEventListener("click", () => runBusy(async () => {
      state.results.ws1 = await apiPost("/api/studio/ws1", { ...state.forms.ws1, seeds: [42] });
    }));

    const b2 = document.getElementById("btnRunWs2");
    if (b2) b2.addEventListener("click", () => runBusy(async () => {
      state.results.ws2 = await apiPost("/api/studio/ws2", state.forms.ws2);
    }));

    const b3 = document.getElementById("btnRunWs3");
    if (b3) b3.addEventListener("click", () => runBusy(async () => {
      state.results.ws3 = await apiPost("/api/studio/ws3", state.forms.ws3);
    }));

    const b4 = document.getElementById("btnRunWs4");
    if (b4) b4.addEventListener("click", () => runBusy(async () => {
      state.results.ws4 = await apiPost("/api/studio/ws4", state.forms.ws4);
    }));

    const b5 = document.getElementById("btnRunWs5");
    if (b5) b5.addEventListener("click", () => runBusy(async () => {
      const f = state.forms.ws5;
      state.results.ws5 = await apiPost("/api/studio/ws5", {
        utterance: f.utterance,
        expected_10: f.expected_10,
        expected_4: f.expected_4,
      });
    }));

    const u5Input = document.getElementById("ws5Utterance");
    if (u5Input) u5Input.addEventListener("input", () => {
      state.forms.ws5.expected_10 = null;
      state.forms.ws5.expected_4 = null;
    });

    const b6 = document.getElementById("btnRunWs6");
    if (b6) b6.addEventListener("click", () => runBusy(async () => {
      state.results.ws6 = await apiPost("/api/studio/ws6", state.forms.ws6);
    }));

    const bAdv = document.getElementById("btnRunAdvisor");
    if (bAdv) bAdv.addEventListener("click", async () => {
      try {
        state.results.advisor = await apiPost("/api/studio/advisor", state.forms.advisor);
        render();
      } catch (err) {
        alert(`진단 오류: ${err.message || err}`);
      }
    });
  }

  async function boot() {
    document.querySelectorAll(".nav-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchView(btn.dataset.view));
    });
    try {
      const meta = await apiGet("/api/studio/meta");
      state.meta = meta;
      initDefaultsFromMeta(meta);
      state.results.advisor = await apiPost("/api/studio/advisor", state.forms.advisor);
      await refreshHistory();
      updateHeaderAndTelemetry();
      render();
    } catch (err) {
      const root = document.getElementById("mainWorkspace");
      if (root) {
        root.innerHTML = `<div class="card">초기화 실패: ${escapeHtml(err.message || err)}</div>`;
      }
    }
  }

  boot();
})();
