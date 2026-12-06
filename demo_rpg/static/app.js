let state = null;
let currentScreen = "map";
let activeRegionId = "citadel_library";
let activeNpcId = "elara";
let activeLabTab = "knowledge";
let labOpen = false;
let isStreaming = false;
let warmPollTimer = null;

function esc(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function moodTag(aff) {
  if (aff >= 20) return { text: "우호", color: "var(--green)" };
  if (aff <= -20) return { text: "적대", color: "var(--red)" };
  return { text: "중립", color: "var(--gold)" };
}

function portraitFallback(npc) {
  const initial = encodeURIComponent(npc.name[0]);
  return `data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='200' height='200'><rect width='200' height='200' fill='%23182235'/><text x='50%' y='54%' dominant-baseline='middle' text-anchor='middle' font-size='78' fill='%23f0b95b' font-family='sans-serif'>${initial}</text></svg>`;
}

async function fetchState() {
  const r = await fetch("/api/state");
  state = await r.json();
  renderAll();
  const anyWarming = Object.values(state.npcs).some(n => n.warm_state === "warming");
  if (anyWarming && !warmPollTimer) {
    warmPollTimer = setTimeout(async () => {
      warmPollTimer = null;
      await fetchState();
    }, 1200);
  }
}

async function resetGame() {
  if (!confirm("게임을 초기화하고 Act I부터 새로 시작할까요?")) return;
  const r = await fetch("/api/reset", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
  state = await r.json();
  showWorldMap();
  renderAll();
}

function setScreen(name) {
  currentScreen = name;
  document.getElementById("screenMap").classList.toggle("active", name === "map");
  document.getElementById("screenRegion").classList.toggle("active", name === "region");
  document.getElementById("screenDialogue").classList.toggle("active", name === "dialogue");
}

function showWorldMap() {
  setScreen("map");
  renderAll();
}

async function enterRegion(regionId) {
  activeRegionId = regionId;
  const reg = state.regions[regionId];
  if (reg && reg.npcs.length) activeNpcId = reg.npcs[0];
  setScreen("region");
  const r = await fetch("/api/enter_region", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ region_id: regionId }),
  });
  state = await r.json();
  renderAll();
  const anyWarming = Object.values(state.npcs).some(n => n.warm_state === "warming");
  if (anyWarming) {
    setTimeout(fetchState, 1200);
  }
}

function openDossier(npcId) {
  activeNpcId = npcId;
  const n = state.npcs[npcId];
  const nat = state.nations[n.nation_id];
  const natMood = moodTag(nat.affinity);
  const secretsHtml = n.gated_secrets.map(s => `
    <div style="margin-bottom:5px;padding:4px 6px;border-radius:5px;background:${s.unlocked ? '#163522' : '#1f1929'};border:1px solid ${s.unlocked ? '#2a6340' : '#3a2d4c'};">
      ${s.unlocked ? '🔓' : '🔒'} <strong>${s.unlocked ? esc(s.label) : '비공개 기밀 (조건 미달)'}</strong>
      <div style="font-size:10.5px;color:var(--muted);">해금 조건: ${esc(s.condition_text)}</div>
    </div>
  `).join("");
  const rumorsHtml = n.gossip_log.length
    ? n.gossip_log.map(g => `<div>• ${esc(g)}</div>`).join("")
    : `<div style="color:var(--muted)">아직 타 지역에서 전해 들은 소문이 없습니다.</div>`;

  document.getElementById("dossierCard").innerHTML = `
    <div class="dossier-head">
      <img src="${n.portrait}" onerror="this.src='${portraitFallback(n)}'" class="npc-portrait-md" style="width:116px;height:116px;" />
      <div style="flex:1;">
        <div style="display:flex;justify-content:space-between;align-items:center;">
          <h2 style="margin:0;color:var(--gold);">${esc(n.name)} <span style="font-size:13px;font-weight:400;color:var(--muted)">· ${esc(n.title)}</span></h2>
          <span class="pill ${n.warm_state}">${n.warm_state === 'warm' ? 'NPU WARM' : n.warm_state === 'warming' ? '예열 중...' : 'COLD'}</span>
        </div>
        <div style="font-size:12px;color:var(--muted);margin:4px 0 8px;">소속: <strong style="color:${nat.color}">${esc(nat.name)}</strong> (친화도 ${nat.affinity >= 0 ? '+'+nat.affinity : nat.affinity} · <span style="color:${natMood.color}">${natMood.text}</span>) · 개인 신뢰 ${n.trust >= 0 ? '+'+n.trust : n.trust}</div>
        <div style="font-size:12.5px;line-height:1.5;">${esc(n.bio)}</div>
        <div style="font-size:11.5px;color:var(--cyan);margin-top:6px;">말투/성격: ${esc(n.speech_style)}</div>
      </div>
    </div>
    <div class="dossier-grid">
      <div class="info-box">
        <h4>📜 메인 퀘스트 역할</h4>
        <div>${esc(n.quest_role)}</div>
        <h4 style="margin-top:10px;">📖 공개 지식</h4>
        ${n.public_knowledge.map(k => `<div>• ${esc(k)}</div>`).join("")}
      </div>
      <div class="info-box">
        <h4>🔐 조건부 기밀 (${n.gated_secrets.filter(s=>s.unlocked).length}/${n.gated_secrets.length} 해금)</h4>
        ${secretsHtml}
        <h4 style="margin-top:10px;">🗣️ 전해 들은 소문 (${n.gossip_log.length}건)</h4>
        ${rumorsHtml}
      </div>
    </div>
    <div style="display:flex;justify-content:flex-end;gap:10px;margin-top:16px;">
      <button onclick="closeModal('dossierModal')">닫기</button>
      <button class="gold-btn" onclick="startDialogue('${n.npc_id}')">💬 키보드로 대화하기</button>
    </div>
  `;
  document.getElementById("dossierModal").classList.add("open");
}

function closeModal(id) {
  document.getElementById(id).classList.remove("open");
}

function startDialogue(npcId) {
  closeModal("dossierModal");
  activeNpcId = npcId;
  setScreen("dialogue");
  renderAll();
  document.getElementById("dlgInput").focus();
}

function openCluesModal() {
  const clues = state.unlocked_clues;
  document.getElementById("cluesCard").innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid var(--border);padding-bottom:10px;">
      <h2 style="margin:0;color:var(--gold);">보유 단서 · 소지금 (${state.player_gold_solar} 솔라)</h2>
      <button onclick="closeModal('cluesModal')">닫기</button>
    </div>
    <div style="margin-top:12px;display:flex;flex-direction:column;gap:8px;">
      ${clues.length ? clues.map(c => `<div class="info-box"><h4>🔍 ${esc(c.title)}</h4><div>${esc(c.desc)}</div></div>`).join("") : '<div style="color:var(--muted)">아직 확보한 단서가 없습니다. 대도서관 엘라라와 대화해 조사를 시작하세요.</div>'}
    </div>
    <div class="info-box" style="margin-top:12px;">
      <h4>📖 조사관 연대기</h4>
      ${state.chronicle.map(line => `<div>• ${esc(line)}</div>`).join("")}
    </div>
  `;
  document.getElementById("cluesModal").classList.add("open");
}

function renderAll() {
  if (!state) return;
  // Top HUD
  document.getElementById("hudAct").textContent = state.quest.title;
  document.getElementById("hudObj").textContent = state.quest.objective;
  document.getElementById("clueCount").textContent = String(state.unlocked_clues.length);
  document.getElementById("hudNations").innerHTML = Object.values(state.nations).map(n => {
    const m = moodTag(n.affinity);
    return `<div class="nation-chip"><span class="nation-dot" style="background:${n.color}"></span><span>${esc(n.name)}</span><strong style="color:${m.color}">${n.affinity >= 0 ? '+'+n.affinity : n.affinity}</strong></div>`;
  }).join("");

  renderMap();
  if (currentScreen === "region") renderRegion();
  if (currentScreen === "dialogue") renderDialogue();
  if (labOpen) renderLabDrawer();

  if (state.ending && state.current_act === 5 && !document.getElementById("endingModal").dataset.shown) {
    document.getElementById("endingModal").dataset.shown = "1";
    openEndingModal();
  }
}

function renderMap() {
  const svg = document.getElementById("mapLines");
  const overlay = document.getElementById("mapOverlay");
  const regs = Object.values(state.regions);
  const drawn = new Set();
  let linesHtml = "";
  for (const r of regs) {
    for (const nb of r.neighbors) {
      const key = [r.region_id, nb].sort().join("-");
      if (drawn.has(key)) continue;
      drawn.add(key);
      const t = state.regions[nb];
      linesHtml += `<line x1="${r.coords.x}" y1="${r.coords.y}" x2="${t.coords.x}" y2="${t.coords.y}" stroke="rgba(240,185,91,0.38)" stroke-width="0.45" stroke-dasharray="1.2,0.8" />`;
    }
  }
  svg.innerHTML = linesHtml;

  const nationBadges = Object.values(state.nations).map(n => {
    const m = moodTag(n.affinity);
    return `<div class="nation-banner" style="left:${n.map_badge_pos.x}%;top:${n.map_badge_pos.y}%;border-color:${n.color};" onclick="enterRegion('${Object.values(state.regions).find(r=>r.nation_id===n.nation_id).region_id}')">
      <span class="nation-dot" style="background:${n.color}"></span>
      <span>${esc(n.name)}</span>
      <span style="color:${m.color}">${n.affinity >= 0 ? '+'+n.affinity : n.affinity}</span>
    </div>`;
  }).join("");

  const targetRegs = new Set(state.quest.target_regions || []);
  const regionPins = regs.map(r => {
    const isTarget = targetRegs.has(r.region_id);
    const isCur = state.current_region_id === r.region_id;
    const warmAll = r.npcs.every(id => state.npcs[id].warm_state === "warm");
    const warmingAny = r.npcs.some(id => state.npcs[id].warm_state === "warming");
    const wClass = warmAll ? "warm" : warmingAny ? "warming" : "cold";
    const wText = warmAll ? "WARM" : warmingAny ? "예열중" : "COLD";
    const npcNames = r.npcs.map(id => state.npcs[id].name).join("·");
    return `<div class="region-pin ${isTarget ? 'quest-target' : ''} ${isCur ? 'current' : ''}" style="left:${r.coords.x}%;top:${r.coords.y}%;" onclick="enterRegion('${r.region_id}')">
      <div class="pin-node">${isTarget ? '⭐' : '🏰'}</div>
      <div class="pin-label">
        <div class="pin-title">${esc(r.short_name)}</div>
        <div class="pin-sub"><span>${esc(npcNames)}</span> <span class="pill ${wClass}" style="padding:0 4px;font-size:9px;">${wText}</span></div>
      </div>
    </div>`;
  }).join("");

  overlay.innerHTML = nationBadges + regionPins;
}

function renderRegion() {
  const r = state.regions[activeRegionId];
  const nat = state.nations[r.nation_id];
  const targetNpcs = new Set(state.quest.target_npcs || []);
  const npcCards = r.npcs.map(nid => {
    const n = state.npcs[nid];
    const isTarget = targetNpcs.has(nid);
    const unlockedCnt = n.gated_secrets.filter(s => s.unlocked).length;
    return `<div class="npc-card" onclick="openDossier('${nid}')">
      <img src="${n.portrait}" onerror="this.src='${portraitFallback(n)}'" class="npc-portrait-md" />
      <div class="npc-card-body">
        <div style="display:flex;justify-content:space-between;align-items:center;">
          <strong style="font-size:15px;color:var(--gold);">${isTarget ? '⭐ ' : ''}${esc(n.name)}</strong>
          <span class="pill ${n.warm_state}">${n.warm_state === 'warm' ? 'WARM ('+n.last_warm_s+'s)' : n.warm_state === 'warming' ? '예열 중...' : 'COLD'}</span>
        </div>
        <div style="font-size:12px;color:var(--muted);">${esc(n.title)}</div>
        <div class="badge-row">
          ${n.role_badges.map(b => `<span class="role-badge">${esc(b)}</span>`).join("")}
        </div>
        <div style="font-size:11px;color:var(--muted);">신뢰도 ${n.trust >= 0 ? '+'+n.trust : n.trust} · 기밀 ${unlockedCnt}/${n.gated_secrets.length} · 소문 ${n.gossip_log.length}건 · 클릭하여 설정 보기</div>
      </div>
    </div>`;
  }).join("");

  const neighborBtns = r.neighbors.map(nbId => {
    const nb = state.regions[nbId];
    return `<button onclick="enterRegion('${nbId}')">➡ ${esc(nb.short_name)}</button>`;
  }).join("");

  document.getElementById("regionWrap").innerHTML = `
    <div class="region-hero">
      <div>
        <div style="font-size:12px;color:${nat.color};font-weight:700;">${esc(nat.name)} · ${esc(nat.subtitle)}</div>
        <h2 style="margin:4px 0 8px;font-size:22px;color:var(--text);">${esc(r.name)}</h2>
        <div style="font-size:13.5px;color:var(--muted);line-height:1.55;max-width:760px;">${esc(r.description)}</div>
      </div>
      <div style="display:flex;flex-direction:column;gap:8px;align-items:flex-end;">
        <button class="primary" onclick="showWorldMap()">🗺️ 대륙 지도로 돌아가기</button>
        <div style="font-size:11px;color:var(--cyan);">현재 목표 힌트: ${esc(state.quest.hint)}</div>
      </div>
    </div>
    <h3 style="margin:0;font-size:14px;color:var(--gold);">이 지역의 인물 (클릭해 설정 확인 후 대화 시작)</h3>
    <div class="npc-grid">${npcCards}</div>
    <div class="neighbor-bar">
      <span style="font-size:12px;color:var(--muted);">인접 지역으로 바로 이동:</span>
      ${neighborBtns}
    </div>
  `;
}

function renderDialogueSidebarAndClues() {
  if (!activeNpcId || !state.npcs[activeNpcId]) return;
  const n = state.npcs[activeNpcId];
  const nat = state.nations[n.nation_id];
  const natMood = moodTag(nat.affinity);
  document.getElementById("dlgSidebar").innerHTML = `
    <img src="${n.portrait}" onerror="this.src='${portraitFallback(n)}'" class="npc-portrait-lg" />
    <div>
      <div style="display:flex;justify-content:space-between;align-items:center;">
        <strong style="font-size:17px;color:var(--gold);">${esc(n.name)}</strong>
        <span class="pill ${n.warm_state}">${n.warm_state === 'warm' ? 'WARM' : n.warm_state}</span>
      </div>
      <div style="font-size:12px;color:var(--muted);">${esc(n.title)}</div>
    </div>
    <div class="lab-card" style="margin:0;">
      <div class="kv"><span>소속 국가</span><strong style="color:${nat.color}">${esc(nat.name)}</strong></div>
      <div class="kv"><span>국가 친화도</span><strong style="color:${natMood.color}">${nat.affinity >= 0 ? '+'+nat.affinity : nat.affinity} (${natMood.text})</strong></div>
      <div class="kv"><span>개인 신뢰도</span><strong>${n.trust >= 0 ? '+'+n.trust : n.trust}</strong></div>
      <div class="kv"><span>해금 기밀</span><strong>${n.gated_secrets.filter(s=>s.unlocked).length} / ${n.gated_secrets.length}</strong></div>
      <div class="kv"><span>전해 들은 소문</span><strong>${n.gossip_log.length}건</strong></div>
    </div>
    <div style="display:flex;gap:6px;">
      <button style="flex:1;" onclick="openDossier('${n.npc_id}')">설정 시트</button>
      <button style="flex:1;" onclick="enterRegion('${n.region_id}')">지역으로</button>
    </div>
    <div style="font-size:11px;color:var(--muted);line-height:1.45;">
      <strong>퀘스트 힌트:</strong> ${esc(state.quest.hint)}
    </div>
  `;

  const clueChips = state.unlocked_clues.map(c =>
    `<span class="clue-chip" onclick="insertPrompt('${esc(c.title)}에 대해 확인하고 싶습니다.')">🔍 ${esc(c.title)}</span>`
  ).join("");
  document.getElementById("dlgClueBar").innerHTML = `
    <span style="font-size:11px;color:var(--muted);">단서 인용:</span>
    ${clueChips || '<span style="font-size:11px;color:var(--muted)">보유 단서 없음</span>'}
  `;
}

function renderDialogue() {
  const n = state.npcs[activeNpcId];
  renderDialogueSidebarAndClues();

  const chatBox = document.getElementById("dlgChatLog");
  chatBox.innerHTML = n.dialogue_history.map(m => {
    const isU = m.role === "user";
    return `<div class="bubble ${isU ? 'user' : 'npc'}">
      <div class="bubble-meta"><span>${isU ? '조사관 (플레이어)' : esc(n.name)}</span></div>
      <div>${esc(m.content)}</div>
    </div>`;
  }).join("") || `<div id="dlgEmptyHint" style="color:var(--muted);font-size:13px;padding:12px;">${esc(n.name)}에게 첫 인사를 건네거나 궁금한 단서를 직접 키보드로 물어보세요.</div>`;
  chatBox.scrollTop = chatBox.scrollHeight;
}

function insertPrompt(txt) {
  const inp = document.getElementById("dlgInput");
  inp.value = inp.value ? `${inp.value} ${txt}` : txt;
  inp.focus();
}

async function sendDialogue() {
  if (isStreaming) return;
  const inp = document.getElementById("dlgInput");
  const text = inp.value.trim();
  if (!text) return;
  inp.value = "";
  isStreaming = true;
  document.getElementById("dlgSendBtn").disabled = true;

  const chatBox = document.getElementById("dlgChatLog");
  const n = state.npcs[activeNpcId];

  const emptyHint = document.getElementById("dlgEmptyHint");
  if (emptyHint) emptyHint.remove();

  const userDiv = document.createElement("div");
  userDiv.className = "bubble user";
  userDiv.innerHTML = `<div class="bubble-meta"><span>조사관 (플레이어)</span></div><div>${esc(text)}</div>`;
  chatBox.appendChild(userDiv);

  const npcDiv = document.createElement("div");
  npcDiv.className = "bubble npc";
  npcDiv.innerHTML = `<div class="bubble-meta"><strong>${esc(n.name)}</strong><span id="streamMeta">NPU 응답 생성 중...</span></div><div id="streamBody"></div><div id="streamEffects"></div>`;
  chatBox.appendChild(npcDiv);
  chatBox.scrollTop = chatBox.scrollHeight;

  const bodyEl = npcDiv.querySelector("#streamBody");
  const metaEl = npcDiv.querySelector("#streamMeta");
  const effEl = npcDiv.querySelector("#streamEffects");

  let replyAcc = "";
  let thinkAcc = "";

  try {
    const resp = await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ npc_id: activeNpcId, message: text }),
    });
    const reader = resp.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const blocks = buffer.split("\n\n");
      buffer = blocks.pop() || "";
      for (const blk of blocks) {
        let evName = "message";
        let dataLine = "";
        for (const ln of blk.split("\n")) {
          if (ln.startsWith("event:")) evName = ln.slice(6).trim();
          else if (ln.startsWith("data:")) dataLine += ln.slice(5).trim();
        }
        if (!dataLine) continue;
        const payload = JSON.parse(dataLine);
        if (evName === "think") {
          thinkAcc += payload.text;
          metaEl.textContent = `생각 중... (${thinkAcc.length}자)`;
        } else if (evName === "token") {
          replyAcc += payload.text;
          bodyEl.textContent = replyAcc;
          metaEl.textContent = "실시간 응답 중...";
          chatBox.scrollTop = chatBox.scrollHeight;
        } else if (evName === "done") {
          state = payload.state;
          renderDialogueSidebarAndClues();
          const tel = payload.telemetry;
          metaEl.textContent = `TTFT ${tel.ttft_s}s (${tel.prefill_tps} tok/s) · Dec ${tel.decode_tps} tok/s · LCP ${tel.lcp_overlap} tok`;
          bodyEl.textContent = payload.reply || replyAcc;
          let effHtml = "";
          for (const m of (payload.mutations || [])) {
            effHtml += `<span class="mutation-chip">✦ ${esc(m)}</span>`;
          }
          for (const r of (payload.new_rumors || [])) {
            effHtml += `<span class="rumor-chip">🗣️ [${esc(r.target_nation)}] ${esc(r.target_npc_name)}에게 소문 전파</span>`;
          }
          effEl.innerHTML = effHtml;
          if (labOpen) renderLabDrawer();
          // Sync HUD without wiping live bubble animations
          document.getElementById("hudAct").textContent = state.quest.title;
          document.getElementById("hudObj").textContent = state.quest.objective;
          document.getElementById("clueCount").textContent = String(state.unlocked_clues.length);
          document.getElementById("hudNations").innerHTML = Object.values(state.nations).map(nt => {
            const md = moodTag(nt.affinity);
            return `<div class="nation-chip"><span class="nation-dot" style="background:${nt.color}"></span><span>${esc(nt.name)}</span><strong style="color:${md.color}">${nt.affinity >= 0 ? '+'+nt.affinity : nt.affinity}</strong></div>`;
          }).join("");
          if (state.ending && state.current_act === 5) {
            openEndingModal();
          }
        }
      }
    }
  } finally {
    isStreaming = false;
    document.getElementById("dlgSendBtn").disabled = false;
    inp.focus();
  }
}

function openEndingModal() {
  const ed = state.ending;
  if (!ed) return;
  const th = state.telemetry_history;
  const avgDec = th.length ? (th.reduce((a, b) => a + b.decode_tps, 0) / th.length).toFixed(1) : "0";
  const avgTtft = th.length ? (th.reduce((a, b) => a + b.ttft_s, 0) / th.length).toFixed(2) : "0";
  document.getElementById("endingCard").innerHTML = `
    <h2 style="margin:0 0 8px;color:var(--gold);">${esc(ed.title)}</h2>
    <p style="font-size:14px;line-height:1.65;">${esc(ed.summary)}</p>
    <div class="dossier-grid">
      <div class="info-box">
        <h4>📊 최종 3대 국가 친화도</h4>
        ${Object.values(state.nations).map(n => `<div class="kv"><span>${esc(n.name)}</span><strong>${n.affinity >= 0 ? '+'+n.affinity : n.affinity}</strong></div>`).join("")}
      </div>
      <div class="info-box">
        <h4>⚡ Raon-1-nano NPU 세션 리포트</h4>
        <div class="kv"><span>총 대화 턴</span><strong>${th.length}턴</strong></div>
        <div class="kv"><span>평균 TTFT / Decode</span><strong>${avgTtft}s / ${avgDec} tok/s</strong></div>
        <div class="kv"><span>UTF-8 깨짐</span><strong>${th.reduce((a,b)=>a+(b.utf8_bad||0),0)}건</strong></div>
      </div>
    </div>
    <div style="display:flex;justify-content:flex-end;gap:10px;margin-top:16px;">
      <button onclick="closeModal('endingModal')">돌아보기</button>
      <button class="gold-btn" onclick="closeModal('endingModal');resetGame()">새 회차 플레이</button>
    </div>
  `;
  document.getElementById("endingModal").classList.add("open");
}

/* System Lab & NPU Telemetry Drawer */
function toggleLabDrawer() {
  labOpen = !labOpen;
  document.getElementById("labDrawer").classList.toggle("open", labOpen);
  document.querySelector(".stage").classList.toggle("drawer-open", labOpen);
  if (labOpen) renderLabDrawer();
}

function switchLabTab(tab) {
  activeLabTab = tab;
  document.querySelectorAll(".drawer-tab").forEach((el, idx) => {
    const names = ["knowledge", "affinity", "rumors", "npu"];
    el.classList.toggle("active", names[idx] === tab);
  });
  renderLabDrawer();
}

async function applyLabAffinity(nationId, val) {
  const r = await fetch("/api/lab/affinity", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ nation_id: nationId, affinity: Number(val) }),
  });
  state = await r.json();
  renderAll();
}

async function sendLabRumor() {
  const src = document.getElementById("labRumSrc").value;
  const tgt = document.getElementById("labRumTgt").value;
  const txt = document.getElementById("labRumTxt").value.trim();
  if (!txt) return;
  const r = await fetch("/api/lab/rumor", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ source_npc_id: src, target_npc_ids: [tgt], raw_event: txt }),
  });
  const data = await r.json();
  state = data.state;
  renderLabDrawer();
}

function renderLabDrawer() {
  if (!state) return;
  const body = document.getElementById("labBody");
  const n = state.npcs[activeNpcId];

  if (activeLabTab === "knowledge") {
    const audits = state.leak_audits.slice().reverse().map(a => `
      <div class="kv">
        <span>[${esc(a.npc_name)}] ${esc(a.user_preview)}</span>
        <span class="pill ${a.clean ? 'warm' : 'warn'}">${a.clean ? '격리 PASS' : '누수 ' + a.leaked_blindspots.length}</span>
      </div>
    `).join("");
    body.innerHTML = `
      <div class="lab-card">
        <h3>${esc(n.name)} 지식 매트릭스 (Ground Truth)</h3>
        <div style="color:var(--green);margin-bottom:4px;"><strong>공개 지식:</strong> ${n.public_knowledge.map(esc).join(" / ")}</div>
        <div style="color:var(--gold);margin-bottom:4px;"><strong>조건부 기밀:</strong> ${n.gated_secrets.map(s => (s.unlocked?'🔓':'🔒')+esc(s.label)).join(" / ")}</div>
        <div style="color:var(--red);"><strong>절대 비인지(Blindspots):</strong> ${n.blindspots.map(esc).join(" / ")}</div>
      </div>
      <div class="lab-card">
        <h3>실시간 Blindspot 누수 감사 로그</h3>
        ${audits || '<div style="color:var(--muted)">아직 대화 기록이 없습니다.</div>'}
      </div>
    `;
  } else if (activeLabTab === "affinity") {
    body.innerHTML = `
      <div class="lab-card">
        <h3>3대 국가 친화도 A/B 조작 실험기</h3>
        <div style="color:var(--muted);margin-bottom:8px;">슬라이더를 조절해 우호(+20↑)·적대(-20↓)로 바꾼 뒤 같은 질문을 하면 NPC 말투·기밀 해금이 즉시 변합니다.</div>
        ${Object.values(state.nations).map(nt => `
          <div style="margin-bottom:10px;">
            <div style="display:flex;justify-content:space-between;">
              <strong style="color:${nt.color}">${esc(nt.name)}</strong>
              <span id="affVal_${nt.nation_id}">${nt.affinity >= 0 ? '+'+nt.affinity : nt.affinity}</span>
            </div>
            <input type="range" min="-100" max="100" value="${nt.affinity}"
              oninput="document.getElementById('affVal_${nt.nation_id}').textContent=(this.value>=0?'+'+this.value:this.value)"
              onchange="applyLabAffinity('${nt.nation_id}', this.value)" />
          </div>
        `).join("")}
      </div>
    `;
  } else if (activeLabTab === "rumors") {
    const npcOpts = Object.values(state.npcs).map(x => `<option value="${x.npc_id}">${esc(x.name)}</option>`).join("");
    body.innerHTML = `
      <div class="lab-card">
        <h3>수동 소문 주입 테스트 (think=false)</h3>
        <div style="display:flex;gap:6px;margin-bottom:6px;">
          <select id="labRumSrc">${npcOpts}</select>
          <span style="align-self:center;">→</span>
          <select id="labRumTgt">${npcOpts}</select>
        </div>
        <input id="labRumTxt" type="text" placeholder="예: 잿빛 황무지 골렘 5기가 남하 중" style="width:100%;margin-bottom:6px;" />
        <button class="primary" style="width:100%;" onclick="sendLabRumor()">소문 생성 &amp; 주입</button>
      </div>
      <div class="lab-card">
        <h3>전파된 진영 관점 소문 로그 (${state.rumor_events.length}건)</h3>
        ${state.rumor_events.slice().reverse().map(r => `
          <div style="padding:5px 0;border-bottom:1px dashed #222c42;">
            <span class="pill warming">${esc(r.target_nation)} · ${esc(r.target_npc_name)}</span>
            <div style="margin-top:3px;">${esc(r.rumor_text)}</div>
          </div>
        `).join("") || '<div style="color:var(--muted)">아직 전파된 소문이 없습니다.</div>'}
      </div>
    `;
  } else {
    const t = n.tokens;
    const tot = Math.max(t.system_total, 1);
    const th = state.telemetry_history.slice().reverse();
    body.innerHTML = `
      <div class="lab-card">
        <h3>${esc(n.name)} 4-Tier Prefix 구조 (${n.warm_state.toUpperCase()})</h3>
        <div class="tier-bar">
          <div class="t0" style="width:${(100*t.tier0/tot).toFixed(1)}%"></div>
          <div class="t1" style="width:${(100*t.tier1/tot).toFixed(1)}%"></div>
          <div class="t2" style="width:${(100*t.tier2/tot).toFixed(1)}%"></div>
        </div>
        <div class="kv"><span>Tier 0 공용 세계관</span><strong>${t.tier0} tok</strong></div>
        <div class="kv"><span>Tier 1 진영 교리</span><strong>${t.tier1} tok</strong></div>
        <div class="kv"><span>Tier 2 기억·소문</span><strong>${t.tier2} tok</strong></div>
        <div class="kv"><span>총 불변 Prefix</span><strong>${t.system_total} tok</strong></div>
      </div>
      <div class="lab-card">
        <h3>실시간 NPU 턴 기록 (RAON_GAME_MODE=1 + MTP)</h3>
        ${th.map(h => `
          <div class="kv">
            <span>${esc(h.npc_name)} (${h.prompt_tokens} / LCP ${h.lcp_overlap})</span>
            <strong>TTFT ${h.ttft_s}s · ${h.decode_tps} tok/s</strong>
          </div>
        `).join("") || '<div style="color:var(--muted)">대화 턴이 아직 없습니다.</div>'}
      </div>
    `;
  }
}

fetchState();
