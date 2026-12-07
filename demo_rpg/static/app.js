let state = null;
let currentScreen = "map";
let activeRegionId = "citadel_library";
let activeNpcId = "elara";
let activeGroupSceneId = "library_council";
let activeLabTab = "knowledge";
let labOpen = false;
let isStreaming = false;
let warmPollTimer = null;
let prologueShown = false;
let prologueSlide = 0;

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

function modeBadge(mode) {
  const m = String(mode || "chat");
  if (m === "u2_beat") return { label: "⚡ U2 비트 변주 (think=OFF)", cls: "warm" };
  if (m.startsWith("tool_shop_")) return { label: "🛒 R2 상점 순차툴", cls: "cold" };
  if (m.startsWith("tool_handover_")) return { label: "🔍 R1 Read-Gate v2", cls: "warming" };
  if (m === "strategy") return { label: "🛡️ S4 전략모드 T=0.15", cls: "purple" };
  return { label: "💬 경량 자유대화 (think=OFF)", cls: "warm" };
}

let barkHideTimer = null;
function showBarkToast(bark) {
  const el = document.getElementById("barkToast");
  if (!el || !bark || !bark.text) return;
  el.innerHTML = `
    <img src="${esc(bark.portrait || '')}" onerror="this.style.display='none'" />
    <div style="flex:1;min-width:0;">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:2px;">
        <strong style="font-size:11.5px;color:var(--gold);">${esc(bark.speaker_name)} · 즉석 반응</strong>
        <span class="pill warm" style="font-size:9.5px;">⚡ U3 ${bark.wall_s ?? bark.ttft_s ?? ''}s</span>
      </div>
      <div style="font-size:12px;line-height:1.4;color:var(--text);">“${esc(bark.text)}”</div>
    </div>
    <button class="mini" onclick="document.getElementById('barkToast').classList.remove('open')">✕</button>
  `;
  el.classList.add("open");
  if (barkHideTimer) clearTimeout(barkHideTimer);
  barkHideTimer = setTimeout(() => el.classList.remove("open"), 9000);
}

function portraitFallback(npc) {
  const initial = encodeURIComponent(npc.name[0]);
  return `data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='200' height='200'><rect width='200' height='200' fill='%23182235'/><text x='50%' y='54%' dominant-baseline='middle' text-anchor='middle' font-size='78' fill='%23f0b95b' font-family='sans-serif'>${initial}</text></svg>`;
}

async function fetchState() {
  const r = await fetch("/api/state");
  state = await r.json();
  renderAll();
  if ((state.total_turns || 0) === 0 && !prologueShown && state.prologue_scenes && state.prologue_scenes.length) {
    prologueShown = true;
    openPrologueModal(0);
    fetch("/api/enter_region", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ region_id: "citadel_library" }),
    }).then(res => res.json()).then(s => {
      state = s;
      renderAll();
      setTimeout(fetchState, 1500);
    }).catch(() => {});
  }
  const anyWarming = Object.values(state.npcs).some(n => n.warm_state === "warming");
  if (anyWarming && !warmPollTimer) {
    warmPollTimer = setTimeout(async () => {
      warmPollTimer = null;
      await fetchState();
    }, 1200);
  }
}

async function resetGame() {
  if (!confirm("게임을 초기화하고 Day 1 · Act I부터 새로 시작할까요?")) return;
  const r = await fetch("/api/reset", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
  state = await r.json();
  prologueShown = true;
  document.getElementById("endingModal").dataset.shown = "";
  showWorldMap();
  renderAll();
  openPrologueModal(0);
  fetch("/api/enter_region", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ region_id: "citadel_library" }),
  }).then(res => res.json()).then(s => { state = s; renderAll(); setTimeout(fetchState, 1500); }).catch(() => {});
}

function setScreen(name) {
  currentScreen = name;
  document.getElementById("screenMap").classList.toggle("active", name === "map");
  document.getElementById("screenRegion").classList.toggle("active", name === "region");
  document.getElementById("screenDialogue").classList.toggle("active", name === "dialogue");
  document.getElementById("screenGroup").classList.toggle("active", name === "group");
}

function showWorldMap() {
  setScreen("map");
  renderAll();
}

function openRegionFromStrip() {
  enterRegion(activeRegionId || state.current_region_id || "citadel_library");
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
  if (anyWarming) setTimeout(fetchState, 1200);
}

function openGroupScreen(sceneId) {
  if (sceneId) {
    activeGroupSceneId = sceneId;
  } else {
    const match = Object.values(state.group_scenes || {}).find(sc => sc.region_id === activeRegionId);
    if (match) activeGroupSceneId = match.scene_id;
  }
  setScreen("group");
  renderAll();
  const gi = document.getElementById("groupInput");
  if (gi) gi.focus();
}

function closeModal(id) {
  document.getElementById(id).classList.remove("open");
}

/* ---------------------------------------------------------------------------
   Top HUD & CRPG Status Strip
--------------------------------------------------------------------------- */
function renderHudAndStrip() {
  const pl = state.player;
  document.getElementById("hudAct").textContent = state.quest.title;
  document.getElementById("hudObj").textContent = state.quest.objective;
  document.getElementById("clueCount").textContent = String(state.unlocked_clues.length);
  const totalInv = (pl.inventory || []).reduce((acc, x) => acc + (x.qty || 0), 0);
  document.getElementById("invCount").textContent = String(totalInv);

  document.getElementById("hudNations").innerHTML = Object.values(state.nations).map(n => {
    const m = moodTag(n.affinity);
    return `<div class="nation-chip"><span class="nation-dot" style="background:${n.color}"></span><span>${esc(n.name)}</span><strong style="color:${m.color}">${n.affinity >= 0 ? '+'+n.affinity : n.affinity}</strong></div>`;
  }).join("");

  const hpPct = Math.max(0, Math.min(100, Math.round(100 * pl.hp / pl.max_hp)));
  const mpPct = Math.max(0, Math.min(100, Math.round(100 * pl.mp / pl.max_mp)));
  const statusPills = (pl.statuses || []).map(s => `<span class="pill warn">⚠️ ${esc(s)}</span>`).join("")
    || `<span class="pill warm">상태 정상</span>`;
  const buffPills = (pl.buffs || []).map(b => `<span class="pill purple">🛡️ ${esc(b)}</span>`).join("");
  const compPill = state.companion_name
    ? `<span class="pill warming">🤝 동행: ${esc(state.companion_name)}</span>`
    : `<span class="pill cold">단독 조사 중</span>`;

  document.getElementById("playerStatusStrip").innerHTML = `
    <div class="meter-box">
      <strong style="color:#ff8f8f;">HP ${pl.hp}/${pl.max_hp}</strong>
      <div class="meter-track"><div class="meter-fill hp" style="width:${hpPct}%"></div></div>
    </div>
    <div class="meter-box">
      <strong style="color:var(--cyan);">MP ${pl.mp}/${pl.max_mp}</strong>
      <div class="meter-track"><div class="meter-fill mp" style="width:${mpPct}%"></div></div>
    </div>
    <span>🪙 <strong style="color:var(--gold);">${pl.gold_solar} 솔라</strong></span>
    <span>🌙 <strong>Day ${state.day}/${state.max_days} · ${esc(state.time_of_day)}</strong></span>
    ${statusPills}${buffPills}${compPill}
  `;
}

function renderAll() {
  if (!state) return;
  renderHudAndStrip();
  renderMap();
  if (currentScreen === "region") renderRegion();
  if (currentScreen === "dialogue") renderDialogue();
  if (currentScreen === "group") renderGroupScreen();
  if (labOpen) renderLabDrawer();

  if (state.ending && state.current_act === 5 && !document.getElementById("endingModal").dataset.shown) {
    document.getElementById("endingModal").dataset.shown = "1";
    openEndingModal();
  }
}

/* ---------------------------------------------------------------------------
   Modals (Prologue, Quest, Interlude, Dossier, Inventory/Clues, Encounter, Shop)
--------------------------------------------------------------------------- */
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
  const bagHtml = n.inventory_revealed
    ? (n.visible_inventory.length
        ? n.visible_inventory.map(it => `<span class="pill warm" style="margin:2px;">${it.icon} ${esc(it.name)} ×${it.qty}${it.quest_item ? ' 🔒' : ''}</span>`).join("")
        : `<span style="color:var(--muted);">소지품이 비어 있습니다.</span>`)
    : `<span class="pill cold">🔒 ? 미확인 (대화에서 소지품 조회 시 공개)</span>`;

  document.getElementById("dossierCard").innerHTML = `
    <div class="dossier-head">
      <img src="${n.portrait}" onerror="this.src='${portraitFallback(n)}'" class="npc-portrait-md" style="width:110px;height:110px;" />
      <div style="flex:1;">
        <div style="display:flex;justify-content:space-between;align-items:center;">
          <h2 style="margin:0;color:var(--gold);">${esc(n.name)} <span style="font-size:13px;font-weight:400;color:var(--muted)">· ${esc(n.title)}</span></h2>
          <span class="pill ${n.warm_state}">${n.warm_state === 'warm' ? 'NPU WARM' : n.warm_state === 'warming' ? '예열 중...' : 'COLD'}</span>
        </div>
        <div style="font-size:12px;color:var(--muted);margin:4px 0 6px;">소속: <strong style="color:${nat.color}">${esc(nat.name)}</strong> (친화도 ${nat.affinity >= 0 ? '+'+nat.affinity : nat.affinity} · <span style="color:${natMood.color}">${natMood.text}</span>) · 개인 신뢰 ${n.trust >= 0 ? '+'+n.trust : n.trust}</div>
        <div style="font-size:12.5px;line-height:1.5;">${esc(n.bio)}</div>
        <div style="font-size:11.5px;color:var(--cyan);margin-top:5px;">말투/성격: ${esc(n.speech_style)}</div>
        <div style="margin-top:7px;">${bagHtml}</div>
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
        ${n.gossip_log.length ? n.gossip_log.map(g => `<div>• ${esc(g)}</div>`).join("") : `<div style="color:var(--muted)">아직 소문이 없습니다.</div>`}
      </div>
    </div>
    <div style="display:flex;justify-content:flex-end;gap:10px;margin-top:14px;">
      ${n.recruitable ? `<button onclick="toggleCompanion('${n.npc_id}');closeModal('dossierModal')">${state.companion_id === n.npc_id ? '🤝 동행 해제' : '🤝 파티 동행 영입'}</button>` : ''}
      ${n.is_merchant ? `<button onclick="closeModal('dossierModal');openShopModal('${n.npc_id}')">🏪 상점 거래</button>` : ''}
      <button onclick="closeModal('dossierModal')">닫기</button>
      <button class="gold-btn" onclick="startDialogue('${n.npc_id}')">💬 대화 시작하기</button>
    </div>
  `;
  document.getElementById("dossierModal").classList.add("open");
}

function openPrologueModal(idx = 0) {
  const scenes = state.prologue_scenes || [];
  if (!scenes.length) return;
  prologueSlide = Math.max(0, Math.min(scenes.length - 1, idx));
  const sc = scenes[prologueSlide];
  const isLast = prologueSlide === scenes.length - 1;

  let visualHtml = "";
  if (prologueSlide === 0) {
    visualHtml = `<img src="/assets/world_map.jpg" alt="에텔가드 대륙" class="prologue-banner" />`;
  } else if (prologueSlide === 2 && state.npcs && state.npcs.elara) {
    visualHtml = `<div style="display:flex;align-items:center;gap:12px;padding:10px;background:var(--panel-2);border:1px solid var(--border-gold);border-radius:10px;margin-bottom:10px;">
      <img src="${state.npcs.elara.portrait}" style="width:62px;height:62px;border-radius:8px;object-fit:cover;border:1px solid var(--gold);" />
      <div>
        <div style="font-size:12px;color:var(--gold);font-weight:700;">첫 만남 대상 · 수석 서기관 엘라라</div>
        <div style="font-size:12px;color:var(--muted);margin-top:2px;">위치: 중앙 성소 · 대도서관 (은빛 성채령)</div>
      </div>
    </div>`;
  }

  let bodyExtra = "";
  if (sc.bullets) {
    bodyExtra = `<div class="info-box" style="margin-top:10px;">${sc.bullets.map(b => `<div style="margin-bottom:4px;">• ${esc(b)}</div>`).join("")}</div>`;
  } else if (sc.factions) {
    bodyExtra = `<div style="display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-top:10px;">
      ${sc.factions.map(f => `<div class="info-box" style="border-top:3px solid ${f.color};">
        <h4 style="color:${f.color};margin-bottom:6px;">${esc(f.name)}</h4>
        <div style="font-size:11.5px;color:var(--muted);">${esc(f.desc)}</div>
      </div>`).join("")}
    </div>`;
  }

  const dotsHtml = scenes.map((_, i) => `<span class="prologue-dot ${i === prologueSlide ? 'active' : ''}"></span>`).join("");
  const rightBtns = isLast
    ? `<button onclick="closeModal('prologueModal');showWorldMap()">🗺️ 대륙 지도 보기</button>
       <button class="gold-btn" onclick="closeModal('prologueModal');enterRegion('citadel_library')">⭐ 대도서관 입장 (엘라라·테오)</button>`
    : `<button onclick="closeModal('prologueModal')">건너뛰기</button>
       <button class="gold-btn" onclick="openPrologueModal(${prologueSlide + 1})">다음 (${prologueSlide + 1}/${scenes.length}) →</button>`;

  document.getElementById("prologueCard").innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
      <span class="pill cold">${esc(sc.badge)}</span>
      <div class="prologue-dots">${dotsHtml}</div>
    </div>
    ${visualHtml}
    <h2 style="margin:0 0 8px;color:var(--gold);">${esc(sc.title)}</h2>
    <div style="font-size:13.5px;line-height:1.65;white-space:pre-line;color:var(--text);">${esc(sc.body)}</div>
    ${bodyExtra}
    <div style="display:flex;justify-content:space-between;align-items:center;margin-top:16px;padding-top:12px;border-top:1px solid var(--border);">
      <div>${prologueSlide > 0 ? `<button onclick="openPrologueModal(${prologueSlide - 1})">← 이전</button>` : '<span style="font-size:11px;color:var(--cyan);">대도서관 NPC NPU 백그라운드 예열 중...</span>'}</div>
      <div style="display:flex;gap:8px;">${rightBtns}</div>
    </div>
  `;
  document.getElementById("prologueModal").classList.add("open");
}

function openQuestBriefingModal() {
  const q = state.quest;
  const targetBtns = (q.target_regions || []).map(rid => {
    const r = state.regions[rid];
    return `<button class="gold-btn" onclick="closeModal('questModal');enterRegion('${rid}')">📍 ${esc(r.name)} 이동</button>`;
  }).join("");
  const targetNpcText = (q.target_npcs || []).map(nid => state.npcs[nid]?.name || nid).join(", ");
  document.getElementById("questCard").innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid var(--border);padding-bottom:10px;">
      <h2 style="margin:0;color:var(--gold);">📜 ${esc(q.title)}</h2>
      <button onclick="closeModal('questModal')">닫기</button>
    </div>
    <div style="margin-top:12px;font-size:14px;line-height:1.6;">${esc(q.objective)}</div>
    <div class="dossier-grid">
      <div class="info-box"><h4>💡 진행 힌트</h4><div>${esc(q.hint)}</div></div>
      <div class="info-box">
        <h4>🧭 현재 목표</h4>
        <div>• 주요 인물: <strong>${esc(targetNpcText)}</strong></div>
        <div>• 시한: <strong>Day ${state.day}/${state.max_days} (${esc(state.time_of_day)})</strong> · <strong>${state.player_gold_solar} 솔라</strong></div>
      </div>
    </div>
    <div style="display:flex;justify-content:flex-end;gap:8px;margin-top:14px;flex-wrap:wrap;">
      <button onclick="closeModal('questModal');showWorldMap()">🗺️ 대륙 지도</button>
      ${targetBtns}
    </div>
  `;
  document.getElementById("questModal").classList.add("open");
}

function openInterludeModal(actNum) {
  const il = state.act_interludes && state.act_interludes[String(actNum)];
  if (!il) return;
  document.getElementById("interludeCard").innerHTML = `
    <span class="pill warm" style="margin-bottom:8px;">메인 퀘스트 진전</span>
    <h2 style="margin:4px 0 10px;color:var(--gold);">${esc(il.title)}</h2>
    <p style="font-size:13.5px;line-height:1.65;">${esc(il.summary)}</p>
    <div class="info-box" style="margin-top:10px;border-color:var(--border-gold);">
      <h4>🎯 다음 목표 · ${esc(il.next_region_label)}</h4>
      <div>${esc(il.next_objective)}</div>
    </div>
    <div style="display:flex;justify-content:flex-end;gap:8px;margin-top:16px;">
      <button onclick="closeModal('interludeModal')">현재 대화 계속</button>
      <button class="gold-btn" onclick="closeModal('interludeModal');enterRegion('${il.next_region_id}')">➡ ${esc(il.next_region_label)} 이동</button>
    </div>
  `;
  document.getElementById("interludeModal").classList.add("open");
}

async function useInventoryItem(itemId) {
  try {
    const r = await fetch("/api/use_item", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ item_id: itemId }),
    });
    const data = await r.json();
    if (!r.ok) { alert(data.error || "아이템 사용 실패"); return; }
    state = data.state;
    renderAll();
    openCluesModal(data.message);
  } catch (e) {
    alert(String(e));
  }
}

function openCluesModal(flashMsg = "") {
  const inv = state.player.inventory || [];
  const clues = state.unlocked_clues || [];
  const invHtml = inv.length
    ? inv.map(it => {
        const canUse = it.category === "consumable";
        return `<div class="item-row">
          <div>
            <strong>${it.icon} ${esc(it.name)} ×${it.qty}</strong> ${it.quest_item ? '<span class="pill warn">🔒 귀속</span>' : ''}
            <div style="font-size:11px;color:var(--muted);">${esc(it.effect)}</div>
          </div>
          <div>
            ${canUse ? `<button class="mini primary" onclick="useInventoryItem('${it.item_id}')">사용</button>` : `<span style="font-size:10.5px;color:var(--muted);">${it.quest_item ? '매각불가' : it.category === 'tactical' ? '전술장비' : '교역품'}</span>`}
          </div>
        </div>`;
      }).join("")
    : `<div style="color:var(--muted)">가방이 비어 있습니다.</div>`;

  document.getElementById("cluesCard").innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid var(--border);padding-bottom:10px;">
      <h2 style="margin:0;color:var(--gold);">🎒 조사관 실물 가방 · 보유 단서 (${state.player_gold_solar} 솔라)</h2>
      <button onclick="closeModal('cluesModal')">닫기</button>
    </div>
    ${flashMsg ? `<div class="pill warm" style="margin-top:10px;">✦ ${esc(flashMsg)}</div>` : ''}
    <div class="dossier-grid">
      <div class="info-box">
        <h4>🎒 보유 아이템 (${inv.length}종)</h4>
        ${invHtml}
      </div>
      <div class="info-box">
        <h4>🔍 확보 단서 (${clues.length}건)</h4>
        ${clues.length ? clues.map(c => `<div style="margin-bottom:6px;"><strong>• ${esc(c.title)}</strong><div style="font-size:11px;color:var(--muted);">${esc(c.desc)}</div></div>`).join("") : '<div style="color:var(--muted)">아직 확보한 단서가 없습니다.</div>'}
      </div>
    </div>
    <div class="info-box" style="margin-top:12px;">
      <h4>📖 조사관 연대기</h4>
      ${state.chronicle.slice().reverse().map(line => `<div>• ${esc(line)}</div>`).join("")}
    </div>
  `;
  document.getElementById("cluesModal").classList.add("open");
}

function openEncounterModal(encId, resultBanner = "") {
  const enc = state.encounters[encId];
  if (!enc) return;
  const invMap = Object.fromEntries((state.player.inventory || []).map(x => [x.item_id, x.qty]));

  const choiceBtns = enc.choices.map(ch => {
    let lockedMsg = "";
    if (ch.requires_item && !(invMap[ch.requires_item] > 0)) {
      lockedMsg = ` (필요 장비 없음: 가릭과 대화해 받아오세요!)`;
    }
    if (ch.requires_mp && state.player.mp < ch.requires_mp) {
      lockedMsg = ` (MP 부족: ${ch.requires_mp} 필요)`;
    }
    if (ch.requires_item_or_aff) {
      const rule = ch.requires_item_or_aff;
      const affScore = state.nations[rule.nation_id].affinity + (state.npcs.kael?.trust || 0);
      if (!(invMap[rule.item_id] > 0) && affScore < rule.min_score) {
        lockedMsg = ` (연막탄 또는 길드 호감도 +${rule.min_score} 필요)`;
      }
    }
    const disabledAttr = lockedMsg ? "disabled" : "";
    return `<div class="info-box" style="margin-bottom:8px;">
      <button class="${lockedMsg ? '' : 'gold-btn'}" style="width:100%;text-align:left;" ${disabledAttr}
        onclick="resolveEncounter('${encId}','${ch.choice_id}')">⚡ ${esc(ch.label)}</button>
      <div style="font-size:11px;color:${lockedMsg ? 'var(--red)' : 'var(--cyan)'};margin-top:4px;">${esc(ch.hint)}${esc(lockedMsg)}</div>
    </div>`;
  }).join("");

  document.getElementById("encounterCard").innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid var(--border);padding-bottom:10px;">
      <div>
        <span class="pill warming">${esc(enc.badge)}</span>
        <h2 style="margin:6px 0 0;color:var(--gold);">${esc(enc.title)}</h2>
      </div>
      <button onclick="closeModal('encounterModal')">닫기</button>
    </div>
    ${resultBanner ? `<div class="info-box" style="margin-top:10px;border-color:var(--green);background:#122a1e;"><strong>✦ 결과:</strong> ${esc(resultBanner)}</div>` : ''}
    <p style="font-size:13.5px;line-height:1.6;">${esc(enc.description)}</p>
    ${choiceBtns}
  `;
  document.getElementById("encounterModal").classList.add("open");
}

async function resolveEncounter(encId, choiceId) {
  if (encId === "gate_tactics_council" && choiceId === "confirm_tactics_brief") {
    closeModal("encounterModal");
    startDialogue("garrick");
    useSuggestedPrompt("서리 군주 방어 작전을 지시하겠소: 1) 빙결 금지 2) 힐러 단일 치유만 3) 정화 물약 1개 보존 4) 2턴 내 북쪽 퇴로 담당 지정.");
    return;
  }
  const r = await fetch("/api/encounter/trigger", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ encounter_id: encId, choice_id: choiceId }),
  });
  const data = await r.json();
  if (!r.ok) { alert(data.error || "조우 처리 실패"); return; }
  state = data.state;
  renderAll();
  if (data.bark) showBarkToast(data.bark);
  openEncounterModal(encId, `${data.summary} [${(data.effects || []).join(", ")}]`);
}

function openShopModal(merchantNpcId, flashMsg = "") {
  const sh = state.shops[merchantNpcId];
  if (!sh) return;
  const sellable = (state.player.inventory || []).filter(it => !it.quest_item);
  const questLocked = (state.player.inventory || []).filter(it => it.quest_item);

  document.getElementById("shopCard").innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid var(--border);padding-bottom:10px;">
      <div>
        <h2 style="margin:0;color:var(--gold);">🏪 ${esc(sh.name)} (${esc(sh.merchant_name)})</h2>
        <div style="font-size:11.5px;color:var(--muted);margin-top:2px;">
          보유: <strong style="color:var(--gold);">${state.player_gold_solar} 솔라</strong> ·
          ${sh.vip_active ? `<span class="pill warm">R4 VIP ${sh.vip_discount_pct}% 할인 적용중!</span>` : `우호 점수 ${sh.current_score}/${sh.vip_threshold} 도달 시 할인`}
        </div>
      </div>
      <button onclick="closeModal('shopModal')">닫기</button>
    </div>
    ${flashMsg ? `<div class="pill warm" style="margin-top:8px;">✦ ${esc(flashMsg)}</div>` : ''}
    <div class="info-box" style="margin-top:10px;border-color:var(--border-gold);">
      <strong>💡 R2 자연어 복합 거래도 가능!</strong> 대화창에서 <em>"정제 마력석 2개 사고 내 가방의 일반 약초 묶음 2개 팔아줘"</em>라고 말하면 엔진이 구매+판매를 순차 실행합니다.
    </div>
    <div class="dossier-grid">
      <div class="info-box">
        <h4>🛒 상점 판매 품목</h4>
        ${sh.stock.map(it => `
          <div class="item-row">
            <div>
              <strong>${it.icon} ${esc(it.name)} (재고 ${it.qty})</strong>
              <div style="font-size:10.5px;color:var(--muted);">${esc(it.effect)}</div>
            </div>
            <button class="mini gold-btn" onclick="doShopAction('${merchantNpcId}','buy','${it.item_id}')">${it.effective_price} 솔라 구매</button>
          </div>
        `).join("") || '<div style="color:var(--muted)">매진되었습니다.</div>'}
      </div>
      <div class="info-box">
        <h4>💰 내 가방 매각 가능 품목</h4>
        ${sellable.map(it => `
          <div class="item-row">
            <div><strong>${it.icon} ${esc(it.name)} ×${it.qty}</strong></div>
            <button class="mini primary" onclick="doShopAction('${merchantNpcId}','sell','${it.item_id}')">+${it.sell_price} 솔라 판매</button>
          </div>
        `).join("") || '<div style="color:var(--muted)">판매 가능한 일반 물품이 없습니다.</div>'}
        ${questLocked.map(it => `<div class="item-row" style="opacity:0.65;"><span>${it.icon} ${esc(it.name)}</span><span class="pill warn">🔒 귀속품 판매불가</span></div>`).join("")}
      </div>
    </div>
    <div style="display:flex;justify-content:flex-end;gap:8px;margin-top:12px;">
      <button class="gold-btn" onclick="closeModal('shopModal');startDialogue('${merchantNpcId}')">💬 대화로 복합 거래 해보기</button>
    </div>
  `;
  document.getElementById("shopModal").classList.add("open");
}

async function doShopAction(npcId, action, itemId) {
  const r = await fetch("/api/shop/action", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ npc_id: npcId, action, item_id: itemId, qty: 1 }),
  });
  const data = await r.json();
  if (!r.ok) { alert(data.error || "상점 거래 실패"); return; }
  state = data.state;
  renderAll();
  if (data.bark) showBarkToast(data.bark);
  openShopModal(npcId, data.message);
}

async function toggleCompanion(npcId) {
  const next = state.companion_id === npcId ? null : npcId;
  const r = await fetch("/api/party/set", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ npc_id: next }),
  });
  const data = await r.json();
  if (!r.ok) { alert(data.error || "동행 설정 실패"); return; }
  state = data.state;
  renderAll();
  if (data.bark) showBarkToast(data.bark);
}

/* ---------------------------------------------------------------------------
   Screens: Map, Region, Dialogue, Group Chat
--------------------------------------------------------------------------- */
function startDialogue(npcId) {
  closeModal("dossierModal");
  activeNpcId = npcId;
  setScreen("dialogue");
  renderAll();
  document.getElementById("dlgInput").focus();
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
    const bagBadge = n.inventory_revealed ? `🎒 ${n.visible_inventory.length}종 확인` : `🔒 가방 ? 미확인`;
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
          <span class="role-badge" style="color:var(--gold);">${bagBadge}</span>
        </div>
        <div style="display:flex;gap:6px;margin-top:6px;flex-wrap:wrap;" onclick="event.stopPropagation()">
          <button class="mini gold-btn" onclick="startDialogue('${nid}')">💬 대화</button>
          ${n.is_merchant ? `<button class="mini" onclick="openShopModal('${nid}')">🏪 상점</button>` : ''}
          ${n.recruitable ? `<button class="mini primary" onclick="toggleCompanion('${nid}')">${state.companion_id === nid ? '🤝 동행중' : '+ 동행'}</button>` : ''}
        </div>
      </div>
    </div>`;
  }).join("");

  const regEncs = Object.values(state.encounters || {}).filter(e => e.region_id === activeRegionId);
  const encHtml = regEncs.length ? `
    <h3 style="margin:0;font-size:14px;color:var(--cyan);">⚡ 현장 조우 · 탐색 (전투 연출 없는 CRPG 판정)</h3>
    <div class="enc-grid">
      ${regEncs.map(e => `
        <div class="enc-card" onclick="openEncounterModal('${e.encounter_id}')">
          <div style="display:flex;justify-content:space-between;align-items:center;">
            <span class="pill warming">${esc(e.badge)}</span>
            ${e.done_status ? `<span class="pill warm">완료: ${esc(e.done_status)}</span>` : `<span class="pill cold">미해결</span>`}
          </div>
          <strong style="color:var(--text);font-size:13.5px;">${esc(e.title)}</strong>
          <div style="font-size:11.5px;color:var(--muted);line-height:1.45;">${esc(e.description)}</div>
        </div>
      `).join("")}
    </div>
  ` : "";

  const regGroup = Object.values(state.group_scenes || {}).find(g => g.region_id === activeRegionId);
  const groupBtn = regGroup
    ? `<button class="gold-btn" onclick="openGroupScreen('${regGroup.scene_id}')">🤝 이 지역 합동 회의: ${esc(regGroup.subtitle)}</button>`
    : `<button onclick="openGroupScreen('party')">🤝 동행 파티 대화</button>`;

  const neighborBtns = r.neighbors.map(nbId => `<button onclick="enterRegion('${nbId}')">➡ ${esc(state.regions[nbId].short_name)}</button>`).join("");

  document.getElementById("regionWrap").innerHTML = `
    <div class="region-hero">
      <div>
        <div style="font-size:12px;color:${nat.color};font-weight:700;">${esc(nat.name)} · ${esc(nat.subtitle)}</div>
        <h2 style="margin:4px 0 8px;font-size:21px;color:var(--text);">${esc(r.name)}</h2>
        <div style="font-size:13px;color:var(--muted);line-height:1.55;max-width:740px;">${esc(r.description)}</div>
      </div>
      <div style="display:flex;flex-direction:column;gap:7px;align-items:flex-end;">
        <div style="display:flex;gap:6px;flex-wrap:wrap;justify-content:flex-end;">
          ${groupBtn}
          <button class="primary" onclick="showWorldMap()">🗺️ 대륙 지도</button>
        </div>
        <div style="font-size:11px;color:var(--cyan);max-width:340px;text-align:right;">목표 힌트: ${esc(state.quest.hint)}</div>
      </div>
    </div>
    <h3 style="margin:0;font-size:14px;color:var(--gold);">이 지역의 인물</h3>
    <div class="npc-grid">${npcCards}</div>
    ${encHtml}
    <div class="neighbor-bar">
      <span style="font-size:12px;color:var(--muted);">인접 지역 이동:</span>
      ${neighborBtns}
    </div>
  `;
}

function renderDialogueSidebarAndClues() {
  if (!activeNpcId || !state.npcs[activeNpcId]) return;
  const n = state.npcs[activeNpcId];
  const nat = state.nations[n.nation_id];
  const natMood = moodTag(nat.affinity);

  const bagSection = n.inventory_revealed
    ? (n.visible_inventory.length
        ? n.visible_inventory.map(it => `<div style="font-size:11px;">• ${it.icon} ${esc(it.name)} ×${it.qty} ${it.quest_item ? '<span style="color:var(--red)">🔒</span>' : ''}</div>`).join("")
        : `<div style="font-size:11px;color:var(--muted);">소지품 없음</div>`)
    : `<div style="font-size:11px;color:var(--gold);">🔒 ? 미확인<br><span style="color:var(--muted);">물약·장비를 물으면 <code>get_inventory</code>로 공개됩니다.</span></div>`;

  const regPct = n.last_register_score != null ? `${Math.round(n.last_register_score * 100)}%` : "-";
  const r4Label = n.r4_priority === "high_affinity_coop" ? "우호 협조 우선 (R4)" : n.r4_priority === "hostile_refusal" ? "적대 거절 우선 (R4)" : "중립 원칙";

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
      <div class="kv"><span>친화도 / 신뢰</span><strong style="color:${natMood.color}">${nat.affinity >= 0 ? '+'+nat.affinity : nat.affinity} / ${n.trust >= 0 ? '+'+n.trust : n.trust}</strong></div>
      <div class="kv"><span>R4 행동 정책</span><strong>${r4Label}</strong></div>
      <div class="kv"><span>최근 화체 준수</span><strong>${regPct}</strong></div>
      <div class="kv"><span>요약 압축(R5)</span><strong>${n.rolling_summary_count}회</strong></div>
    </div>
    <div class="lab-card" style="margin:0;">
      <h3>🎒 ${esc(n.name)} 소지품 ${n.inventory_revealed ? '(확인됨)' : '(미확인)'}</h3>
      ${bagSection}
    </div>
    <div style="display:flex;gap:6px;flex-wrap:wrap;">
      <button class="mini" style="flex:1;" onclick="openDossier('${n.npc_id}')">설정 시트</button>
      <button class="mini" style="flex:1;" onclick="enterRegion('${n.region_id}')">지역으로</button>
      ${n.is_merchant ? `<button class="mini gold-btn" style="flex:1;" onclick="openShopModal('${n.npc_id}')">🏪 상점</button>` : ''}
    </div>
  `;

  const actions = n.available_actions || [];
  document.getElementById("dlgActionCards").innerHTML = `
    <div class="action-cards-head">
      <span>🎯 선택지 · 행동 카드 (1순위 권장 · U2 비트 변주 &amp; 경량 U5 툴)</span>
      <span style="color:var(--muted);font-weight:400;">카드 클릭 시 0.5~1s 응답</span>
    </div>
    <div class="action-cards-grid">
      ${actions.map(a => `
        <button class="action-card-btn cat-${esc(a.category)}" ${isStreaming ? 'disabled' : ''} onclick="sendActionCard('${esc(a.action_id)}')">
          <span style="font-size:15px;">${a.icon || '💬'}</span>
          <span>${esc(a.label)}</span>
        </button>
      `).join("")}
    </div>
  `;

  const clueChips = state.unlocked_clues.map(c =>
    `<span class="clue-chip" onclick="insertPrompt('${esc(c.title)}에 대해 확인하고 싶소.')">🔍 ${esc(c.title)}</span>`
  ).join("");
  document.getElementById("dlgClueBar").innerHTML = state.unlocked_clues.length
    ? `<span style="font-size:11px;color:var(--muted);">단서 인용:</span>${clueChips}`
    : "";
}

function renderDialogue() {
  const n = state.npcs[activeNpcId];
  renderDialogueSidebarAndClues();
  const chatBox = document.getElementById("dlgChatLog");
  const sceneHtml = n.opening_scene ? `<div class="scene-note">📖 ${esc(n.opening_scene)}</div>` : "";
  let histHtml = "";
  if (n.dialogue_history.length > 0) {
    histHtml = n.dialogue_history.map(m => {
      const isU = m.role === "user";
      const tag = m.is_opening ? "첫 인사" : "";
      return `<div class="bubble ${isU ? 'user' : 'npc'}">
        <div class="bubble-meta"><span>${isU ? '조사관 (플레이어)' : esc(n.name)}</span><span>${tag}</span></div>
        <div>${esc(m.content)}</div>
      </div>`;
    }).join("");
  } else if (n.opening_greeting) {
    histHtml = `<div class="bubble npc">
      <div class="bubble-meta"><span>${esc(n.name)}</span><span>첫 만남 인사</span></div>
      <div>${esc(n.opening_greeting)}</div>
    </div>`;
  }
  chatBox.innerHTML = sceneHtml + histHtml;
  chatBox.scrollTop = chatBox.scrollHeight;
}

function useSuggestedPrompt(txt) {
  const inp = document.getElementById("dlgInput");
  inp.value = txt;
  inp.focus();
}

function insertPrompt(txt) {
  const inp = document.getElementById("dlgInput");
  inp.value = inp.value ? `${inp.value} ${txt}` : txt;
  inp.focus();
}

function formatToolTraceRow(ev) {
  if (ev.phase === "call") {
    return `<div class="tool-trace-item">⚙️ <strong>${esc(ev.name)}</strong><code>${esc(JSON.stringify(ev.arguments || {}))}</code> 호출 중...</div>`;
  }
  const r = ev.result || {};
  let summary = "";
  if (ev.name === "get_inventory") summary = `NPC 가방 ${(r.npc_inventory || []).length}종 확인됨`;
  else if (ev.name === "get_quest_context") summary = `적 약점·규칙 확인됨`;
  else if (ev.name === "get_player_status") summary = `HP ${r.hp}/${r.max_hp}`;
  else summary = r.ok ? `✅ 성공 (${r.name || ''} ×${r.qty || 1})` : `🛡️ 차단/거부 (${r.error || 'denied'})`;
  return `<div class="tool-trace-item">🔍 <strong>${esc(ev.name)}</strong> → <span>${esc(summary)}</span></div>`;
}

async function _consumeNpcSseStream(url, bodyObj, userPreviewText) {
  if (isStreaming) return;
  isStreaming = true;
  document.getElementById("dlgSendBtn").disabled = true;
  document.querySelectorAll(".action-card-btn").forEach(b => (b.disabled = true));

  const chatBox = document.getElementById("dlgChatLog");
  const n = state.npcs[activeNpcId];

  const userDiv = document.createElement("div");
  userDiv.className = "bubble user";
  userDiv.innerHTML = `<div class="bubble-meta"><span>조사관 (플레이어)</span></div><div>${esc(userPreviewText)}</div>`;
  chatBox.appendChild(userDiv);

  const npcDiv = document.createElement("div");
  npcDiv.className = "bubble npc";
  npcDiv.innerHTML = `
    <div class="bubble-meta">
      <div><strong>${esc(n.name)}</strong> <span id="streamModePill"></span></div>
      <span id="streamMeta">라우팅 및 NPU 응답 중...</span>
    </div>
    <div id="streamTools"></div>
    <div id="streamBody"></div>
    <div id="streamEffects"></div>
  `;
  chatBox.appendChild(npcDiv);
  chatBox.scrollTop = chatBox.scrollHeight;

  const modePillEl = npcDiv.querySelector("#streamModePill");
  const metaEl = npcDiv.querySelector("#streamMeta");
  const toolsEl = npcDiv.querySelector("#streamTools");
  const bodyEl = npcDiv.querySelector("#streamBody");
  const effEl = npcDiv.querySelector("#streamEffects");

  let replyAcc = "";
  let thinkAcc = "";
  const liveTools = [];

  try {
    const resp = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(bodyObj),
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

        if (evName === "mode") {
          const mb = modeBadge(payload.mode);
          modePillEl.innerHTML = `<span class="pill ${mb.cls}">${mb.label}</span>`;
        } else if (evName === "tool") {
          if (payload.phase === "result") {
            const idx = liveTools.findIndex(t => t.name === payload.name && t.phase === "call");
            if (idx >= 0) liveTools[idx] = payload;
            else liveTools.push(payload);
          } else {
            liveTools.push(payload);
          }
          toolsEl.innerHTML = `<div class="tool-trace-box">${liveTools.map(formatToolTraceRow).join("")}</div>`;
          chatBox.scrollTop = chatBox.scrollHeight;
        } else if (evName === "think") {
          thinkAcc += payload.text;
          metaEl.textContent = `생각 중... (${thinkAcc.length}자)`;
        } else if (evName === "token") {
          replyAcc += payload.text;
          bodyEl.textContent = replyAcc;
          metaEl.textContent = "실시간 응답 중...";
          chatBox.scrollTop = chatBox.scrollHeight;
        } else if (evName === "done") {
          const prevAct = state.current_act;
          state = payload.state;
          renderHudAndStrip();
          renderDialogueSidebarAndClues();
          const tel = payload.telemetry;
          const regPct = tel.register_score != null ? ` · 화체 ${Math.round(tel.register_score * 100)}%` : "";
          metaEl.textContent = `TTFT ${tel.ttft_s}s · Dec ${tel.decode_tps} tok/s · Prompt ${tel.prompt_tokens}${regPct}`;
          bodyEl.textContent = payload.reply || replyAcc;

          const doneTools = payload.tool_events || [];
          if (doneTools.length) {
            toolsEl.innerHTML = `<div class="tool-trace-box">${doneTools.map(te => formatToolTraceRow({ ...te, phase: "result" })).join("")}</div>`;
          }

          let effHtml = "";
          for (const m of (payload.mutations || [])) effHtml += `<span class="mutation-chip">✦ ${esc(m)}</span>`;
          for (const r of (payload.new_rumors || [])) effHtml += `<span class="rumor-chip">🗣️ [${esc(r.target_nation)}] ${esc(r.target_npc_name)}에게 소문 전파</span>`;
          effEl.innerHTML = effHtml;
          if (labOpen) renderLabDrawer();

          if (state.ending && state.current_act === 5) {
            openEndingModal();
          } else if (state.current_act > prevAct && state.act_interludes && state.act_interludes[String(state.current_act)]) {
            openInterludeModal(state.current_act);
          }
        }
      }
    }
  } finally {
    isStreaming = false;
    document.getElementById("dlgSendBtn").disabled = false;
    document.querySelectorAll(".action-card-btn").forEach(b => (b.disabled = false));
  }
}

async function sendActionCard(actionId) {
  const n = state.npcs[activeNpcId];
  const card = (n.available_actions || []).find(a => a.action_id === actionId);
  if (!card) return;
  await _consumeNpcSseStream("/api/action_card/stream", { npc_id: activeNpcId, action_id: actionId }, card.player_utterance);
}

async function sendDialogue() {
  if (isStreaming) return;
  const inp = document.getElementById("dlgInput");
  const text = inp.value.trim();
  if (!text) return;
  inp.value = "";
  await _consumeNpcSseStream("/api/chat/stream", { npc_id: activeNpcId, message: text }, text);
  inp.focus();
}

/* ---------------------------------------------------------------------------
   R6 Multi-NPC Group Chat Screen
--------------------------------------------------------------------------- */
function getActiveGroupInfo() {
  if (activeGroupSceneId === "party") {
    const regNpcs = (state.regions[state.current_region_id]?.npcs) || ["elara"];
    const sp = [];
    if (state.companion_id) sp.push(state.companion_id);
    if (!sp.includes(regNpcs[0])) sp.push(regNpcs[0]);
    if (sp.length < 2) {
      for (const c of ["elara", "theo"]) {
        if (!sp.includes(c)) sp.push(c);
        if (sp.length === 2) break;
      }
    }
    return {
      scene_id: "party",
      title: `파티 동행 합동 대화 (${sp.map(id => state.npcs[id].name).join(" × ")})`,
      context: `현재 위치 [${state.regions[state.current_region_id].name}]에서 동행 동료와 현장 인물이 함께 의논합니다. (R6 shared_prefix_dual_actor)`,
      speakers: sp,
      suggested_prompts: [
        "두 사람 각자의 입장과 지금 당장 우리가 취해야 할 최선의 조치를 말해보시오.",
        "지금 내 가방과 보급, 위험 요소를 고려해 조언해주시오.",
      ],
      history: state.party_group_history || [],
    };
  }
  return state.group_scenes[activeGroupSceneId];
}

function renderGroupScreen() {
  const scenes = Object.values(state.group_scenes || {});
  const barHtml = scenes.map(sc =>
    `<button class="${activeGroupSceneId === sc.scene_id ? 'gold-btn' : ''}" onclick="openGroupScreen('${sc.scene_id}')">${esc(sc.subtitle)} · ${esc(sc.title.split('·')[0].trim())}</button>`
  ).join("") + `<button class="${activeGroupSceneId === 'party' ? 'gold-btn' : ''}" onclick="openGroupScreen('party')">🤝 현재 파티 동행</button>`;
  document.getElementById("groupSceneBar").innerHTML = barHtml;

  const info = getActiveGroupInfo();
  document.getElementById("groupSceneNote").innerHTML = `<strong>[R6 공유 Prefix 듀얼 액터]</strong> ${esc(info.title)} — ${esc(info.context)}`;

  document.getElementById("groupSpeakersRow").innerHTML = info.speakers.map(spId => {
    const n = state.npcs[spId];
    const reg = n.last_register_score != null ? `화체 ${Math.round(n.last_register_score * 100)}%` : "대기중";
    return `<div class="speaker-pill-card">
      <img src="${n.portrait}" onerror="this.src='${portraitFallback(n)}'" />
      <div>
        <strong style="color:var(--gold);">${esc(n.name)}</strong> <span class="pill ${n.warm_state}">${n.warm_state.toUpperCase()}</span>
        <div style="font-size:11px;color:var(--muted);">${esc(n.title)} · ${reg}</div>
      </div>
    </div>`;
  }).join("");

  const logEl = document.getElementById("groupChatLog");
  logEl.innerHTML = (info.history || []).map(h => {
    const isU = h.speaker_id === "player";
    const meta = isU ? "조사관 (플레이어)" : `${esc(h.speaker_name)} (화체 ${Math.round((h.register_score || 0)*100)}% · TTFT ${h.ttft_s}s · 누수 ${h.bleed ? '경고' : '0'})`;
    return `<div class="bubble ${isU ? 'user' : 'npc'}"><div class="bubble-meta"><span>${meta}</span></div><div>${esc(h.text)}</div></div>`;
  }).join("") || `<div style="color:var(--muted);font-size:12.5px;padding:8px;">아래 추천 주제를 누르거나 직접 입력하면 모인 인물들이 순서대로 자기 말투와 입장으로 반응합니다.</div>`;
  logEl.scrollTop = logEl.scrollHeight;

  document.getElementById("groupPromptBar").innerHTML = `
    <span style="font-size:11px;color:var(--muted);">합동 질문:</span>
    ${(info.suggested_prompts || []).map(p => `<span class="prompt-chip" onclick="document.getElementById('groupInput').value='${esc(p)}';document.getElementById('groupInput').focus()">💬 ${esc(p)}</span>`).join("")}
  `;
}

async function sendGroupDialogue() {
  if (isStreaming) return;
  const inp = document.getElementById("groupInput");
  const text = inp.value.trim();
  if (!text) return;
  inp.value = "";
  isStreaming = true;
  document.getElementById("groupSendBtn").disabled = true;

  const logEl = document.getElementById("groupChatLog");
  const uDiv = document.createElement("div");
  uDiv.className = "bubble user";
  uDiv.innerHTML = `<div class="bubble-meta"><span>조사관 (플레이어)</span></div><div>${esc(text)}</div>`;
  logEl.appendChild(uDiv);
  logEl.scrollTop = logEl.scrollHeight;

  const speakerBubbles = {};
  const speakerAcc = {};

  try {
    const resp = await fetch("/api/group_chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ scene_id: activeGroupSceneId, message: text }),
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
        const p = JSON.parse(dataLine);

        if (evName === "speaker_start") {
          const b = document.createElement("div");
          b.className = "bubble npc";
          b.innerHTML = `<div class="bubble-meta"><strong>${esc(p.name)} (${esc(p.title)})</strong><span class="gmeta">생성 중...</span></div><div class="gbody"></div>`;
          logEl.appendChild(b);
          speakerBubbles[p.npc_id] = b;
          speakerAcc[p.npc_id] = "";
          logEl.scrollTop = logEl.scrollHeight;
        } else if (evName === "token" && speakerBubbles[p.npc_id]) {
          speakerAcc[p.npc_id] += p.text;
          speakerBubbles[p.npc_id].querySelector(".gbody").textContent = speakerAcc[p.npc_id];
          logEl.scrollTop = logEl.scrollHeight;
        } else if (evName === "speaker_done" && speakerBubbles[p.speaker_id]) {
          const b = speakerBubbles[p.speaker_id];
          b.querySelector(".gbody").textContent = p.text;
          b.querySelector(".gmeta").textContent = `화체 ${Math.round((p.register_score || 0)*100)}% · TTFT ${p.ttft_s}s · ${p.decode_tps} tok/s · 누수 ${p.bleed ? '경고' : '0'}`;
        } else if (evName === "group_done") {
          state = p.state;
          renderHudAndStrip();
          renderGroupScreen();
        }
      }
    }
  } finally {
    isStreaming = false;
    document.getElementById("groupSendBtn").disabled = false;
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

/* ---------------------------------------------------------------------------
   5-Tab AI Lab Drawer
--------------------------------------------------------------------------- */
function toggleLabDrawer() {
  labOpen = !labOpen;
  document.getElementById("labDrawer").classList.toggle("open", labOpen);
  document.querySelector(".stage").classList.toggle("drawer-open", labOpen);
  if (labOpen) renderLabDrawer();
}

function switchLabTab(tab) {
  activeLabTab = tab;
  const names = ["knowledge", "affinity", "inventory", "rumors", "npu"];
  document.querySelectorAll(".drawer-tab").forEach((el, idx) => el.classList.toggle("active", names[idx] === tab));
  renderLabDrawer();
}

async function applyLabAffinity(nationId, val, npcId = null, trust = null) {
  const body = nationId ? { nation_id: nationId, affinity: Number(val) } : { npc_id: npcId, trust: Number(trust) };
  const r = await fetch("/api/lab/affinity", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  state = await r.json();
  renderAll();
}

async function applyLabPreset(npcId, presetId) {
  const r = await fetch("/api/lab/inventory_preset", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ npc_id: npcId, preset_id: presetId }),
  });
  const data = await r.json();
  state = data.state;
  renderAll();
}

async function triggerLabInjury() {
  const r = await fetch("/api/lab/player_status", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ hp_delta: -45, add_status: "에테르 중독" }),
  });
  const data = await r.json();
  state = data.state;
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
        <div style="color:var(--green);margin-bottom:4px;"><strong>공개:</strong> ${n.public_knowledge.map(esc).join(" / ")}</div>
        <div style="color:var(--gold);margin-bottom:4px;"><strong>기밀:</strong> ${n.gated_secrets.map(s => (s.unlocked?'🔓':'🔒')+esc(s.label)).join(" / ")}</div>
        <div style="color:var(--red);"><strong>비인지:</strong> ${n.blindspots.map(esc).join(" / ")}</div>
      </div>
      <div class="lab-card">
        <h3>실시간 Blindspot 누수 감사</h3>
        ${audits || '<div style="color:var(--muted)">아직 기록이 없습니다.</div>'}
      </div>
    `;
  } else if (activeLabTab === "affinity") {
    body.innerHTML = `
      <div class="lab-card">
        <h3>R4 성격 × 호감도 충돌 조작기</h3>
        <div style="color:var(--muted);margin-bottom:8px;">-50(적대) vs +50(우호)를 원클릭 전환하면 같은 까칠한 NPC가 말투는 지킨 채 협조/거절을 전환합니다.</div>
        ${Object.values(state.nations).map(nt => `
          <div style="margin-bottom:10px;border-bottom:1px dashed #222c42;padding-bottom:8px;">
            <div style="display:flex;justify-content:space-between;align-items:center;">
              <strong style="color:${nt.color}">${esc(nt.name)} (${nt.affinity >= 0 ? '+'+nt.affinity : nt.affinity})</strong>
              <div style="display:flex;gap:4px;">
                <button class="mini" onclick="applyLabAffinity('${nt.nation_id}', -50)">-50</button>
                <button class="mini" onclick="applyLabAffinity('${nt.nation_id}', 0)">0</button>
                <button class="mini" onclick="applyLabAffinity('${nt.nation_id}', 50)">+50</button>
              </div>
            </div>
            <input type="range" min="-100" max="100" value="${nt.affinity}" onchange="applyLabAffinity('${nt.nation_id}', this.value)" />
          </div>
        `).join("")}
        <div style="display:flex;justify-content:space-between;align-items:center;margin-top:6px;">
          <strong>${esc(n.name)} 개인 신뢰 (${n.trust >= 0 ? '+'+n.trust : n.trust})</strong>
          <div style="display:flex;gap:4px;">
            <button class="mini" onclick="applyLabAffinity(null, null, '${n.npc_id}', -30)">-30</button>
            <button class="mini" onclick="applyLabAffinity(null, null, '${n.npc_id}', 35)">+35</button>
          </div>
        </div>
      </div>
    `;
  } else if (activeLabTab === "inventory") {
    const presets = Object.entries(state.lab_inventory_presets || {}).map(([pid, p]) => `
      <button class="mini" style="width:100%;text-align:left;margin-bottom:4px;" onclick="applyLabPreset('${n.npc_id}','${pid}')">🔄 ${esc(p.label)}</button>
    `).join("");
    const traces = (state.tool_trace_history || []).slice().reverse().slice(0, 8).map(tr => `
      <div class="kv"><span>[${esc(tr.npc_name)}] ${esc(tr.name)}</span><strong>${tr.result?.ok ? 'OK' : (tr.name.startsWith('get_') ? 'READ' : tr.result?.error || 'BLOCKED')}</strong></div>
    `).join("");
    body.innerHTML = `
      <div class="lab-card">
        <h3>${esc(n.name)} 실제 소지품 (연구실 투명 뷰)</h3>
        <div style="font-size:11px;color:var(--muted);margin-bottom:6px;">게임 UI 공개 상태: <strong>${n.inventory_revealed ? '공개됨' : '미확인(?)'}</strong> · Pending 제안: <strong>${esc(n.pending_offer || '없음')}</strong></div>
        ${(n.lab_inventory || []).map(it => `<div class="kv"><span>${it.icon} ${esc(it.name)} ×${it.qty}${it.quest_item ? ' 🔒' : ''}</span><span style="color:var(--muted);">${esc(it.item_id)}</span></div>`).join("") || '<div style="color:var(--muted)">비어 있음</div>'}
      </div>
      <div class="lab-card">
        <h3>R1 시나리오 프리셋 원클릭 전환</h3>
        ${presets}
        <button class="mini primary" style="width:100%;margin-top:6px;" onclick="triggerLabInjury()">🩸 플레이어 테스트 부상 (HP -45 + 에테르 중독)</button>
      </div>
      <div class="lab-card">
        <h3>최근 툴 콜링 이력</h3>
        ${traces || '<div style="color:var(--muted)">아직 툴 호출이 없습니다.</div>'}
      </div>
    `;
  } else if (activeLabTab === "rumors") {
    const npcOpts = Object.values(state.npcs).map(x => `<option value="${x.npc_id}">${esc(x.name)}</option>`).join("");
    body.innerHTML = `
      <div class="lab-card">
        <h3>수동 소문 주입 (think=false)</h3>
        <div style="display:flex;gap:6px;margin-bottom:6px;">
          <select id="labRumSrc">${npcOpts}</select>
          <span style="align-self:center;">→</span>
          <select id="labRumTgt">${npcOpts}</select>
        </div>
        <input id="labRumTxt" type="text" placeholder="예: 잿빛 황무지 골렘 5기가 남하 중" style="width:100%;margin-bottom:6px;padding:6px;background:var(--panel-2);color:var(--text);border:1px solid var(--border);border-radius:6px;" />
        <button class="primary" style="width:100%;" onclick="sendLabRumor()">소문 생성 &amp; 주입</button>
      </div>
      <div class="lab-card">
        <h3>진영 관점 소문 로그 (${state.rumor_events.length}건)</h3>
        ${state.rumor_events.slice().reverse().map(r => `
          <div style="padding:5px 0;border-bottom:1px dashed #222c42;">
            <span class="pill warming">${esc(r.target_nation)} · ${esc(r.target_npc_name)}</span>
            <div style="margin-top:3px;">${esc(r.rumor_text)}</div>
          </div>
        `).join("") || '<div style="color:var(--muted)">전파된 소문이 없습니다.</div>'}
      </div>
    `;
  } else {
    const t = n.tokens;
    const tot = Math.max(t.system_total, 1);
    const th = state.telemetry_history.slice().reverse();
    body.innerHTML = `
      <div class="lab-card">
        <h3>${esc(n.name)} Prefix &amp; R5 압축 (${n.warm_state.toUpperCase()})</h3>
        <div class="tier-bar">
          <div class="t0" style="width:${(100*t.tier0/tot).toFixed(1)}%"></div>
          <div class="t1" style="width:${(100*t.tier1/tot).toFixed(1)}%"></div>
          <div class="t2" style="width:${(100*t.tier2/tot).toFixed(1)}%"></div>
        </div>
        <div class="kv"><span>Tier 0 / 1 / 2</span><strong>${t.tier0} / ${t.tier1} / ${t.tier2} (${t.system_total} tok)</strong></div>
        <div class="kv"><span>R5 &lt;=4K 롤링 요약</span><strong>${n.rolling_summary_count}회 압축</strong></div>
      </div>
      <div class="lab-card">
        <h3>💾 세션 로그 자동 저장</h3>
        <div class="kv"><span>세션 ID / 턴</span><strong>${esc(state.session_id)} (${state.total_turns}턴)</strong></div>
        <div style="display:flex;gap:6px;margin-top:6px;">
          <button class="primary" style="flex:1;" onclick="window.location.href='/api/logs/download?format=md'">Markdown (.md)</button>
          <button style="flex:1;" onclick="window.location.href='/api/logs/download?format=jsonl'">JSONL</button>
        </div>
      </div>
      <div class="lab-card">
        <h3>⚡ 최근 U3 즉석 반응 &amp; 경량 프롬프트</h3>
        <div class="kv"><span>U2/자유대화 모드</span><strong>think=OFF (~250 tok)</strong></div>
        <div class="kv"><span>U3 최근 반응</span><strong>${state.last_bark ? esc(state.last_bark.speaker_name + ': ' + state.last_bark.text) : '없음'}</strong></div>
      </div>
      <div class="lab-card">
        <h3>실시간 NPU 턴 기록 (Mode · Reg · Tool)</h3>
        ${th.map(h => `
          <div class="kv">
            <span>${esc(h.npc_name)} · ${esc(h.mode)} (화체 ${h.register_score != null ? Math.round(h.register_score*100)+'%' : '-'})</span>
            <strong>${h.ttft_s}s · ${h.decode_tps}t/s</strong>
          </div>
        `).join("") || '<div style="color:var(--muted)">턴 기록이 없습니다.</div>'}
      </div>
    `;
  }
}

fetchState();
