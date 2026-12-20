// 연습 페이지: 화면 상태와 마우스 '요약' 이벤트만 서버로 보낸다 (원시 좌표 스트림은 보내지 않음).
(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const NEAR_PX = 30;       // 이 거리 안이면 '버튼 근처'
  const NEAR_MISS_PX = 40;  // 빈 곳 클릭이 이 거리 안이면 '빗나간 클릭'
  const IDLE_STEP_S = 5;    // 진행 없는 시간을 5초 단위로 알림
  const DWELL_STEP_S = 2;   // 머문 시간을 2초 단위로 알림

  // ---------------- 연결 ----------------
  let ws = null;
  let profile = null;
  const queue = [];
  function send(msg) {
    if (ws && ws.readyState === 1) ws.send(JSON.stringify(msg));
    else queue.push(msg);
  }
  function connect() {
    ws = new WebSocket(`ws://${location.host}/ws`);
    ws.onopen = () => {
      setConn(true);
      if (state.plan) send({ type: "plan", text: state.plan });
      sendDom();
      while (queue.length) ws.send(JSON.stringify(queue.shift()));
    };
    ws.onclose = () => { setConn(false); setTimeout(connect, 1500); };
    ws.onmessage = (e) => onServer(JSON.parse(e.data));
  }
  function setConn(on) {
    $("conn-dot").classList.toggle("on", on);
    $("conn-text").textContent = on ? "에이전트 연결됨" : "연결 끊김 (다시 연결 중)";
  }

  // ---------------- 연습 과제 상태 ----------------
  const state = { plan: "", step: "홈 탭 열림", tab: "home", selectedImg: null, done: false, lastProgressAt: Date.now() };

  function setStep(step) {
    if (state.step === step) return;
    state.step = step;
    state.lastProgressAt = Date.now();
    idleNotified = 0;
    resetDwell();
    setTimeout(sendDom, 0);  // 화면 갱신 뒤 보낸다 (rAF는 창이 가려지면 멈춰서 쓰지 않음)
  }

  function visibleButtons() {
    const dialogOpen = !$("file-dialog").hidden;
    const scope = dialogOpen ? $("file-dialog") : document.getElementById("editor");
    return [...scope.querySelectorAll("[data-btn]")]
      .filter((b) => b.offsetParent !== null && !b.closest("[hidden]"))
      .map((b) => ({ el: b, id: b.id, label: b.textContent.trim() || b.id, disabled: b.disabled }));
  }
  function sendDom() {
    const buttons = visibleButtons().map(({ id, label, disabled }) => {
      const group = document.getElementById(id).closest(".tabs") ? "탭" :
        document.getElementById(id).closest(".menu") ? "그림 메뉴" :
        document.getElementById(id).closest(".dialog") ? "파일 창" : "리본";
      return disabled ? { id, label, group, disabled: true } : { id, label, group };
    });
    // 단서 힌트용: 묶음 안에서 앞에서 몇 번째인지, 왼쪽/가운데/오른쪽 중 어디인지
    for (const g of new Set(buttons.map((b) => b.group))) {
      const members = buttons.filter((b) => b.group === g);
      members.forEach((b, i) => {
        b.order_in_group = i + 1;
        const frac = (i + 0.5) / members.length;
        b.area = frac < 1 / 3 ? "왼쪽" : frac < 2 / 3 ? "가운데" : "오른쪽";
      });
    }
    send({ type: "dom_state", step: state.step, visible_buttons: buttons });
  }

  // 키보드·마우스를 쓰는 중이면 '화면 보는 중'으로 본다 (attention.js 가 사용)
  let lastInputAt = 0;
  for (const ev of ["mousemove", "mousedown", "keydown", "wheel"]) {
    document.addEventListener(ev, (e) => { if (!e.target.closest || !e.target.closest(".teacher")) lastInputAt = Date.now(); }, true);
  }

  function showTab(tab) {
    state.tab = tab;
    document.querySelectorAll(".tabs button").forEach((b) => b.classList.toggle("active", b.dataset.tab === tab));
    document.querySelectorAll(".group").forEach((g) => (g.hidden = g.dataset.panel !== tab));
    $("picture-menu").hidden = true;
    const names = { home: "홈", insert: "삽입", design: "디자인", view: "보기", file: "파일" };
    setStep(`${names[tab]} 탭 열림`);
  }

  function onButton(btn) {
    const id = btn.id;
    if (btn.disabled) return;
    clearHighlight(id);
    send({ type: "click", id, label: btn.textContent.trim() });
    if (btn.dataset.tab) return showTab(btn.dataset.tab);
    switch (id) {
      case "btn-picture":
        $("picture-menu").hidden = false; setStep("그림 메뉴 열림"); break;
      case "btn-from-device":
        $("picture-menu").hidden = true; $("file-dialog").hidden = false; setStep("파일 선택 창 열림"); break;
      case "img-sample-1": case "img-sample-2": case "img-sample-3":
        document.querySelectorAll(".file").forEach((f) => f.classList.toggle("selected", f.id === id));
        state.selectedImg = btn.querySelector("img").getAttribute("src");
        $("btn-dialog-insert").disabled = false; setStep("사진 선택됨"); break;
      case "btn-dialog-insert":
        $("file-dialog").hidden = true;
        $("slide-photo").innerHTML = `<img src="${state.selectedImg}" alt="넣은 사진">`;
        $("slide-photo").classList.add("filled");
        state.done = true; $("done").hidden = false; setStep("사진 삽입 완료"); break;
      case "btn-dialog-cancel":
        $("file-dialog").hidden = true; setStep("삽입 탭 열림"); break;
      default:
        toast("이 연습에서는 쓰지 않는 버튼이에요");
    }
  }

  function toast(text) {
    const t = $("toast"); t.textContent = text; t.hidden = false;
    clearTimeout(toast._t); toast._t = setTimeout(() => (t.hidden = true), 1500);
  }

  // ---------------- 마우스 요약 ----------------
  function rectDist(x, y, r) {
    const dx = Math.max(r.left - x, 0, x - r.right);
    const dy = Math.max(r.top - y, 0, y - r.bottom);
    return Math.round(Math.hypot(dx, dy));
  }
  function nearest(x, y) {
    let best = null;
    for (const b of visibleButtons()) {
      const d = rectDist(x, y, b.el.getBoundingClientRect());
      if (!best || d < best.d) best = { ...b, d };
    }
    return best;
  }

  // 클릭 처리 (실제 클릭과 '손떨림 흉내' 클릭이 같은 경로를 탄다)
  function processClick(x, y) {
    if (!state.plan) return toast("먼저 위에 오늘 할 일을 적어 주세요");
    const el = document.elementFromPoint(x, y);
    const btn = el && el.closest("[data-btn]");
    if (btn) return onButton(btn);
    const n = nearest(x, y);
    if (n && n.d <= NEAR_MISS_PX) {
      send({ type: "near_miss_click", nearest: n.id, label: n.label, distance_px: n.d });
    }
  }
  document.addEventListener("click", (e) => {
    if (e.target.closest(".teacher, .planbar, .ask, .facecam, .help-btn")) return;
    e.preventDefault(); e.stopPropagation();
    let x = e.clientX, y = e.clientY;
    if ($("tremor-toggle").checked && Math.random() < 0.7) {
      const a = Math.random() * Math.PI * 2, r = 14 + Math.random() * 14;
      x += Math.cos(a) * r; y += Math.sin(a) * r;
    }
    processClick(x, y);
  }, true);

  let dwell = { id: null, label: "", start: 0, notified: 0 };
  function resetDwell() { dwell = { id: null, label: "", start: 0, notified: 0 }; }
  document.addEventListener("mousemove", (e) => {
    if (e.target.closest(".teacher, .help-btn")) return resetDwell();
    const n = nearest(e.clientX, e.clientY);
    const id = n && n.d <= NEAR_PX ? n.id : null;
    if (id !== dwell.id) dwell = { id, label: id ? n.label : "", start: Date.now(), notified: 0 };
  });
  document.addEventListener("mouseleave", resetDwell);

  let idleNotified = 0;
  setInterval(() => {
    if (!state.plan || state.done || !$("ask").hidden) return;
    const now = Date.now();
    if (dwell.id) {
      const s = Math.floor((now - dwell.start) / 1000 / DWELL_STEP_S) * DWELL_STEP_S;
      if (s >= DWELL_STEP_S && s > dwell.notified) {
        dwell.notified = s;
        send({ type: "hover_dwell", near: dwell.id, label: dwell.label, dwell_s: s });
      }
    }
    const idle = Math.floor((now - state.lastProgressAt) / 1000 / IDLE_STEP_S) * IDLE_STEP_S;
    if (idle >= IDLE_STEP_S && idle > idleNotified) {
      idleNotified = idle;
      send({ type: "idle", idle_s: idle });
    }
  }, 500);

  // ---------------- 계획 입력 ----------------
  let planSource = "text";
  function startPlan(text, source) {
    text = (text || "").trim();
    if (!text) return;
    state.plan = text; state.lastProgressAt = Date.now(); idleNotified = 0;
    $("plan-shown").textContent = `계획: ${text}${source === "voice" ? " (말로)" : ""}`;
    send({ type: "plan", text, source });
    sendDom();
    $("plan-input").blur();
  }
  $("plan-form").addEventListener("submit", (e) => {
    e.preventDefault();
    startPlan($("plan-input").value, planSource);
    planSource = "text";
  });
  $("plan-input").addEventListener("input", () => (planSource = "text"));

  // 계획을 말로 입력 (Chrome Web Speech API, ko-KR). 다 말하면 바로 시작한다.
  let planRec = null;
  function listenPlan() {
    const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
    const status = $("plan-mic-state");
    if (!SR) { status.textContent = "이 브라우저는 음성 인식이 안 돼요 — 글로 적어 주세요"; return; }
    if (planRec) { planRec.stop(); return; }  // 한 번 더 누르면 멈춤
    const rec = new SR();
    rec.lang = "ko-KR"; rec.interimResults = true; rec.continuous = false;
    let finalText = "";
    rec.onstart = () => { $("plan-mic").classList.add("listening"); status.textContent = "🎤 듣는 중… 오늘 할 일을 말해 주세요"; };
    rec.onresult = (e) => {
      const text = [...e.results].map((r) => r[0].transcript).join(" ");
      $("plan-input").value = text;
      if (e.results[e.results.length - 1].isFinal) finalText = text;
    };
    rec.onerror = (e) => { status.textContent = `음성 인식이 안 돼요 (${e.error}) — 글로 적어 주세요`; };
    rec.onend = () => {
      planRec = null;
      $("plan-mic").classList.remove("listening");
      if (finalText.trim()) { status.textContent = ""; startPlan(finalText, "voice"); }
      else if (status.textContent.startsWith("🎤")) status.textContent = "잘 못 들었어요. 다시 눌러 주세요";
    };
    try { rec.start(); planRec = rec; } catch { status.textContent = "음성 인식을 시작하지 못했어요 — 글로 적어 주세요"; }
  }
  $("plan-mic").addEventListener("click", listenPlan);
  document.addEventListener("keydown", (e) => {
    if (e.key === "F2" && !asking) { e.preventDefault(); listenPlan(); }
  });

  // ---------------- 서버 메시지 ----------------
  function onServer(m) {
    switch (m.type) {
      case "profile": setProfile(m); break;
      case "thinking": $("thinking").hidden = false; break;
      case "decision": $("thinking").hidden = true; helpBusy(false); addLog(m.record); break;
      case "ask_approval": ask(m, "approve"); break;
      case "ask_check_in": ask(m, "check_in"); break;
      case "cancel_ask": speechSynthesis.cancel(); finishAsk(null); break;
      case "self_resolved": if (m.text) toast(m.text); break;
      case "clue": showClue(m.text); speak(m.text, m.volume, m.rate); break;
      case "toast_speak": toast(m.text); speak(m.text, m.volume, m.rate); break;
      case "highlight": highlight(m.target_id, m.blink); break;
      case "clear_highlight": clearHighlight(); break;
      case "speak":
        if (m.banner) {
          if (!isAway()) break;  // 그사이 화면으로 돌아왔으면 부르지 않는다
          showAttnBanner(m.text);
        }
        speak(m.text, m.volume, m.rate); break;
      case "stop_speaking": speechSynthesis.cancel(); hideAttnBanner(); break;
      case "teacher_note": addNote(m.note); break;
      case "report_thinking": $("report-thinking").hidden = false; break;
      case "report": showReport(m.markdown); break;
    }
  }

  // ---------------- 교사용 보고서 ----------------
  $("report-btn").addEventListener("click", () => send({ type: "make_report" }));
  function showReport(md) {
    $("report-thinking").hidden = true;
    const html = [];
    let inList = false;
    const inline = (s) => esc(s).replace(/\*\*(.+?)\*\*/g, "<b>$1</b>");
    for (const line of (md || "").split("\n")) {
      const isItem = line.startsWith("- ");
      if (inList && !isItem) { html.push("</ul>"); inList = false; }
      if (line.startsWith("## ")) html.push(`<h2>${inline(line.slice(3))}</h2>`);
      else if (line.startsWith("# ")) html.push(`<h1>${inline(line.slice(2))}</h1>`);
      else if (isItem) { if (!inList) { html.push("<ul>"); inList = true; } html.push(`<li>${inline(line.slice(2))}</li>`); }
      else if (line.startsWith("> ")) html.push(`<blockquote>${inline(line.slice(2))}</blockquote>`);
      else if (line.trim()) html.push(`<div>${inline(line)}</div>`);
    }
    if (inList) html.push("</ul>");
    $("report").innerHTML = html.join("");
    $("report").hidden = false;
    $("report").scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  function setProfile(m) {
    profile = m.profile;
    const sel = $("profile-select");
    if (m.profiles) sel.innerHTML = m.profiles.map((p) => `<option value="${p}">${{ student_a_default: "가상 학생 A (기본)", student_a_quick_hint: "가상 학생 A (빠른 힌트 선호)" }[p] || p}</option>`).join("");
    sel.value = profile.profile_id;
  }
  $("profile-select").addEventListener("change", (e) => send({ type: "set_profile", profile_id: e.target.value }));

  function highlight(id, blink) {
    clearHighlight();
    const el = document.getElementById(id);
    if (el) el.classList.add("hl", ...(blink ? ["blink"] : []));
  }
  function clearHighlight(onlyId) {
    document.querySelectorAll(".hl").forEach((el) => {
      if (!onlyId || el.id === onlyId) el.classList.remove("hl", "blink");
    });
  }

  function speak(text, volume = 0.5, rate = 0.9, onend) {
    if (!("speechSynthesis" in window) || !text) return onend && onend();
    speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(text);
    u.lang = "ko-KR"; u.volume = volume; u.rate = rate;
    const ko = speechSynthesis.getVoices().find((v) => v.lang.startsWith("ko"));
    if (ko) u.voice = ko;
    if (onend) { u.onend = onend; u.onerror = onend; }
    speechSynthesis.speak(u);
  }

  // ---------------- 집중 이탈 알림 띠 ----------------
  const ATTN_BANNER_MS = 6000;  // 한 번 부를 때 보여 주는 시간 (다음 부르기는 8초 간격)
  function showAttnBanner(text) {
    $("attn-text").textContent = text;
    $("attn-banner").hidden = false;
    clearTimeout(showAttnBanner._t); showAttnBanner._t = setTimeout(hideAttnBanner, ATTN_BANNER_MS);
  }
  function hideAttnBanner() { clearTimeout(showAttnBanner._t); $("attn-banner").hidden = true; }

  // ---------------- 위치 단서 ----------------
  function showClue(text) {
    $("clue-text").textContent = text;
    $("clue").hidden = false;
    clearTimeout(showClue._t); showClue._t = setTimeout(() => ($("clue").hidden = true), 12000);
  }

  // ---------------- 도와줘 (버튼 · F4 · 선택하면 음성) ----------------
  function helpBusy(on) {
    $("help-btn").disabled = on;
    $("help-label").textContent = on ? "잠깐만…" : "도와줘";
    clearTimeout(helpBusy._t);
    if (on) helpBusy._t = setTimeout(() => helpBusy(false), 30000);  // 응답이 없어도 다시 누를 수 있게
  }
  function requestHelp() {
    if (!state.plan) return toast("먼저 위에 오늘 할 일을 적어 주세요");
    if (state.done || $("help-btn").disabled) return;
    // 묻는 창이 떠 있으면 '도와줘'는 곧 "응"이다
    if (asking) return finishAsk(asking.mode === "check_in" ? "hint" : "approve");
    helpBusy(true);
    send({ type: "help_request" });
  }
  $("help-btn").addEventListener("click", requestHelp);
  document.addEventListener("keydown", (e) => {
    if (e.key === "F4" && !e.altKey && !e.ctrlKey) { e.preventDefault(); if (!e.repeat) requestHelp(); }
  });

  // 음성으로 부르기: 켠 동안에만 듣는다. 다른 음성 인식이나 안내 음성이 나오는 동안은 쉰다.
  let helpRec = null;
  function helpVoiceStep() {
    const want = $("help-voice").checked && state.plan && !state.done && !asking && !planRec
      && !$("help-btn").disabled && !speechSynthesis.speaking;
    if (!want) { if (helpRec) { const r = helpRec; helpRec = null; r.abort(); } return; }
    if (helpRec) return;
    const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
    const off = (msg) => { $("help-voice").checked = false; toast(msg); };
    if (!SR) return off("이 브라우저는 음성 인식이 안 돼요. 버튼이나 F4를 써 주세요");
    const rec = new SR();
    rec.lang = "ko-KR"; rec.continuous = true; rec.interimResults = true;
    rec.onresult = (e) => {
      const heard = [...e.results].slice(e.resultIndex).map((r) => r[0].transcript).join(" ");
      if (helpRec === rec && /도와|도움/.test(heard)) { helpRec = null; rec.abort(); requestHelp(); }
    };
    rec.onerror = (e) => {
      if (e.error === "not-allowed" || e.error === "service-not-allowed") off("마이크를 쓸 수 없어요. 버튼이나 F4를 써 주세요");
    };
    rec.onend = () => { if (helpRec === rec) helpRec = null; };
    try { rec.start(); helpRec = rec; } catch { /* 다음 번에 다시 시도 */ }
  }
  setInterval(helpVoiceStep, 500);

  // ---------------- 승인 묻기 / 확인 질문 (음성 → 실패 시 키보드·버튼) ----------------
  let asking = null;
  function ask(m, mode) {
    finishAsk(null);
    helpBusy(false);
    if (helpRec) { const r = helpRec; helpRec = null; r.abort(); }
    $("ask-text").textContent = m.message || "도움을 받을까?";
    $("ask-help-approve").hidden = mode !== "approve";
    $("ask-choices").hidden = mode !== "check_in";
    $("ask").hidden = false;
    const deadline = Date.now() + (m.timeout_s || 15) * 1000;
    asking = { mode, timer: setInterval(() => {
      const left = Math.ceil((deadline - Date.now()) / 1000);
      $("ask-timer").textContent = `${left}초`;
      if (left <= 0) finishAsk("timeout");
    }, 250), rec: null };
    $("ask-mic").textContent = "";
    speak(m.message, profile ? profile.voice_volume : 0.5, profile ? profile.voice_rate : 0.9, startListening);
  }
  function startListening() {
    const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!asking) return;
    if (!SR) { $("ask-mic").textContent = "음성 인식 없음 — 키보드를 써 주세요"; return; }
    const rec = new SR();
    rec.lang = "ko-KR"; rec.continuous = true; rec.interimResults = true;
    rec.onresult = (e) => {
      const text = [...e.results].map((r) => r[0].transcript).join(" ");
      $("ask-mic").textContent = `들은 말: “${text}”`;
      if (asking && asking.mode === "check_in") {
        if (/혼자|괜찮|아니|싫어/.test(text)) finishAsk("alone");
        else if (/힌트|도와|알려|응|네/.test(text)) finishAsk("hint");
      } else if (/아니|싫어|하지 ?마|노/.test(text)) finishAsk("reject");
      else if (/응|네|예|좋아|그래|어/.test(text)) finishAsk("approve");
    };
    rec.onerror = () => { $("ask-mic").textContent = "음성 인식이 안 돼요 — 키보드를 써 주세요"; };
    try { rec.start(); asking.rec = rec; $("ask-mic").textContent = "🎤 듣는 중…"; } catch { /* 키보드로 대체 */ }
  }
  function finishAsk(answer) {
    if (!asking) return;
    clearInterval(asking.timer);
    try { asking.rec && asking.rec.abort(); } catch { /* noop */ }
    const mode = asking.mode;
    asking = null;
    $("ask").hidden = true;
    if (answer) send({ type: mode === "check_in" ? "check_in_answer" : "approval", answer });
  }
  document.addEventListener("keydown", (e) => {
    if (!asking) return;
    if (asking.mode === "check_in") {
      if (e.key === "1") { e.preventDefault(); finishAsk("hint"); }
      if (e.key === "2" || e.key === "Escape") { e.preventDefault(); finishAsk("alone"); }
      return;
    }
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); finishAsk("approve"); }
    if (e.key === "Escape") { e.preventDefault(); finishAsk("reject"); }
  });
  $("choice-hint").addEventListener("click", () => finishAsk("hint"));
  $("choice-alone").addEventListener("click", () => finishAsk("alone"));

  // ---------------- 교사 패널 ----------------
  function esc(s) { return String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c])); }
  const KIND = { next_button: "버튼 강조 제안", re_engage: "다시 부르기", teacher_alert: "교사에게 알림", check_in: "확인 질문", clue: "위치 단서" };
  function addLog(r) {
    const d = r.decision || { outcome: "보류", evidence: [] };
    const answer = r.approval ? ` · 학생 응답: ${{ approve: "승인", reject: "거절", timeout: "응답 없음", self_resolved: "스스로 해결", hint: "힌트 받기", alone: "혼자 할게" }[r.approval.answer]}` : "";
    const li = document.createElement("li");
    li.innerHTML = `<div class="head"><span class="badge ${esc(d.outcome)}">${esc(d.outcome)}</span>
      <span>${esc(KIND[d.kind] || "")}${d.target_id ? " → " + esc(r.target_label || d.target_id) : ""}</span></div>
      <div class="trig">시점: ${esc(r.trigger)}${esc(answer)}</div>
      ${d.message ? `<div class="msg">“${esc(d.message)}”</div>` : ""}
      <ul class="ev">${(r.evidence_plain || d.evidence || []).map((x) => `<li>${esc(x)}</li>`).join("")}</ul>
      <div class="meta">${esc(r.seconds)}초 · 도구 ${esc((r.tools || []).length)}회${r.errors ? " · 오류 " + esc(r.errors.length) : ""}</div>`;
    $("log").prepend(li);
  }
  function addNote(n) {
    const li = document.createElement("li");
    li.textContent = `${new Date().toLocaleTimeString()} · ${n.step} · ${n.reason}`;
    $("notes").prepend(li);
    $("note-count").textContent = $("notes").children.length;
  }

  // ---------------- 집중 상태 (카메라 또는 시연용 흉내) ----------------
  const attention = { camera: null, sim: false };
  function currentAttention() {
    if (attention.sim) return { camera_on: true, face_present: true, facing_screen: false };
    if (attention.camera) return { camera_on: true, ...attention.camera };
    return { camera_on: false };
  }
  function isAway() {
    const a = currentAttention();
    return a.camera_on && !(a.face_present && a.facing_screen);
  }
  let lastAttentionKey = "";
  function pushAttention(force) {
    const a = currentAttention();
    if (!isAway()) hideAttnBanner();  // 화면을 보거나 카메라를 끄면 언제나 닫는다
    const key = JSON.stringify(a);
    if (force || key !== lastAttentionKey) { lastAttentionKey = key; send({ type: "attention", ...a }); }
  }
  $("sim-away").addEventListener("change", (e) => { attention.sim = e.target.checked; pushAttention(); });
  setInterval(() => pushAttention(true), 2000);

  // attention.js(카메라 모듈)가 쓰는 연결점
  window.studyApp = {
    setCameraAttention(a) {
      attention.camera = a;
      pushAttention();
    },
    isPracticing: () => Boolean(state.plan) && !state.done,
    lastInputAt: () => lastInputAt,
  };

  connect();
})();
