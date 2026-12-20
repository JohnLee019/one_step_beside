// 카메라 집중 확인 (얼굴·눈동자 추적)
// - 브라우저 안에서만 계산하고, 서버에는 {face_present, facing_screen}만 보낸다. 영상은 저장·전송하지 않는다.
// - 표정(감정) 분석은 하지 않는다.
// - 키보드·마우스를 쓰는 중(마지막 입력 3초 이내)이면 아래를 보거나 시선이 벗어나도 '화면 보는 중'으로 본다.

const TASKS_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";
const MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";
const INPUT_GRACE_MS = 3000;   // 입력 뒤 이 시간 동안은 '작업 중'
const DEBOUNCE_MS = 500;       // 상태가 이 시간 이상 이어질 때만 바꾼다
const CALIB_MS = 3000;

const $ = (id) => document.getElementById(id);

// MediaPipe Face Mesh 번호 (눈동자 포함 478점 모델)
const EYE_R = { outer: 33, inner: 133, top: 159, bottom: 145, iris: [468, 469, 470, 471, 472] };
const EYE_L = { outer: 263, inner: 362, top: 386, bottom: 374, iris: [473, 474, 475, 476, 477] };
const EYE_R_RING = [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7];
const EYE_L_RING = [263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249];
const NOSE = 1, CHEEK_R = 234, CHEEK_L = 454, FOREHEAD = 10, CHIN = 152;

const DEFAULT_CALIB = { gx: 0.5, gy: 0.5, yaw: 0.5, pitch: 0.55 };
let calib = loadCalib();
let landmarker = null, stream = null, running = false;
let committed = null, candidate = null, candidateSince = 0, awaySince = null;
let calibrating = null;

// ---------- 화면 요소 ----------
function setStatus(text, kind = "") {
  $("cam-state").textContent = text;
  const waiting = running && !window.studyApp.isPracticing();
  $("cam-status").textContent = text + (waiting ? " · 연습을 시작하면 알림이 켜져요" : "");
  $("cam-dot").className = "facecam-dot " + kind;
}
function showFacecam(show) { $("facecam").hidden = !show; }
function setHidden(hidden) {
  $("facecam").classList.toggle("collapsed", hidden);
  $("cam-hide").textContent = hidden ? "보이기 (H)" : "숨기기 (H)";
  localStorage.setItem("facecamHidden", hidden ? "1" : "0");
}
setHidden(localStorage.getItem("facecamHidden") === "1");
$("cam-hide").addEventListener("click", () => setHidden(!$("facecam").classList.contains("collapsed")));
document.addEventListener("keydown", (e) => {
  if ((e.key === "h" || e.key === "H" || e.key === "ㅗ") && !e.target.closest("input, textarea") && !$("facecam").hidden) {
    setHidden(!$("facecam").classList.contains("collapsed"));
  }
});

// ---------- 시선 계산 ----------
function ratio(v, a, b) { const d = b - a; return Math.abs(d) < 1e-6 ? 0.5 : (v - a) / d; }
function irisCenter(lm, idx) {
  const pts = idx.map((i) => lm[i]);
  return { x: pts.reduce((s, p) => s + p.x, 0) / pts.length, y: pts.reduce((s, p) => s + p.y, 0) / pts.length };
}
function measure(lm, blend) {
  const eye = (E) => {
    const c = irisCenter(lm, E.iris);
    const left = Math.min(lm[E.outer].x, lm[E.inner].x), right = Math.max(lm[E.outer].x, lm[E.inner].x);
    return { gx: ratio(c.x, left, right), gy: ratio(c.y, lm[E.top].y, lm[E.bottom].y) };
  };
  const r = eye(EYE_R), l = eye(EYE_L);
  const score = (name) => {
    const cat = blend && blend.categories && blend.categories.find((c) => c.categoryName === name);
    return cat ? cat.score : 0;
  };
  return {
    gx: (r.gx + l.gx) / 2,
    gy: (r.gy + l.gy) / 2,
    yaw: ratio(lm[NOSE].x, lm[CHEEK_R].x, lm[CHEEK_L].x),
    pitch: ratio(lm[NOSE].y, lm[FOREHEAD].y, lm[CHIN].y),
    closed: score("eyeBlinkLeft") > 0.55 && score("eyeBlinkRight") > 0.55,
  };
}
function classify(m) {
  if (!m) return "none";
  if (m.closed) return "closed";
  const dYaw = m.yaw - calib.yaw, dPitch = m.pitch - calib.pitch, dx = m.gx - calib.gx, dy = m.gy - calib.gy;
  if (dPitch > 0.12 || dy > 0.18) return "down";            // 아래 (키보드·마우스 쪽)
  if (Math.abs(dYaw) > 0.17 || Math.abs(dx) > 0.14 || dPitch < -0.15 || dy < -0.25) return "away";
  return "look";
}

// ---------- 상태 결정 (입력 중 보정 + 흔들림 방지) ----------
const LABEL = { look: "화면 보는 중", working: "작업 중 (보는 중)", down: "아래를 봄", away: "다른 곳을 봄",
                closed: "눈 감음", none: "얼굴 없음" };
function decide(raw, now) {
  const typing = now - window.studyApp.lastInputAt() < INPUT_GRACE_MS;
  const state = raw !== "look" && typing ? "working" : raw;
  if (state !== candidate) { candidate = state; candidateSince = now; }
  if (committed !== candidate && now - candidateSince >= DEBOUNCE_MS) {
    committed = candidate;
    const looking = committed === "look" || committed === "working";
    awaySince = looking ? null : (awaySince || candidateSince);
    window.studyApp.setCameraAttention({ face_present: committed !== "none", facing_screen: looking });
  }
  return committed || state;
}

// ---------- 그리기 ----------
function draw(lm, state) {
  const cv = $("cam-overlay"), v = $("cam");
  if (cv.width !== v.videoWidth) { cv.width = v.videoWidth; cv.height = v.videoHeight; }
  const ctx = cv.getContext("2d");
  ctx.clearRect(0, 0, cv.width, cv.height);
  const color = state === "look" || state === "working" ? "#33c26b" : state === "none" ? "#e05050" : "#f0a030";
  ctx.lineWidth = 3; ctx.strokeStyle = color; ctx.strokeRect(1.5, 1.5, cv.width - 3, cv.height - 3);
  if (!lm) return;
  const P = (p) => [p.x * cv.width, p.y * cv.height];
  ctx.lineWidth = 1.5;
  for (const ring of [EYE_R_RING, EYE_L_RING]) {
    ctx.beginPath();
    ring.forEach((i, n) => { const [x, y] = P(lm[i]); n ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
    ctx.closePath(); ctx.stroke();
  }
  for (const E of [EYE_R, EYE_L]) {
    const c = irisCenter(lm, E.iris);
    const [cx, cy] = P(c), [ex] = P(lm[E.iris[1]]);
    ctx.beginPath(); ctx.arc(cx, cy, Math.max(2.5, Math.abs(ex - cx)), 0, Math.PI * 2); ctx.stroke();
    ctx.beginPath(); ctx.arc(cx, cy, 2, 0, Math.PI * 2); ctx.fillStyle = color; ctx.fill();
  }
}

// ---------- 보정 ----------
function loadCalib() {
  try { return { ...DEFAULT_CALIB, ...JSON.parse(localStorage.getItem("gazeCalib") || "{}") }; }
  catch { return { ...DEFAULT_CALIB }; }
}
$("cam-calibrate").addEventListener("click", () => {
  if (!running) return;
  calibrating = { until: performance.now() + CALIB_MS, samples: [] };
});
function calibStep(m, now) {
  const left = Math.ceil((calibrating.until - now) / 1000);
  if (m && !m.closed) calibrating.samples.push(m);
  if (now < calibrating.until) { setStatus(`화면 가운데를 보세요… ${left}`, "away"); return true; }
  const s = calibrating.samples;
  if (s.length > 5) {
    const avg = (k) => s.reduce((a, x) => a + x[k], 0) / s.length;
    calib = { gx: avg("gx"), gy: avg("gy"), yaw: avg("yaw"), pitch: avg("pitch") };
    localStorage.setItem("gazeCalib", JSON.stringify(calib));
    setStatus("보정 완료", "look");
  } else {
    setStatus("보정 실패: 얼굴이 잘 보이게 해 주세요", "none");
  }
  calibrating = null;
  return true;
}

// ---------- 시작 / 중지 ----------
async function start() {
  showFacecam(true);
  setStatus("카메라 권한 요청 중… (브라우저 위쪽 창에서 '허용')", "");
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    return fail("이 브라우저는 카메라를 쓸 수 없어요. Chrome 으로 http://localhost:8000 을 열어 주세요.");
  }
  try {
    // 1) 권한부터 요청한다 (모델을 기다리다 권한 창이 안 뜨는 일이 없도록)
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 }, audio: false });
  } catch (err) {
    const name = err && err.name;
    if (name === "NotAllowedError") return fail("카메라 권한이 거부됐어요. 주소창 왼쪽 자물쇠(🔒) → 카메라 '허용' 후 다시 켜 주세요.");
    if (name === "NotFoundError") return fail("연결된 카메라를 찾을 수 없어요.");
    if (name === "NotReadableError") return fail("다른 프로그램(Zoom 등)이 카메라를 쓰고 있어요. 그 프로그램을 닫아 주세요.");
    return fail("카메라를 켤 수 없어요: " + (err && err.message ? err.message : err));
  }
  const video = $("cam");
  video.srcObject = stream;
  await video.play();
  // 2) 얼굴 인식 모델 준비
  setStatus("얼굴 인식 준비 중… (처음 한 번 약 4MB 내려받기)", "");
  try {
    if (!landmarker) {
      const vision = await import(`${TASKS_URL}/vision_bundle.mjs`);
      const fileset = await vision.FilesetResolver.forVisionTasks(`${TASKS_URL}/wasm`);
      landmarker = await vision.FaceLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: MODEL_URL },
        runningMode: "VIDEO", numFaces: 1, outputFaceBlendshapes: true,
      });
    }
  } catch (err) {
    return fail("얼굴 인식 모델을 내려받지 못했어요. 인터넷 연결을 확인해 주세요.");
  }
  // 3) 추적
  running = true;
  committed = candidate = null; awaySince = null;
  let lastT = 0;
  const tick = (t) => {
    if (!running) return;
    if (t - lastT > 100 && video.readyState >= 2) {  // 약 10fps
      lastT = t;
      const res = landmarker.detectForVideo(video, t);
      const lm = res.faceLandmarks && res.faceLandmarks[0];
      const m = lm ? measure(lm, res.faceBlendshapes && res.faceBlendshapes[0]) : null;
      const now = performance.now();
      if (calibrating && calibStep(m, now)) { draw(lm, "away"); }
      else {
        const state = decide(classify(m), Date.now());
        draw(lm, state);
        const away = awaySince ? ` ${Math.floor((Date.now() - awaySince) / 1000)}초` : "";
        const kind = state === "look" || state === "working" ? "look" : state === "none" ? "none" : "away";
        setStatus((LABEL[state] || state) + (kind === "look" ? "" : away), kind);
      }
    }
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

function fail(message) {
  setStatus(message, "none");
  $("camera-toggle").checked = false;
  stopStream();
  // 실패 문구는 교사 패널에 남기고, 얼굴 창은 잠시 뒤 닫는다
  setTimeout(() => { if (!running) showFacecam(false); }, 6000);
}

function stopStream() {
  running = false;
  if (stream) stream.getTracks().forEach((t) => t.stop());
  stream = null;
}

function stop() {
  stopStream();
  showFacecam(false);
  setStatus("", "");
  committed = candidate = null; awaySince = null;
  window.studyApp.setCameraAttention(null);
}

$("camera-toggle").addEventListener("change", (e) => (e.target.checked ? start() : stop()));
