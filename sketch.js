// ============================================================
//  Light Chaser · 手势聚光灯
//
//  识别引擎：MediaPipe Tasks Vision — Gesture Recognizer
//  模型：本地 gesture_recognizer.task（约 8.4 MB，内含
//        hand_landmarker.task + hand_gesture_recognizer.task）
//  绘制：p5.js
//
//  这一版和旧版（ml5.js HandPose）的区别：
//    ✗ 没有任何 ml5 代码、没有 ml5 的脚本标签、没有 ml5 的模型下载
//    ✓ 模型只从本地 ./gesture_recognizer.task 读取，一次加载、不联网下载权重
//    ✓ 一次推理同时给出 21 个手部关键点 + 手势分类
//      （Closed_Fist / Open_Palm / Pointing_Up / Victory / Thumb_Up / …）
//    ✓ GPU delegate 优先，失败自动回退 CPU（WASM）
//    ✓ 推理与绘制解耦：绘制保持 60fps，推理按帧抽样跑
//
//  交互：
//    手掌移动            → 光斑跟随手腕（镜像，像照镜子）
//    手靠近 / 远离镜头    → 手掌在画面里越大，光斑越大
//    握拳（Closed_Fist）  → 熄灭聚光灯（连续 3 次判定生效）
//    摊开手掌（Open_Palm）→ 重新点亮
//    SPACE               → 手动开关灯
//    [ / ]               → 微调远近灵敏度（校准光斑大小范围）
//    R                   → 重置校准
//    鼠标                → 没有手的时候，鼠标也能带着光斑走
//
//  ------------------------------------------------------------
//  【为什么这样做性能更好】
//    ml5 1.x 的 HandPose 是 tfjs 运行时 + 每帧整帧推理，主线程被
//    tensor 拷贝和 readPixels 占满，所以又慢又掉帧。
//    这里换成 MediaPipe 原生 Graph（WebGL2 GPU delegate）：
//      · 输入直接是 <video>，中间不经过 canvas / tensor 来回拷贝
//      · 只有画面真的换了新帧（video.currentTime 变化）才推理
//      · 每 2 帧推理一次（DETECT_EVERY_N_FRAMES），绘制仍然是 60fps
//      · 光斑用缓动插值跟随，30fps 的识别结果看起来依然连续
//  ------------------------------------------------------------
// ============================================================

// ---- MediaPipe Tasks Vision 运行时 ----
// 优先读本机 vendor/ 里的文件（离线可用、没有 CDN 延迟），
// 只有本地文件缺失时才退回 jsDelivr。
const MP_VERSION = "1.2.3";
const MP_CDN_BASE = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VERSION}`;
const MP_SOURCES = [
  {
    label: "本地",
    module: "./vendor/tasks-vision/vision_bundle.js",
    wasm: "./vendor/tasks-vision/wasm",
  },
  {
    label: "CDN",
    module: `${MP_CDN_BASE}/vision_bundle.mjs`,
    wasm: `${MP_CDN_BASE}/wasm`,
  },
];

// 手势模型：本地文件
const MODEL_PATH = "./gesture_recognizer.task";

// 每 N 帧做一次推理：1 = 每帧都推理（最跟手、最耗性能），2 = 折中
// 运行时会按实际推理耗时自适应（见 maybeRecognize）
let detectInterval = 2;
const DETECT_INTERVAL_MIN = 1;
const DETECT_INTERVAL_MAX = 4;

// 首次加载要下载 ~23 MB（WASM 14.7 + 模型 8.4）。
// 本地秒开，但走公网 / 手机 4G 时可能很慢，所以给足 3 分钟。
const MODEL_LOAD_TIMEOUT_MS = 300000;

// ---- 识别器状态 ----
let recognizer = null;
let modelReady = false;
let delegateUsed = "—";
let runtimeSource = "—";
let starting = false;
let started = false;
let mouseFallback = false; // 模型起不来时退回鼠标操作
let startError = "";
let modelLoadMs = 0;

// ---- 摄像头 ----
let video = null;
let currentStream = null;
let lastVideoTime = -1;
let usingMirror = true;

// ---- 识别结果 ----
let handPresent = false;
let lastHandAt = 0;
let lastLandmarks = null;
let currentGesture = "None";
let currentGestureScore = 0;
let gestureCandidate = "";
let gestureCount = 0;

// ---- 性能统计 ----
let detectFps = 0;
let detectCount = 0;
let detectWindowStart = 0;
let lastDetectMs = 0;

// ---- 光斑显示值（每帧向 target 缓动）----
let lightOn = true;
let lightX = 320;
let lightY = 240;
let lightRadius = 150;
let lightPower = 0;

// ---- 目标值 ----
let targetX = 320;
let targetY = 240;
let targetRadius = 150;

// ---- 缓动系数（0~1，越大越"跟手"）----
const EASE_POS = 0.22;
const EASE_RADIUS = 0.2;
const EASE_POWER = 0.12;

// ---- 半径范围 ----
const RADIUS_MIN = 60;
const RADIUS_MAX = 380;
const RADIUS_STEP = 22;
const RADIUS_DEFAULT = 150;

// ---- 手掌尺度 → 半径 的校准范围 ----
// 尺度 = 手腕(0) 到中指根(9) 的距离，归一化到画面高（0~1）
// 手贴近镜头约 0.24+，伸直手臂约 0.09
let handNear = 0.24; // 视为"手很近" → 最大光斑
let handFar = 0.09;  // 视为"手很远" → 最小光斑
const SPAN_SMOOTH = 0.25;
let smoothSpan = 0;

// ---- 手势防抖 ----
const GESTURE_FRAMES = 3; // 连续 3 次相同手势才生效

// ---- 鼠标兜底：手消失后，只有近期移动过鼠标才接管 ----
let lastMouseMoveAt = -Infinity;
const MOUSE_TAKEOVER_MS = 1500;

// ---- 碎片系统 ----
const FRAG_COUNT = 130;
let fragments = [];

// ---- DOM ----
let hudEl, hudHandEl, hudGestureEl, hudLightEl, hudPerfEl, overlayEl, startBtnEl, statusEl;

// ============================================================
//  setup
// ============================================================
function setup() {
  createCanvas(windowWidth, windowHeight);
  pixelDensity(1);

  lightX = targetX = width / 2;
  lightY = targetY = height / 2;
  lightRadius = targetRadius = RADIUS_DEFAULT;

  initFragments();
  cacheDomElements();

  if (startBtnEl) startBtnEl.addEventListener("click", startCamera);
}

function cacheDomElements() {
  hudEl = document.getElementById("hud");
  hudHandEl = document.getElementById("hudHand");
  hudGestureEl = document.getElementById("hudGesture");
  hudLightEl = document.getElementById("hudLight");
  hudPerfEl = document.getElementById("hudPerf");
  overlayEl = document.getElementById("overlay");
  startBtnEl = document.getElementById("startBtn");
  statusEl = document.getElementById("status");
}

let statusBase = "";

function setStatus(text, isError) {
  if (!statusEl) return;
  statusBase = text;
  statusEl.textContent = text;
  statusEl.className = isError ? "error" : "";
}

// 加载期间在状态文字后面追加"已 N 秒"，让人知道没有卡死。
// 公网首次加载要下载 23 MB，不显示计时很容易被误判为挂了。
function startLoadTicker() {
  const t0 = performance.now();
  return setInterval(() => {
    const s = Math.round((performance.now() - t0) / 1000);
    if (s < 1 || !statusEl) return;
    statusEl.textContent = statusBase + "（已 " + s + " 秒）";
  }, 400);
}

function hideOverlay() {
  if (overlayEl) overlayEl.classList.add("hidden");
  if (hudEl) hudEl.classList.add("visible");
}

// ============================================================
//  启动：摄像头 → 模型 → 检测
// ============================================================
async function startCamera() {
  if (starting || started) return;
  starting = true;
  if (startBtnEl) startBtnEl.disabled = true;
  setStatus("正在请求摄像头…");

  try {
    // file:// 下浏览器会拦掉 ES module / WASM 的加载，先给出明确提示
    if (location.protocol === "file:") {
      throw new Error(
        "不能用 file:// 直接打开。请双击 start.cmd（或用 VS Code Live Server）从 http://127.0.0.1 打开"
      );
    }

    // ---------- 1. 摄像头 ----------
    const stream = await withTimeout(getUserMediaWithFallback("user"), 15000, "请求摄像头");
    const camPreviewEl = document.getElementById("cam-preview");
    video = camPreviewEl || createFallbackVideo();
    attachStream(stream);
    await video.play().catch(() => {});
    await waitForVideo();

    if (!video.videoWidth) throw new Error("摄像头没有输出画面（videoWidth = 0）");

    // ---------- 2. 本地模型 ----------
    const conn = navigator.connection;
    if (conn && /(^|-)2g$|^3g$/.test(conn.effectiveType || "")) {
      setStatus("网络较慢（" + conn.effectiveType + "），首次需下载约 23 MB，请耐心等…");
    } else {
      setStatus("正在加载手势模型（首次约需下载 23 MB）…");
    }
    const t0 = performance.now();
    const ticker = startLoadTicker();
    try {
      await withTimeout(loadGestureModel(), MODEL_LOAD_TIMEOUT_MS, "加载手势模型");
    } finally {
      clearInterval(ticker);
    }
    modelLoadMs = Math.round(performance.now() - t0);

    // ---------- 2.5 预热 ----------
    // 第一次推理要编译 GPU 着色器，可能卡好几秒。放在"加载中"做掉，
    // 免得用户一开摄像头第一下手势半天没反应。
    setStatus("正在预热模型（首次推理）…");
    try {
      recognizer.recognizeForVideo(video, performance.now());
      recognizer.recognizeForVideo(video, performance.now());
      console.log("[Light Chaser] 预热完成");
    } catch (e) {
      console.warn("[Light Chaser] 预热推理失败（可忽略）：", e);
    }

    // ---------- 3. 跑起来 ----------
    started = true;
    starting = false;
    detectWindowStart = performance.now();
    hideOverlay();
    setStatus("");
    console.log(
      `[Light Chaser] 模型就绪：${delegateUsed} delegate，加载 ${modelLoadMs}ms，` +
        `输入 ${video.videoWidth}×${video.videoHeight}`
    );
  } catch (err) {
    starting = false;
    started = false;
    mouseFallback = true;
    startError = (err && err.message) || String(err);
    modelReady = false;
    recognizer = null;

    // 摄像头没用了就关掉，别留着预览窗
    if (currentStream) {
      currentStream.getTracks().forEach((t) => t.stop());
      currentStream = null;
    }
    if (video && video.classList) video.classList.remove("visible");
    const overlayCanvas = document.getElementById("cam-overlay");
    if (overlayCanvas) overlayCanvas.classList.remove("visible");

    if (startBtnEl) {
      startBtnEl.disabled = false;
      startBtnEl.textContent = "重试";
    }
    if (hudEl) hudEl.classList.add("visible");
    setStatus("启动失败：" + startError + "（已切到鼠标模式）", true);
    console.error("[Light Chaser] 启动失败：", err);
  }
}

function createFallbackVideo() {
  const v = document.createElement("video");
  v.muted = true;
  v.playsInline = true;
  v.id = "cam-preview";
  v.style.cssText =
    "position:fixed;right:20px;bottom:20px;width:160px;height:120px;z-index:6;display:block";
  document.body.appendChild(v);
  return v;
}

// 加载 MediaPipe 模型（本地 .task 文件 + 本地运行时，失败才走 CDN）
async function loadGestureModel() {
  const failures = [];

  for (const src of MP_SOURCES) {
    let stage = "运行时脚本";
    try {
      setStatus("正在加载运行时（" + src.label + "）…");
      const mod = await import(src.module);

      stage = "WASM 运行时";
      setStatus("正在初始化 WASM 运行时…");
      const vision = await mod.FilesetResolver.forVisionTasks(src.wasm);

      stage = "手势模型";
      setStatus("正在加载推理内核与模型（约 23 MB）…");
      const build = (delegate) =>
        mod.GestureRecognizer.createFromOptions(vision, {
          baseOptions: { modelAssetPath: MODEL_PATH, delegate },
          runningMode: "VIDEO",
          numHands: 1,
          minHandDetectionConfidence: 0.5,
          minHandPresenceConfidence: 0.5,
          minTrackingConfidence: 0.5,
        });

      try {
        recognizer = await build("GPU");
        delegateUsed = "GPU";
      } catch (e) {
        console.warn("[Light Chaser] GPU delegate 不可用，回退 CPU：", e);
        stage = "手势模型（CPU）";
        recognizer = await build("CPU");
        delegateUsed = "CPU";
      }

      if (recognizer) {
        modelReady = true;
        runtimeSource = src.label;
        return;
      }
      throw new Error("GestureRecognizer 没有返回实例");
    } catch (e) {
      const detail = await explainFailure(src, stage);
      failures.push(`${src.label}【${stage}】${(e && e.message) || e}${detail ? " → " + detail : ""}`);
      console.warn(`[Light Chaser] ${src.label} 来源加载失败（${stage}）：`, e, detail);
    }
  }

  const err = new Error(failures.join(" ｜ "));
  err.failures = failures;
  throw err;
}

// 失败时顺手探一下：到底是 404、被服务器拦、还是根本连不上
async function explainFailure(src, stage) {
  const probe = async (url) => {
    try {
      const r = await fetch(url, { method: "HEAD", cache: "no-store" });
      return `${url} → HTTP ${r.status}`;
    } catch (e) {
      return `${url} → 请求失败（网络不可达 / 被拦截）`;
    }
  };
  try {
    if (stage === "运行时脚本") return await probe(src.module);
    if (stage === "WASM 运行时") return await probe(src.wasm + "/vision_wasm_internal.js");
    return await probe(MODEL_PATH);
  } catch (e) {
    return "";
  }
}

// ============================================================
//  每帧：按需推理（只有新视频帧 + 抽样帧才跑）
// ============================================================
function maybeRecognize() {
  if (!started || !modelReady || !recognizer || !video) return;
  if (video.readyState < 2 || !video.videoWidth) return;
  if (video.currentTime === lastVideoTime) return; // 视频还没出新帧
  if (frameCount % detectInterval !== 0) return; // 抽样

  lastVideoTime = video.currentTime;

  const t0 = performance.now();
  try {
    const results = recognizer.recognizeForVideo(video, t0);
    lastDetectMs = performance.now() - t0;
    countDetect();
    handleResults(results);
    adaptDetectInterval();
  } catch (err) {
    reportOnce("识别失败", err);
  }
}

// 推理太慢就降到更低频，太快就提回高频（渲染帧率优先）
function adaptDetectInterval() {
  if (lastDetectMs > 26 && detectInterval < DETECT_INTERVAL_MAX) detectInterval++;
  else if (lastDetectMs < 11 && detectInterval > DETECT_INTERVAL_MIN) detectInterval--;
}

function countDetect() {
  detectCount++;
  const now = performance.now();
  const dt = now - detectWindowStart;
  if (dt >= 1000) {
    detectFps = (detectCount * 1000) / dt;
    detectCount = 0;
    detectWindowStart = now;
  }
}

let errorLoggedOnce = false;
function reportOnce(tag, err) {
  if (errorLoggedOnce) return;
  errorLoggedOnce = true;
  console.error("[Light Chaser] " + tag + "：", err);
}

// ============================================================
//  识别结果 → 光斑
//  results: { landmarks, worldLandmarks, gestures, handedness }
// ============================================================
function handleResults(results) {
  const lm = results && results.landmarks && results.landmarks[0];
  const gesture = results && results.gestures && results.gestures[0] && results.gestures[0][0];

  if (lm && lm.length >= 21) {
    handPresent = true;
    lastHandAt = performance.now();
    lastLandmarks = lm;
    currentGesture = gesture ? gesture.categoryName : "None";
    currentGestureScore = gesture ? gesture.score : 0;

    updateFromLandmarks(lm);
    applyGesture(currentGesture);
  } else {
    handPresent = false;
    currentGesture = "None";
    currentGestureScore = 0;
    gestureCandidate = "";
    gestureCount = 0;
  }
}

// 21 个归一化关键点（0~1）→ 光斑目标值
function updateFromLandmarks(lm) {
  const wrist = lm[0];
  if (!wrist) return;

  // 位置：镜像后映射到画布
  const nx = usingMirror ? 1 - wrist.x : wrist.x;
  targetX = constrain(nx * width, 0, width);
  targetY = constrain(wrist.y * height, 0, height);

  // 远近：手腕 → 中指根 的归一化距离（手掌在画面里越大 = 离镜头越近）
  const dx = lm[9].x - wrist.x;
  const dy = lm[9].y - wrist.y;
  const span = Math.sqrt(dx * dx + dy * dy);

  smoothSpan = smoothSpan === 0 ? span : smoothSpan + (span - smoothSpan) * SPAN_SMOOTH;

  const k = constrain(map(smoothSpan, handFar, handNear, 0, 1), 0, 1);
  const eased = k * k * (3 - 2 * k); // smoothstep，中段更敏感
  targetRadius = lerp(RADIUS_MIN, RADIUS_MAX, eased);

  LightChaser.setLightTarget(targetX, targetY, targetRadius);
}

// 手势 → 开关灯（带防抖）
function applyGesture(name) {
  if (name !== gestureCandidate) {
    gestureCandidate = name;
    gestureCount = 0;
    return;
  }
  gestureCount++;
  if (gestureCount < GESTURE_FRAMES) return;

  if (name === "Closed_Fist") lightOn = false;
  else if (name === "Open_Palm") lightOn = true;
}

// ============================================================
//  draw
// ============================================================
function draw() {
  background(0);

  // 1. 识别（只在有新帧时真正执行）
  maybeRecognize();

  // 2. 鼠标兜底（最近 1.5 秒没有手，且鼠标最近动过）
  applyPointerInput();

  // 3. 缓动跟随
  lightX = lerp(lightX, targetX, EASE_POS);
  lightY = lerp(lightY, targetY, EASE_POS);
  lightRadius = lerp(lightRadius, targetRadius, EASE_RADIUS);
  lightPower = lerp(lightPower, lightOn ? 1 : 0, EASE_POWER);

  // 4. 绘制
  blendMode(ADD);
  drawFragments();
  if (lightPower > 0.01) drawLight(lightPower);
  blendMode(BLEND);
  drawVignette();

  // 5. 预览骨架
  drawPreviewSkeleton();

  // 6. HUD
  updateHUD();
}

function applyPointerInput() {
  if (!started && !mouseFallback) return; // 还没启动时鼠标先不抢，等点击开始
  const now = performance.now();
  if (now - lastMouseMoveAt > MOUSE_TAKEOVER_MS) return; // 鼠标最近没动，不接管
  if (now - lastHandAt < MOUSE_TAKEOVER_MS) return;      // 手上还在，别抢

  targetX = constrain(mouseX, 0, width);
  targetY = constrain(mouseY, 0, height);
}

// ============================================================
//  输入事件
// ============================================================
function mouseMoved() {
  lastMouseMoveAt = performance.now();
}

function mouseDragged() {
  lastMouseMoveAt = performance.now();
}

function mousePressed() {
  lastMouseMoveAt = performance.now();
}

function mouseWheel(event) {
  const dir = event.delta > 0 ? 1 : -1;
  targetRadius = constrain(targetRadius + dir * RADIUS_STEP, RADIUS_MIN, RADIUS_MAX);
  return false;
}

function keyPressed() {
  if (key === " ") {
    lightOn = !lightOn;
    return false;
  }
  if (key === "[") {
    handNear -= 0.01;
    handFar -= 0.01;
    console.log("远近校准:", handFar.toFixed(2), "→", handNear.toFixed(2));
    return false;
  }
  if (key === "]") {
    handNear += 0.01;
    handFar += 0.01;
    console.log("远近校准:", handFar.toFixed(2), "→", handNear.toFixed(2));
    return false;
  }
  if (key === "r" || key === "R") {
    handNear = 0.24;
    handFar = 0.09;
    smoothSpan = 0;
    targetRadius = RADIUS_DEFAULT;
    return false;
  }
  if (key === "m" || key === "M") {
    usingMirror = !usingMirror;
    syncMirrorClass();
    console.log("[Light Chaser] 镜像：", usingMirror ? "开" : "关");
    return false;
  }
}

// ============================================================
//  预览窗关键点骨架
// ============================================================
const HAND_BONES = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

function drawPreviewSkeleton() {
  const overlay = document.getElementById("cam-overlay");
  if (!overlay) return;

  const ctx = overlay.getContext("2d");
  const W = overlay.width;
  const H = overlay.height;
  ctx.clearRect(0, 0, W, H);

  if (!handPresent || !lastLandmarks || !video || !video.videoWidth) return;

  const vw = video.videoWidth;
  const vh = video.videoHeight;

  // 预览是 object-fit: cover，按同样规则把归一化坐标映射到叠加层
  const scale = Math.max(W / vw, H / vh);
  const offX = (W - vw * scale) / 2;
  const offY = (H - vh * scale) / 2;

  const toCanvas = (p) => {
    const px = usingMirror ? 1 - p.x : p.x;
    return { x: offX + px * vw * scale, y: offY + p.y * vh * scale };
  };

  ctx.lineWidth = 2;
  ctx.strokeStyle = "rgba(255, 233, 168, 0.85)";
  ctx.beginPath();
  for (let i = 0; i < HAND_BONES.length; i++) {
    const a = lastLandmarks[HAND_BONES[i][0]];
    const b = lastLandmarks[HAND_BONES[i][1]];
    if (!a || !b) continue;
    const sa = toCanvas(a);
    const sb = toCanvas(b);
    ctx.moveTo(sa.x, sa.y);
    ctx.lineTo(sb.x, sb.y);
  }
  ctx.stroke();

  ctx.fillStyle = "rgba(255, 245, 210, 0.95)";
  for (let i = 0; i < lastLandmarks.length; i++) {
    const p = lastLandmarks[i];
    if (!p) continue;
    const s = toCanvas(p);
    ctx.beginPath();
    ctx.arc(s.x, s.y, 2.2, 0, Math.PI * 2);
    ctx.fill();
  }
}

// ============================================================
//  HUD
// ============================================================
function updateHUD() {
  if (frameCount % 8 !== 0) return;
  if (!hudHandEl) return;

  if (!started) {
    hudHandEl.textContent = "○ 未启动";
    hudHandEl.style.color = "";
    if (hudGestureEl) hudGestureEl.textContent = "手势 —";
  } else {
    hudHandEl.textContent = handPresent ? "● 已检测到手" : "○ 未检测到手";
    hudHandEl.style.color = handPresent ? "#cfe8b0" : "#7d7768";
    if (hudGestureEl) {
      hudGestureEl.textContent = handPresent
        ? "手势 " + prettyGesture(currentGesture)
        : "手势 —";
    }
  }

  if (hudLightEl) {
    hudLightEl.textContent = lightOn ? "● 灯光：开" : "○ 灯光：关";
    hudLightEl.className = lightOn ? "on" : "off";
  }

  if (hudPerfEl) {
    hudPerfEl.textContent =
      Math.round(frameRate()) +
      " FPS · 识别 " +
      Math.round(detectFps) +
      " fps · " +
      Math.round(lastDetectMs) +
      " ms · " +
      delegateUsed +
      " · " +
      runtimeSource;
  }
}

const GESTURE_LABELS = {
  None: "—",
  Closed_Fist: "握拳",
  Open_Palm: "摊掌",
  Pointing_Up: "食指",
  Thumb_Down: "拇指向下",
  Thumb_Up: "拇指向上",
  Victory: "V 字",
  ILoveYou: "摇滚",
};

function prettyGesture(name) {
  return GESTURE_LABELS[name] || name;
}

// ============================================================
//  对外接口（也可给别的模型用）
// ============================================================
const LightChaser = {
  /**
   * 驱动光斑。x / y 为画布像素坐标。
   */
  setLightTarget(x, y, radius, on) {
    if (typeof x === "number" && isFinite(x)) targetX = constrain(x, 0, width);
    if (typeof y === "number" && isFinite(y)) targetY = constrain(y, 0, height);
    if (typeof radius === "number" && isFinite(radius)) {
      targetRadius = constrain(radius, RADIUS_MIN, RADIUS_MAX);
    }
    if (typeof on === "boolean") lightOn = on;
  },

  setLightOn(on) {
    lightOn = !!on;
  },

  toggleLight() {
    lightOn = !lightOn;
  },

  getState() {
    return {
      x: lightX,
      y: lightY,
      radius: lightRadius,
      on: lightOn,
      power: lightPower,
      hand: handPresent,
      gesture: currentGesture,
      gestureScore: currentGestureScore,
    };
  },

  getStatus() {
    return {
      started: started,
      starting: starting,
      modelReady: modelReady,
      delegate: delegateUsed,
      runtime: runtimeSource,
      modelLoadMs: modelLoadMs,
      detectFps: Math.round(detectFps),
      detectMs: Math.round(lastDetectMs),
      error: startError,
    };
  },

  /**
   * 调试用：手动喂 21 个归一化关键点 + 手势名，
   * 不开摄像头也能验证光斑映射（也可给别的模型对接）。
   */
  feedLandmarks(landmarks, gestureName) {
    handleResults({
      landmarks: [landmarks],
      gestures: gestureName ? [[{ categoryName: gestureName, score: 1 }]] : [],
    });
  },

  reset() {
    targetX = width / 2;
    targetY = height / 2;
    targetRadius = RADIUS_DEFAULT;
  },
};

window.LightChaser = LightChaser;

// ============================================================
//  摄像头工具
// ============================================================
async function getUserMediaWithFallback(mode) {
  const attempts = [
    { video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: mode }, audio: false },
    { video: { facingMode: mode }, audio: false },
    { video: { width: { ideal: 640 }, height: { ideal: 480 } }, audio: false },
    { video: true, audio: false },
  ];
  let lastErr = null;
  for (let i = 0; i < attempts.length; i++) {
    try {
      return await navigator.mediaDevices.getUserMedia(attempts[i]);
    } catch (e) {
      lastErr = e;
    }
  }
  throw lastErr || new Error("getUserMedia 全部降级方案均失败");
}

// 给异步步骤加超时，避免授权弹窗 / 网络卡住时界面永远停在"加载中"
function withTimeout(promise, ms, label) {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error(label + " 超时（" + ms + " ms）")), ms);
    promise.then(
      (v) => {
        clearTimeout(timer);
        resolve(v);
      },
      (e) => {
        clearTimeout(timer);
        reject(e);
      }
    );
  });
}

function attachStream(stream) {
  if (currentStream && currentStream !== stream) {
    currentStream.getTracks().forEach((t) => t.stop());
  }
  currentStream = stream;
  if (video) {
    video.srcObject = stream;
    if (video.classList) video.classList.add("visible");
    syncMirrorClass();
    video.play().catch(() => {});
  }
  const overlayCanvas = document.getElementById("cam-overlay");
  if (overlayCanvas) overlayCanvas.classList.add("visible");
}

// 预览窗镜像开关（与光斑映射共用 usingMirror）
function syncMirrorClass() {
  if (video && video.classList) video.classList.toggle("mirror", usingMirror);
}

function waitForVideo(maxMs = 6000) {
  return new Promise((resolve) => {
    const t0 = performance.now();
    const check = () => {
      if ((video && video.readyState >= 2 && video.videoWidth > 0) || performance.now() - t0 > maxMs) {
        resolve();
      } else {
        setTimeout(check, 60);
      }
    };
    check();
  });
}

// ============================================================
//  碎片
// ============================================================
function initFragments() {
  fragments = [];
  for (let i = 0; i < FRAG_COUNT; i++) {
    fragments.push({
      x: random(width),
      y: random(height),
      vx: random(-0.28, 0.28),
      vy: random(-0.28, 0.28),
      size: random(1.2, 4.2),
      baseAlpha: random(140, 255),
      phase: random(TWO_PI),
      tint: random(-1, 1),
    });
  }
}

function drawFragments() {
  noStroke();

  const r = lightRadius;
  const r2 = r * r;
  const t = frameCount * 0.045;
  const on = lightPower;

  for (let i = 0; i < fragments.length; i++) {
    const f = fragments[i];

    f.x += f.vx;
    f.y += f.vy;
    if (f.x < -20) f.x += width + 40;
    if (f.x > width + 20) f.x -= width + 40;
    if (f.y < -20) f.y += height + 40;
    if (f.y > height + 20) f.y -= height + 40;

    const dx = f.x - lightX;
    const dy = f.y - lightY;
    const d2 = dx * dx + dy * dy;

    if (d2 > r2) {
      const a = lerp(10, 32, on);
      fill(96, 94, 86, a);
      circle(f.x, f.y, f.size);
      continue;
    }

    const d = Math.sqrt(d2) / r;
    const falloff = 1 - d;
    const soft = falloff * falloff;

    const twinkle = 0.72 + 0.28 * Math.sin(t + f.phase + d * 3.0);
    const alpha = f.baseAlpha * soft * twinkle * on;
    if (alpha < 1) continue;

    const s = f.size * (1 + soft * 0.8);
    const cr = 255;
    const cg = lerp(232, 250, soft) + f.tint * 4;
    const cb = lerp(186, 234, soft);

    fill(cr, cg, cb, alpha);
    circle(f.x, f.y, s);

    if (s > 3.2 && soft > 0.6) {
      fill(cr, cg, cb, alpha * 0.1);
      circle(f.x, f.y, s * 3.2);
    }
  }
}

function drawLight(power) {
  noStroke();
  const cx = lightX;
  const cy = lightY;
  const r = lightRadius;

  fill(255, 240, 200, 10 * power);
  circle(cx, cy, r * 3.0);

  fill(255, 244, 208, 16 * power);
  circle(cx, cy, r * 2.0);

  fill(255, 248, 220, 22 * power);
  circle(cx, cy, r * 1.35);

  fill(255, 250, 232, 30 * power);
  circle(cx, cy, r * 0.85);

  fill(255, 252, 240, 40 * power);
  circle(cx, cy, r * 0.45);
}

function drawVignette() {
  noFill();
  const big = Math.max(width, height);
  for (let i = 0; i < 3; i++) {
    const rr = big * (0.62 + i * 0.18);
    stroke(0, 22);
    strokeWeight(big * 0.22);
    circle(width / 2, height / 2, rr * 2);
  }
  noStroke();
}

function windowResized() {
  resizeCanvas(windowWidth, windowHeight);
  initFragments();
  lightX = targetX = width / 2;
  lightY = targetY = height / 2;
}
