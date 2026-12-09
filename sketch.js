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

// ------------------------------------------------------------
//  启动页音乐
//  浏览器默认禁止无交互播放：这里先试一次，被挂起就等第一次点击
// ------------------------------------------------------------
function startLobbyMusic() {
  try {
    Music.init();
    Music.setVolume(settings.music);
    Sfx.setVolume(settings.sfx);
    Music.play(currentMood());
    Music.resume();
  } catch (e) {
    /* 忽略 */
  }
  updateAudioHint();
}

function resumeAudio() {
  try {
    Music.init();
    Music.setVolume(settings.music);
    Sfx.setVolume(settings.sfx);
    Music.resume();
    Music.play(currentMood());
  } catch (e) {
    /* 忽略 */
  }
  updateAudioHint();
}

function updateAudioHint() {
  const el = document.getElementById("audioHint");
  if (!el) return;
  const audible = Music.ready() && Music.state() === "running";
  el.style.opacity = audible ? "0" : "1";
}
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

// 第二只手（双手手势要用：分开 / 靠拢 / 合十）
let hand2Present = false;
let hand2X = 0;
let hand2Y = 0;
let handsSpread = 9999;
let currentGesture = "None";
let currentGestureScore = 0;
let gestureCandidate = "";
let gestureCount = 0;
let confirmedGesture = "";

// 自定义 OK 手势（不属于模型自带的 7 类）
const OK_FRAMES = 4;          // 连续几帧判定才生效
const OK_COOLDOWN_MS = 1200;  // 两次切换之间的冷却
let okStreak = 0;
let lastOkAt = 0;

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
const RADIUS_MIN = 80;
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

// ============================================================
//  新玩法 1：指一指 → 留下光痕
// ============================================================
let imprints = [];                 // { x, y, r, born, shape }
const IMPRINT_LIFE = 2800;         // 毫秒，光痕寿命
const IMPRINT_MAX = 90;            // 上限，防止越积越多
const IMPRINT_GAP_MS = 55;         // 最快多少毫秒留一个
const IMPRINT_MIN_DIST = 22;       // 移动超过多少像素才留新的
let lastImprintAt = 0;

// ============================================================
//  新玩法 2：左右横扫 → 换背景底色
// ============================================================
const BG_PALETTE = [
  { name: "墨黑", c: [0, 0, 0] },
  { name: "深紫", c: [26, 14, 44] },
  { name: "藏青", c: [10, 26, 42] },
  { name: "藏蓝", c: [6, 18, 36] },
  { name: "深红", c: [40, 9, 13] },
];
const CLOVER_BG = [9, 34, 20];     // 四叶草彩蛋专用：深绿
let bgIndex = 0;
let bgCurrent = [0, 0, 0];
let bgTarget = [0, 0, 0];

let swipeSamples = [];
let lastSwipeAt = 0;

// ============================================================
//  新玩法 3：比赞 → 随机换个光斑形状
// ============================================================
const SHAPE_LIST = ["circle", "star", "crescent", "hexagon", "clover"];
const SHAPE_LABELS = {
  circle: "圆形",
  star: "星形",
  crescent: "月牙",
  hexagon: "六边形",
  clover: "四叶草",
};
const CLOVER_CHANCE = 0.08;        // 小彩蛋概率
let currentShape = "circle";
let cloverActive = false;
let lastShapeSwitchAt = 0;

// ============================================================
//  HUD 浮动提示
// ============================================================
let toastText = "";
let toastUntil = 0;

// ---- 手势防抖 ----
const GESTURE_FRAMES = 3; // 连续 3 次相同手势才生效

// ---- 鼠标兜底：手消失后，只有近期移动过鼠标才接管 ----
let lastMouseMoveAt = -Infinity;
const MOUSE_TAKEOVER_MS = 1500;

// ---- 碎片系统 ----

// ---- DOM ----
let hudEl, hudHandEl, hudGestureEl, hudLightEl, hudModeEl, hudPerfEl, overlayEl, startBtnEl, statusEl, storyBtnEl, gearBtnEl;

// ============================================================
//  setup
// ============================================================
function setup() {
  createCanvas(windowWidth, windowHeight);
  pixelDensity(1);

  lightX = targetX = width / 2;
  lightY = targetY = height / 2;
  lightRadius = targetRadius = RADIUS_DEFAULT;

  loadSettings();
  loadStoryImages();
  loadMainBackground();
  initObjects(); initSpecials();
  cacheDomElements();
  wireSettingsUI();
  applySettings();

  // 先直接试着放（有些浏览器放行自动播放）；
  // 被拦截的话，再等第一次点击 / 按键恢复
  startLobbyMusic();
  window.addEventListener("pointerdown", resumeAudio, { once: true });
  window.addEventListener("keydown", resumeAudio, { once: true });
  window.addEventListener("touchstart", resumeAudio, { once: true });
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) resumeAudio();
  });

  if (startBtnEl) startBtnEl.addEventListener("click", startCamera);
  if (storyBtnEl) {
    storyBtnEl.addEventListener("click", () => {
      Sfx.play("click");
      openLightStory();
    });
  }
}

function cacheDomElements() {
  hudEl = document.getElementById("hud");
  hudHandEl = document.getElementById("hudHand");
  hudGestureEl = document.getElementById("hudGesture");
  hudLightEl = document.getElementById("hudLight");
  hudModeEl = document.getElementById("hudMode");
  hudPerfEl = document.getElementById("hudPerf");
  overlayEl = document.getElementById("overlay");
  startBtnEl = document.getElementById("startBtn");
  statusEl = document.getElementById("status");
  storyBtnEl = document.getElementById("storyBtn");
  gearBtnEl = document.getElementById("gearBtn");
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

    // 音乐：必须在用户手势之后才能出声，这里正好是点击后的上下文
    try {
      Music.init();
      Music.play(currentMood());
    } catch (e) {
      console.warn("[Light Chaser] 音频初始化失败（可以忽略）：", e);
    }

    console.log(
      `[Light Chaser] 模型就绪：${delegateUsed} delegate，加载 ${modelLoadMs}ms，` +
        `输入 ${video.videoWidth}×${video.videoHeight}`
    );

    // 先讲一段开场，再放人进主界面（自由模式或已通关则跳过）
    if (settings.storyMode && !allStoriesUnlocked()) openStory("intro");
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
    const canned = gesture ? gesture.categoryName : "None";
    currentGesture = canned;
    currentGestureScore = gesture ? gesture.score : 0;

    // 模型自带的 7 类里没有 OK，这里用关键点自己判
    if (isOkSign(lm)) {
      currentGesture = "OK";
      okStreak++;
      if (okStreak >= OK_FRAMES && performance.now() - lastOkAt > OK_COOLDOWN_MS) {
        lastOkAt = performance.now();
        okStreak = 0;
        cycleBackground();
      }
    } else {
      okStreak = 0;
    }

    const lm2 = results.landmarks[1];
    if (lm2 && lm2.length >= 21) {
      hand2Present = true;
      const nx2 = usingMirror ? 1 - lm2[0].x : lm2[0].x;
      hand2X = constrain(nx2 * width, 0, width);
      hand2Y = constrain(lm2[0].y * height, 0, height);
    } else {
      hand2Present = false;
    }

    updateFromLandmarks(lm);
    applyGesture(canned);
  } else {
    handPresent = false;
    hand2Present = false;
    currentGesture = "None";
    currentGestureScore = 0;
    gestureCandidate = "";
    gestureCount = 0;
    confirmedGesture = "";
    swipeSamples.length = 0;
    okStreak = 0;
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

  // 左右快速横扫 → 换背景
  trackSwipe(nx);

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

// 横扫识别（备用）：看最近 380ms 内手腕在横向上的位移
function trackSwipe(nx) {
  // 横扫只用来切主界面背景；在互动空间里它会和"擦沙"打架
  if (scene !== "main") {
    swipeSamples.length = 0;
    return;
  }

  const now = performance.now();
  swipeSamples.push({ x: nx, t: now });
  while (swipeSamples.length > 2 && now - swipeSamples[0].t > 380) swipeSamples.shift();

  if (now - lastSwipeAt < 1100 || swipeSamples.length < 3) return;

  const first = swipeSamples[0];
  const dx = nx - first.x;
  const dt = now - first.t;
  if (dt < 100 || dt > 380) return;
  if (Math.abs(dx) < 0.22) return;

  // 方向要一致，避免来回抖动误触发
  const sign = Math.sign(dx);
  for (let i = 1; i < swipeSamples.length; i++) {
    if ((swipeSamples[i].x - swipeSamples[i - 1].x) * sign < -0.02) return;
  }

  lastSwipeAt = now;
  swipeSamples.length = 0;
  cycleBackground();
}

// 手势 → 开关灯（带防抖）
function applyGesture(name) {
  if (name !== gestureCandidate) {
    gestureCandidate = name;
    gestureCount = 0;
    confirmedGesture = "";
    return;
  }
  gestureCount++;
  if (gestureCount < GESTURE_FRAMES) return;
  if (confirmedGesture === name) return; // 同一个手势按住不重复触发

  confirmedGesture = name;
  onGestureConfirmed(name);
}

// ============================================================
//  自定义手势：OK
//  模型自带的 7 类里没有 OK，用关键点判：
//    ① 拇指尖(4) 与 食指尖(8) 靠得很近（相对手掌尺度）
//    ② 中指 / 无名指 / 小指 至少两根是伸直状态
// ============================================================
function isOkSign(lm) {
  if (!lm || lm.length < 21) return false;

  const palm = Math.hypot(lm[9].x - lm[0].x, lm[9].y - lm[0].y);
  if (palm < 1e-4) return false;

  // ① 拇指尖 ↔ 食指尖
  const dThumbIndex = Math.hypot(lm[4].x - lm[8].x, lm[4].y - lm[8].y);
  if (dThumbIndex > palm * 0.55) return false;

  // ② 中指 / 无名指 / 小指伸直
  const tips = [12, 16, 20];
  const pips = [10, 14, 18];
  let extended = 0;
  for (let i = 0; i < 3; i++) {
    const tip = lm[tips[i]];
    const pip = lm[pips[i]];
    if (!tip || !pip) continue;
    const dTip = Math.hypot(tip.x - lm[0].x, tip.y - lm[0].y);
    const dPip = Math.hypot(pip.x - lm[0].x, pip.y - lm[0].y);
    if (dTip > dPip * 1.12) extended++;
  }
  return extended >= 2;
}

// 手势确认后只触发一次
function onGestureConfirmed(name) {
  if (story) return;

  if (name === "Closed_Fist") {
    lightOn = false;
    toast("握拳 · 熄灯");
  } else if (name === "Open_Palm") {
    lightOn = true;
    toast("摊掌 · 点亮");
  } else if (name === "Thumb_Up") {
    if (lightStoryAvailable()) openLightStory();
    else switchShape(false);
  } else if (name === "Pointing_Up") {
    toast("指一指 · 留下光痕");
  } else if (name === "Victory") {
    if (scene === "main") {
      if (hoveredSpecial) enterSpace(hoveredSpecial);
      else toast("把光斑移到特殊图形上再比耶");
    } else {
      exitSpace();
    }
  }
}

// ============================================================
//  draw
// ============================================================
function draw() {
  // 背景底色（可在深色之间平滑过渡）
  updateBackground();

  // 1. 识别（只在有新帧时真正执行）
  maybeRecognize();

  // 2. 鼠标兜底（最近 1.5 秒没有手，且鼠标最近动过）
  applyPointerInput();

  // 3. 缓动跟随
  lightX = lerp(lightX, targetX, EASE_POS);
  lightY = lerp(lightY, targetY, EASE_POS);
  lightRadius = lerp(lightRadius, targetRadius, EASE_RADIUS);

  // 两只手的间距（双手手势用）
  handsSpread = hand2Present ? Math.hypot(hand2X - lightX, hand2Y - lightY) : 9999;
  lightPower = lerp(lightPower, lightOn ? 1 : 0, EASE_POWER);

  const dt = Math.min(0.05, (deltaTime || 16) / 1000);

  // 4. 场景进出
  if (transition) updateTransition();

  // 音乐被浏览器挂起时，提示还留在画面上
  if (frameCount % 60 === 0) updateAudioHint();

  // 5. 按场景绘制
  if (scene === "main") {
    const t = performance.now() / 1000;
    updateTrail();
    updateSpecials();

    // 最底层：老墙背景（被遮罩压住，只有光斑扫过才看得见）
    drawMainBackground();

    // 然后把整个场景画出来（图形本身是亮的、有颜色的）
    drawObjects();
    drawSpecialShapes(t);

    // 光斑的暖光叠在场景上
    blendMode(ADD);
    if (lightPower > 0.01) drawLight(lightPower);
    blendMode(BLEND);

    // 关键：盖一层"黑幕"，只在光斑处挖一个柔和的洞
    // 没照到的地方就只剩纯背景色，图形藏在黑暗里
    drawMaskOverlay();

    // 光痕画在遮罩之上，所以留在黑暗里也能看见
    blendMode(ADD);
    drawImprints();
    blendMode(BLEND);

    drawSpecialHint(t);
  } else if (scene === "sand") {
    drawSandScene(dt);
    drawVignette();
  } else if (scene === "kaleido") {
    drawKaleidoScene(dt);
    drawVignette();
  } else if (scene === "catch") {
    drawCatchScene(dt);
    drawVignette();
  } else if (scene === "water") {
    drawWaterScene(dt);
    drawVignette();
  } else if (scene === "sound") {
    drawSoundScene(dt);
    drawVignette();
  } else if (scene === "stone") {
    drawStoneScene(dt);
    drawVignette();
  } else if (scene === "cloud") {
    drawCloudScene(dt);
    drawVignette();
  }

  // 空间内的返回提示
  if (scene !== "main" && !transition) {
    push();
    textAlign(CENTER, BOTTOM);
    textSize(12);
    fill(255, 240, 205, 130);
    text("比耶返回", width / 2, height - 18);
    pop();
  }

  // 6. 转场
  drawTransition();

  // 7. 预览骨架
  drawPreviewSkeleton();

  // 8. 故事层盖在最上面
  if (story) {
    drawStory();
    return;
  }

  // 9. HUD + 浮动提示
  updateHUD();
  drawToast();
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
  if (story) advanceStory();
}

function mouseWheel(event) {
  const dir = event.delta > 0 ? 1 : -1;
  targetRadius = constrain(targetRadius + dir * RADIUS_STEP, RADIUS_MIN, RADIUS_MAX);
  return false;
}

function keyPressed() {
  if (story) {
    if (key === " ") advanceStory();
    return false;
  }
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
  // 手动试效果：S 换形状，B 换背景
  if (key === "s" || key === "S") {
    switchShape(true);
    return false;
  }
  if (key === "b" || key === "B") {
    cycleBackground();
    return false;
  }
  if (key === "m" || key === "M") {
    usingMirror = !usingMirror;
    syncMirrorClass();
    console.log("[Light Chaser] 镜像：", usingMirror ? "开" : "关");
    return false;
  }
  // V 静音 / 恢复
  if (key === "v" || key === "V") {
    const muted = Music.toggleMute();
    toast(muted ? "静音" : "声音开");
    return false;
  }
  // G 手动进出场景（调试用，正式就比耶）
  if (key === "g" || key === "G") {
    if (scene === "main") {
      enterSpace(hoveredSpecial || specials[0]);
    } else {
      exitSpace();
    }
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

  if (hudModeEl) {
    const bgName = cloverActive ? "深绿" : BG_PALETTE[bgIndex].name;
    hudModeEl.textContent =
      "场景 " +
      SCENE_LABELS[scene] +
      (scene === "main" ? " · 光斑 " + SHAPE_LABELS[currentShape] + " · 背景 " + bgName : "");
  }

  if (storyBtnEl) {
    storyBtnEl.classList.toggle("visible", lightStoryAvailable());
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
  OK: "OK",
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
      shape: currentShape,
      clover: cloverActive,
      background: BG_PALETTE[bgIndex].name,
      scene: scene,
      imprints: imprints.length,
    };
  },

  // 场景：main / sand / kaleido / catch
  enterSpace(name) {
    if (name === "main") {
      exitSpace();
      return true;
    }
    const sp = specials.find((s) => s.def.space === name);
    if (!sp) return false;
    enterSpace(sp);
    return true;
  },

  exitSpace() {
    exitSpace();
  },

  getScene() {
    return scene;
  },

  // 形状：直接指定（circle / star / crescent / hexagon / clover）
  setShape(name) {
    if (SHAPE_LIST.indexOf(name) < 0) return false;
    currentShape = name;
    cloverActive = name === "clover";
    bgTarget = (cloverActive ? CLOVER_BG : BG_PALETTE[bgIndex].c).slice();
    Music.play(currentMood());
    return true;
  },

  // 随机换一个形状（等价于比赞）
  cycleShape() {
    switchShape(true);
  },

  // 背景：按序号切换（0 墨黑 / 1 深紫 / 2 藏青 / 3 藏蓝 / 4 深红）
  setBackground(index) {
    if (index < 0 || index >= BG_PALETTE.length) return false;
    bgIndex = index;
    if (!cloverActive) bgTarget = BG_PALETTE[bgIndex].c.slice();
    return true;
  },

  cycleBackground,

  getImprints() {
    return imprints.length;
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
  feedLandmarks(landmarks, gestureName, secondHand) {
    const lms = secondHand ? [landmarks, secondHand] : [landmarks];
    handleResults({
      landmarks: lms,
      gestures: gestureName
        ? [[{ categoryName: gestureName, score: 1 }]]
        : [],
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
//  主场景：漂浮的、不规则的多色几何图形
//  被光斑照到会变亮、微微放大
// ============================================================
const OBJ_COUNT = 44;
// 古埃及矿物色：赭金 / 青金石 / 绿松石 / 赤陶 / 橄榄石 / 象牙 / 赭红
const OBJ_COLORS = [
  [206, 168, 104],
  [96, 128, 190],
  [92, 168, 156],
  [186, 104, 78],
  [150, 160, 110],
  [206, 196, 168],
  [168, 92, 96],
];
// 象形文字符号
const GLYPHS = ["ankh", "eye", "feather", "water", "sun", "bird", "djed", "scarab"];
let objects = [];

function initObjects() {
  objects = [];
  const count = settings.perf ? 24 : OBJ_COUNT;
  for (let i = 0; i < count; i++) objects.push(makeObject(true));
}

function makeObject(spread) {
  return {
    x: random(width),
    y: random(height),
    vx: random(-0.42, 0.42),
    vy: random(-0.38, 0.38),
    r: random(13, 34),
    rot: random(TWO_PI),
    spin: random(-0.008, 0.008),
    glyph: GLYPHS[Math.floor(random(GLYPHS.length))],
    color: OBJ_COLORS[Math.floor(random(OBJ_COLORS.length))],
    phase: random(TWO_PI),
    bobPhase: random(TWO_PI),
    bobSpeed: random(0.25, 0.6),
    depth: random(0.55, 1),
  };
}

// ------------------------------------------------------------
//  象形符号线稿：单位半径 1，调用方用 scale(R) 缩放
// ------------------------------------------------------------
function drawGlyph(kind, x, y, R, rot, rgb, alpha) {
  push();
  translate(x, y);
  rotate(rot);
  scale(R);
  stroke(rgb[0], rgb[1], rgb[2], alpha);
  strokeWeight(0.13);
  strokeCap(ROUND);
  noFill();

  if (kind === "ankh") {
    ellipse(0, -0.42, 0.52, 0.66);
    line(0, -0.08, 0, 0.92);
    line(-0.44, 0.14, 0.44, 0.14);
  } else if (kind === "eye") {
    arc(-0.05, 0, 1.0, 0.62, PI * 1.02, PI * 1.98);
    arc(-0.05, 0, 1.0, 0.62, PI * 0.02, PI * 0.98);
    circle(0.06, 0, 0.3);
    line(0.52, 0.02, 0.98, 0.34);
  } else if (kind === "feather") {
    ellipse(0, 0, 0.46, 1.6);
    line(0, -0.72, 0, 0.72);
  } else if (kind === "water") {
    for (let i = -1; i <= 1; i++) {
      beginShape();
      for (let k = 0; k <= 8; k++) {
        vertex(-0.82 + k * 0.2, i * 0.42 + Math.sin(k * 0.85) * 0.11);
      }
      endShape();
    }
  } else if (kind === "sun") {
    circle(0, 0, 0.5);
    for (let i = 0; i < 8; i++) {
      const a = (i / 8) * TWO_PI;
      line(Math.cos(a) * 0.42, Math.sin(a) * 0.42, Math.cos(a) * 0.95, Math.sin(a) * 0.95);
    }
  } else if (kind === "bird") {
    beginShape();
    vertex(-0.8, 0.5);
    vertex(-0.3, -0.1);
    vertex(0.0, -0.52);
    vertex(0.26, -0.3);
    vertex(0.56, -0.44);
    vertex(0.38, 0.06);
    vertex(0.72, 0.54);
    endShape();
  } else if (kind === "djed") {
    line(0, -0.95, 0, 0.95);
    for (let i = 0; i < 4; i++) {
      const yy = -0.58 + i * 0.26;
      line(-0.32, yy, 0.32, yy);
    }
  } else if (kind === "scarab") {
    ellipse(0, 0, 0.7, 1.02);
    line(0, -0.5, 0, 0.5);
    line(-0.33, -0.34, -0.76, -0.12);
    line(0.33, -0.34, 0.76, -0.12);
    line(-0.33, 0.26, -0.76, 0.48);
    line(0.33, 0.26, 0.76, 0.48);
    circle(0, -0.62, 0.26);
  }
  pop();
}

function drawObjects() {
  const r2 = lightRadius * lightRadius;
  const on = lightPower;
  const reveal = lightRadius * 1.9; // 光外的看不见，直接跳过，省性能

  const now = millis() / 1000;

  for (let i = 0; i < objects.length; i++) {
    const o = objects[i];

    // 缓慢的漂浮（正弦摆动叠在匀速漂移上）
    o.x += o.vx + Math.sin(now * o.bobSpeed + o.bobPhase) * 0.16;
    o.y += o.vy + Math.cos(now * o.bobSpeed * 0.8 + o.bobPhase) * 0.14;

    if (o.x < -40) o.x += width + 80;
    if (o.x > width + 40) o.x -= width + 80;
    if (o.y < -40) o.y += height + 80;
    if (o.y > height + 40) o.y -= height + 80;

    const dx = o.x - lightX;
    const dy = o.y - lightY;
    const d2 = dx * dx + dy * dy;
    const d = Math.sqrt(d2);

    // 被光扫到时：慢慢躲开，转得也快一点
    if (d < lightRadius * 0.62) {
      const near = 1 - d / (lightRadius * 0.62);
      const push = near * near * 0.5;
      const ux = d > 0.001 ? dx / d : 0;
      const uy = d > 0.001 ? dy / d : 0;
      o.x += ux * push;
      o.y += uy * push;
      o.rot += o.spin * (1 + near * 2.5);
    } else {
      o.rot += o.spin;
    }

    if (d > reveal) continue;

    const glow = d2 < r2 ? Math.pow(1 - d / lightRadius, 1.6) : 0;
    const baseA = (150 + 105 * glow) * lerp(0.6, 1, on) * (0.6 + o.depth * 0.4);
    if (baseA < 1) continue;

    // 被照到时颜色往暖白靠一点
    const cr = lerp(o.color[0], 255, glow * 0.5);
    const cg = lerp(o.color[1], 244, glow * 0.5);
    const cb = lerp(o.color[2], 214, glow * 0.5);

    drawGlyph(o.glyph, o.x, o.y, o.r * (1 + glow * 0.2), o.rot, [cr, cg, cb], baseA);

    // 被点亮时外面再套一层淡淡的同样符号
    if (glow > 0.4) {
      drawGlyph(
        o.glyph, o.x, o.y, o.r * (1.55 + glow * 0.35), o.rot,
        [cr, cg, cb], baseA * 0.18
      );
    }
  }
}

// ============================================================
//  三个特殊图形：光斑照到 + 比耶 → 进入对应的互动空间
// ============================================================
const SPECIAL_DEFS = [
  {
    key: "sand", title: "流沙", space: "sand", kind: "vortex",
    color: [214, 172, 96], bg: [26, 20, 14],
  },
  {
    key: "kaleido", title: "万花筒", space: "kaleido", kind: "sun",
    color: [92, 122, 196], bg: [10, 16, 38],
  },
  {
    key: "catch", title: "抓光点", space: "catch", kind: "jackal",
    color: [92, 168, 128], bg: [9, 24, 18],
  },
  {
    key: "water", title: "水之国", space: "water", kind: "drop",
    color: [92, 150, 200], bg: [7, 17, 27],
  },
  {
    key: "sound", title: "音之国", space: "sound", kind: "note",
    color: [198, 156, 96], bg: [26, 19, 12],
  },
  {
    key: "stone", title: "石之国", space: "stone", kind: "pentagon",
    color: [156, 138, 122], bg: [23, 21, 19],
  },
  {
    key: "cloud", title: "云之国", space: "cloud", kind: "cloud",
    color: [176, 190, 212], bg: [17, 20, 27],
  },
];

let specials = [];
let hoveredSpecial = null;
let lastHoverKey = "";

function initSpecials() {
  const n = SPECIAL_DEFS.length;
  const topCount = Math.ceil(n / 2);
  specials = SPECIAL_DEFS.map((def, i) => {
    const top = i < topCount;
    const rowCount = top ? topCount : n - topCount;
    const col = top ? i : i - topCount;
    const fx = (col + 0.5) / rowCount;
    return {
      def,
      x: width * (0.1 + fx * 0.8),
      y: height * (top ? 0.26 : 0.72),
    vx: random(-0.12, 0.12),
    vy: random(-0.08, 0.08),
      r: 70,
      rot: random(TWO_PI),
      spin: random(-0.002, 0.002),
      phase: random(TWO_PI),
    };
  });
}

function updateSpecials() {
  hoveredSpecial = null;

  for (let i = 0; i < specials.length; i++) {
    const sp = specials[i];
    sp.x += sp.vx;
    sp.y += sp.vy;
    sp.rot += sp.spin;

    if (sp.x < sp.r * 1.6 || sp.x > width - sp.r * 1.6) sp.vx *= -1;
    if (sp.y < sp.r * 1.6 || sp.y > height - sp.r * 1.6) sp.vy *= -1;

    // 灯没开 / 还没照亮时不算"照到"
    if (lightPower < 0.15) continue;

    const d = Math.hypot(sp.x - lightX, sp.y - lightY);
    if (d < lightRadius * 0.75 + sp.r) hoveredSpecial = sp;
  }

  if (hoveredSpecial) {
    if (hoveredSpecial.def.key !== lastHoverKey) {
      lastHoverKey = hoveredSpecial.def.key;
      emitSparkles(
        hoveredSpecial.x,
        hoveredSpecial.y + hoveredSpecial.r * 2.1,
        34,
        hoveredSpecial.def.color,
        14
      );

    }
  } else {
    lastHoverKey = "";
  }
}

// ------------------------------------------------------------
//  三个特殊图形的本体
// ------------------------------------------------------------
function drawVortex(R, col, t, a) {
  // 金色漩涡：三条螺旋 + 中心亮核
  push();
  rotate(t * 0.6);
  noFill();
  stroke(col[0], col[1], col[2], 205 * a);
  strokeWeight(2.2);
  for (let arm = 0; arm < 3; arm++) {
    beginShape();
    for (let s = 0; s <= 26; s++) {
      const ang = s * 0.22;
      const rr = R * 0.12 + ang * R * 0.14;
      vertex(Math.cos(ang + arm * 2.09) * rr, Math.sin(ang + arm * 2.09) * rr);
    }
    endShape();
  }
  noStroke();
  fill(col[0], col[1], col[2], 225 * a);
  circle(0, 0, R * 0.22);
  fill(255, 240, 200, 130 * a);
  circle(0, 0, R * 0.1);
  pop();
}

function drawSunDisc(R, col, t, a) {
  // 太阳纹：中心圆盘 + 十六道光芒
  push();
  rotate(t * 0.12);
  noStroke();
  fill(col[0], col[1], col[2], 40 * a);
  circle(0, 0, R * 1.3);
  fill(col[0], col[1], col[2], 80 * a);
  circle(0, 0, R * 0.62);

  fill(col[0], col[1], col[2], 185 * a);
  for (let i = 0; i < 16; i++) {
    push();
    rotate((i / 16) * TWO_PI);
    triangle(R * 0.5, -R * 0.055, R * 0.5, R * 0.055, R * 1.1, 0);
    pop();
  }

  fill(255, 238, 196, 210 * a);
  circle(0, 0, R * 0.3);
  pop();
}

// 狼头侧脸剪影（朝左）：吻、额、竖耳、后颈，一块完整轮廓
const WOLF_HEAD = [
  [-1.20, 0.02],  // 鼻梁
  [-0.55, -0.10], // 吻上缘 / 额段
  [-0.30, -0.26], // 眉骨
  [-0.10, -0.44], // 额
  [0.00, -0.46],  // 耳前根
  [0.14, -1.18],  // 耳尖
  [0.40, -0.46],  // 耳后根
  [0.58, -0.20],  // 后脑
  [0.52, 0.30],   // 面颊后缘
  [0.46, 0.98],   // 颈底后
  [0.02, 0.98],   // 颈底前
  [-0.14, 0.40],  // 喉
  [-0.34, 0.26],  // 下颌
  [-1.14, 0.20],  // 吻下缘
];

function wolfPath(R) {
  beginShape();
  for (let i = 0; i < WOLF_HEAD.length; i++) {
    vertex(WOLF_HEAD[i][0] * R, WOLF_HEAD[i][1] * R);
  }
  endShape(CLOSE);
}

function drawJackalHead(R, col, t, a) {
  // 兽首：朝左的狼头侧影
  push();
  rotate(sin(t * 0.35) * 0.05);

  // 后面那只耳朵（先画，露出一点点）
  fill(col[0] * 0.85, col[1] * 0.85, col[2] * 0.85, 120 * a);
  noStroke();
  beginShape();
  vertex(R * 0.44, -0.34);
  vertex(R * 0.62, -0.92);
  vertex(R * 0.70, -0.22);
  endShape(CLOSE);

  // 整体剪影（填充 + 描边一次画完）
  fill(col[0], col[1], col[2], 138 * a);
  stroke(col[0], col[1], col[2], 225 * a);
  strokeWeight(2.4);
  wolfPath(R);

  // 耳内阴影
  noStroke();
  fill(col[0] * 0.55, col[1] * 0.55, col[2] * 0.55, 150 * a);
  beginShape();
  vertex(R * 0.02, -0.55);
  vertex(R * 0.13, -1.02);
  vertex(R * 0.30, -0.52);
  endShape(CLOSE);

  // 后颈的毛
  fill(col[0], col[1], col[2], 138 * a);
  noStroke();
  beginShape();
  vertex(R * 0.56, 0.02);
  vertex(R * 0.74, 0.16);
  vertex(R * 0.54, 0.30);
  endShape(CLOSE);
  beginShape();
  vertex(R * 0.52, 0.42);
  vertex(R * 0.70, 0.58);
  vertex(R * 0.50, 0.68);
  endShape(CLOSE);

  // 下颌线
  stroke(col[0] * 0.6, col[1] * 0.6, col[2] * 0.6, 160 * a);
  strokeWeight(1.4);
  line(R * -0.34, R * 0.26, R * -0.02, R * 0.55);
  noStroke();

  // 眼睛：一小道琥珀色的光
  fill(255, 224, 158, 230 * a);
  ellipse(-R * 0.28, -R * 0.16, R * 0.16, R * 0.09);
  fill(120, 70, 30, 220 * a);
  circle(-R * 0.28, -R * 0.16, R * 0.05);

  // 鼻尖
  fill(col[0] * 0.5, col[1] * 0.5, col[2] * 0.5, 220 * a);
  circle(-R * 1.15, R * 0.10, R * 0.09);
  pop();
}

function drawSpecial(sp, hover, t) {
  const def = sp.def;
  const col = def.color;
  const pulse = 1 + Math.sin(t * 1.2 + sp.phase) * 0.035;
  const R = sp.r * pulse;

  // 外圈柔光
  noStroke();
  for (let i = 0; i < 3; i++) {
    fill(col[0], col[1], col[2], (hover ? 10 : 7) * (1 + i * 0.35));
    circle(sp.x, sp.y, R * (2.4 - i * 0.5));
  }

  // 环绕的光粒子
  const count = 16;
  for (let i = 0; i < count; i++) {
    const a = t * 0.5 + (i / count) * TWO_PI;
    const rr = R * (1.42 + Math.sin(t * 0.9 + i) * 0.09);
    fill(col[0], col[1], col[2], hover ? 210 : 130);
    circle(sp.x + Math.cos(a) * rr, sp.y + Math.sin(a) * rr * 0.92, hover ? 3.4 : 2.2);
  }

  const a = hover ? 1 : 0.74;
  push();
  translate(sp.x, sp.y);
  if (def.kind === "vortex") drawVortex(R, col, t + sp.phase, a);
  else if (def.kind === "sun") drawSunDisc(R, col, t + sp.phase, a);
  else if (def.kind === "jackal") drawJackalHead(R, col, t + sp.phase, a);
  else if (def.kind === "drop") drawDrop(R, col, t + sp.phase, a);
  else if (def.kind === "note") drawNote(R, col, t + sp.phase, a);
  else if (def.kind === "pentagon") drawPentagon(R, col, t + sp.phase, a);
  else drawCloudScroll(R, col, t + sp.phase, a);
  pop();
}

// 水滴
function drawDrop(R, col, t, a) {
  push();
  noStroke();
  fill(col[0], col[1], col[2], 130 * a);
  beginShape();
  vertex(0, -1.15 * R);
  bezierVertex(0.6 * R, -0.5 * R, 0.8 * R, 0.15 * R, 0.52 * R, 0.55 * R);
  bezierVertex(0.24 * R, 0.95 * R, -0.24 * R, 0.95 * R, -0.52 * R, 0.55 * R);
  bezierVertex(-0.8 * R, 0.15 * R, -0.6 * R, -0.5 * R, 0, -1.15 * R);
  endShape(CLOSE);

  stroke(col[0], col[1], col[2], 215 * a);
  strokeWeight(2.2);
  noFill();
  beginShape();
  vertex(0, -1.15 * R);
  bezierVertex(0.6 * R, -0.5 * R, 0.8 * R, 0.15 * R, 0.52 * R, 0.55 * R);
  bezierVertex(0.24 * R, 0.95 * R, -0.24 * R, 0.95 * R, -0.52 * R, 0.55 * R);
  bezierVertex(-0.8 * R, 0.15 * R, -0.6 * R, -0.5 * R, 0, -1.15 * R);
  endShape(CLOSE);

  // 高光
  noStroke();
  fill(230, 245, 255, 90 * a);
  ellipse(-0.18 * R, 0.28 * R, 0.22 * R, 0.34 * R);

  // 水面涟漪
  noFill();
  stroke(col[0], col[1], col[2], (70 + 40 * Math.sin(t * 1.6)) * a);
  strokeWeight(1.6);
  ellipse(0, 1.05 * R, R * 1.5, R * 0.4);
  ellipse(0, 1.05 * R, R * 2.1, R * 0.55);
  pop();
}

// 音符
function drawNote(R, col, t, a) {
  push();
  rotate(Math.sin(t * 0.3) * 0.08);

  fill(col[0], col[1], col[2], 150 * a);
  stroke(col[0], col[1], col[2], 220 * a);
  strokeWeight(2.2);

  // 符头
  push();
  translate(-R * 0.28, R * 0.62);
  rotate(-0.35);
  ellipse(0, 0, R * 0.9, R * 0.66);
  pop();

  // 符干
  line(R * 0.12, R * 0.5, R * 0.12, -R * 0.95);

  // 符尾
  noFill();
  beginShape();
  vertex(R * 0.12, -R * 0.95);
  bezierVertex(R * 0.75, -R * 0.7, R * 0.72, -R * 0.1, R * 0.3, R * 0.05);
  endShape();

  // 小小的声波
  noFill();
  stroke(col[0], col[1], col[2], (55 + 35 * Math.sin(t * 2)) * a);
  strokeWeight(1.5);
  arc(R * 0.35, R * 0.2, R * 1.5, R * 1.5, -0.6, 0.6);
  arc(R * 0.35, R * 0.2, R * 2.0, R * 2.0, -0.5, 0.5);
  pop();
}

// 五边形（石）
function drawPentagon(R, col, t, a) {
  push();
  rotate(Math.sin(t * 0.22) * 0.12);
  noStroke();
  fill(col[0], col[1], col[2], 95 * a);
  beginShape();
  for (let i = 0; i < 5; i++) {
    const ang = -HALF_PI + (i / 5) * TWO_PI;
    vertex(Math.cos(ang) * R * 0.95, Math.sin(ang) * R * 0.95);
  }
  endShape(CLOSE);

  stroke(col[0], col[1], col[2], 225 * a);
  strokeWeight(2.2);
  noFill();
  beginShape();
  for (let i = 0; i < 5; i++) {
    const ang = -HALF_PI + (i / 5) * TWO_PI;
    vertex(Math.cos(ang) * R * 0.95, Math.sin(ang) * R * 0.95);
  }
  endShape(CLOSE);

  // 内层小五边形
  stroke(col[0], col[1], col[2], 120 * a);
  strokeWeight(1.4);
  beginShape();
  for (let i = 0; i < 5; i++) {
    const ang = -HALF_PI + (i / 5) * TWO_PI;
    vertex(Math.cos(ang) * R * 0.5, Math.sin(ang) * R * 0.5);
  }
  endShape(CLOSE);

  // 顶点上的小石粒
  noStroke();
  fill(col[0] + 30, col[1] + 26, col[2] + 22, 200 * a);
  for (let i = 0; i < 5; i++) {
    const ang = -HALF_PI + (i / 5) * TWO_PI;
    circle(Math.cos(ang) * R * 0.95, Math.sin(ang) * R * 0.95, 5);
  }
  pop();
}

// 卷云纹
function drawCloudScroll(R, col, t, a) {
  push();
  rotate(t * 0.12);
  noFill();
  stroke(col[0], col[1], col[2], 185 * a);
  strokeWeight(2.2);
  beginShape();
  for (let ang = 0; ang < TWO_PI * 2.1; ang += 0.12) {
    const rr = R * (0.1 + ang * 0.115);
    vertex(Math.cos(ang) * rr, Math.sin(ang) * rr * 0.86);
  }
  endShape();

  // 中心的云气
  noStroke();
  fill(col[0], col[1], col[2], 60 * a);
  circle(0, 0, R * 0.5);
  fill(255, 255, 255, 40 * a);
  circle(-R * 0.08, -R * 0.06, R * 0.22);
  pop();
}

// 转场用：把特殊图形放大成剪影
function drawSpecialSilhouette(sp, R, alpha) {
  const def = sp.def;
  push();
  translate(sp.x, sp.y);
  noStroke();
  fill(def.bg[0], def.bg[1], def.bg[2], alpha);
  if (def.kind === "jackal") {
    wolfPath(R);
  } else {
    circle(0, 0, R * 2);
  }
  pop();
}

function drawSpecialShapes(t) {
  for (let i = 0; i < specials.length; i++) {
    drawSpecial(specials[i], specials[i] === hoveredSpecial, t);
  }
}

// 悬停提示（画在 ADD 混合之外，保证文字颜色正常）
function drawSpecialHint(t) {
  if (!hoveredSpecial) return;
  push();
  noStroke();
  textAlign(CENTER, CENTER);
  textSize(12);
  fill(255, 236, 190, 190 + 40 * Math.sin(t * 4));
  text("比耶进入", hoveredSpecial.x, hoveredSpecial.y + hoveredSpecial.r * 2.1);
  pop();
}


// ============================================================
//  场景管理：主界面 ⇄ 三个互动空间
// ============================================================
const SCENE_LABELS = {
  main: "主界面", sand: "流沙", kaleido: "万花筒", catch: "抓光点",
  water: "水之国", sound: "音之国", stone: "石之国", cloud: "云之国",
};

let scene = "main";
let transition = null;

function currentMood() {
  if (scene !== "main") return scene;
  if (!started) return "lobby";
  return cloverActive ? "clover" : "main";
}

function enterSpace(sp) {
  if (transition || scene !== "main" || !sp) return;
  transition = { dir: "in", sp, t0: performance.now(), dur: 950 };
  Music.play(sp.def.space);
}

function exitSpace() {
  if (transition || scene === "main") return;
  transition = {
    dir: "out",
    bg: bgTarget.slice(),
    t0: performance.now(),
    dur: 650,
  };
}

function updateTransition() {
  const tr = transition;
  const t = (performance.now() - tr.t0) / tr.dur;
  if (t < 1) return;

  if (tr.dir === "in") {
    scene = tr.sp.def.space;
    bgTarget = tr.sp.def.bg.slice();
    initSceneState(scene);
    Music.play(scene);
  } else {
    scene = "main";
    bgTarget = (cloverActive ? CLOVER_BG : BG_PALETTE[bgIndex].c).slice();
    Music.play(currentMood());
  }
  transition = null;
}

function initSceneState(name) {
  if (name === "sand") initSand();
  else if (name === "kaleido") initKaleido();
  else if (name === "catch") initCatchGame();
  else if (name === "water") initWater();
  else if (name === "sound") initSound();
  else if (name === "stone") initStone();
  else if (name === "cloud") initCloud();
}

function drawTransition() {
  if (!transition) return;
  const tr = transition;
  const t = constrain((performance.now() - tr.t0) / tr.dur, 0, 1);
  const e = t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;

  if (tr.dir === "in") {
    // 特殊图形放大，直到把整个画面盖住
    const sp = tr.sp;
    const R = sp.r * lerp(1, 26, e);
    drawSpecialSilhouette(sp, R, 255);
  } else {
    // 退出：整屏淡出回主界面
    noStroke();
    fill(tr.bg[0], tr.bg[1], tr.bg[2], 255 * (1 - e));
    rect(0, 0, width, height);
  }
}

// ------------------------------------------------------------
// ------------------------------------------------------------
//  空间一：流沙 —— 一层细沙盖在壁画上，用手左右抹开才看得清
// ------------------------------------------------------------
let sandLayer = null;      // 沙子图层（可以擦除）
let sandMural = null;      // 压在下层的壁画
let sandGrid = null;       // 记录哪些格子已经被抹开
let sandGridCols = 0;
let sandGridRows = 0;
let sandProgress = 0;
let sandLastWipeX = null;
let sandLastWipeY = null;

function paintSandTexture(g) {
  g.noStroke();
  g.background(184, 144, 94);

  // 大尺度的明暗，沙丘的起伏感
  for (let i = 0; i < 1400; i++) {
    const t = random(1);
    g.fill(lerp(150, 214, t), lerp(114, 174, t), lerp(66, 118, t), random(8, 22));
    g.ellipse(random(width), random(height), random(60, 220), random(30, 120));
  }

  // 被风堆出来的沙垄
  g.noFill();
  for (let i = 0; i < 120; i++) {
    const y0 = random(height);
    const amp = random(6, 20);
    const freq = random(0.004, 0.012);
    const light = random(1) > 0.5;
    g.stroke(light ? 226 : 128, light ? 184 : 92, light ? 128 : 54, random(18, 42));
    g.strokeWeight(random(1.5, 4));
    g.beginShape();
    for (let x = -20; x <= width + 20; x += 18) {
      g.vertex(x, y0 + Math.sin(x * freq + i * 0.7) * amp + Math.sin(x * 0.05 + i) * 1.5);
    }
    g.endShape();
  }

  // 沙团：一小片一小片的颗粒聚在一起
  for (let i = 0; i < 2600; i++) {
    const cx = random(width);
    const cy = random(height);
    const n = Math.floor(random(6, 26));
    const bright = random(1) > 0.45;
    for (let k = 0; k < n; k++) {
      const t = random(1);
      g.fill(
        bright ? lerp(210, 246, t) : lerp(122, 168, t),
        bright ? lerp(168, 208, t) : lerp(92, 132, t),
        bright ? lerp(110, 152, t) : lerp(52, 92, t),
        random(70, 170)
      );
      g.circle(
        cx + random(-12, 12),
        cy + random(-8, 8),
        random(0.8, 2.4)
      );
    }
  }

  // 零散的粗颗粒
  for (let i = 0; i < 1800; i++) {
    const t = random(1);
    g.fill(lerp(96, 236, t), lerp(74, 196, t), lerp(44, 140, t), random(90, 220));
    g.circle(random(width), random(height), random(1.6, 3.2));
  }

  // 极细的沙尘，整体提一点空气感
  for (let i = 0; i < 9000; i++) {
    g.fill(240, 206, 156, random(10, 40));
    g.circle(random(width), random(height), random(0.6, 1.2));
  }
}
function initSand() {
  resetSandStrokes();
  sandProgress = 0;
  sandLastWipeX = null;
  sandLastWipeY = null;

  sandLayer = createGraphics(width, height);
  paintSandTexture(sandLayer);

  sandGridCols = 44;
  sandGridRows = 26;
  sandGrid = new Uint8Array(sandGridCols * sandGridRows);

  sandMural = storyImages.sand || null;
}

function markSandCell(x, y, r) {
  const cx = Math.floor((x / width) * sandGridCols);
  const cy = Math.floor((y / height) * sandGridRows);
  const spanX = Math.ceil((r / width) * sandGridCols);
  const spanY = Math.ceil((r / height) * sandGridRows);
  for (let gy = cy - spanY; gy <= cy + spanY; gy++) {
    for (let gx = cx - spanX; gx <= cx + spanX; gx++) {
      if (gx < 0 || gy < 0 || gx >= sandGridCols || gy >= sandGridRows) continue;
      const px = ((gx + 0.5) / sandGridCols) * width;
      const py = ((gy + 0.5) / sandGridRows) * height;
      if (Math.hypot(px - x, py - y) < r) sandGrid[gy * sandGridCols + gx] = 1;
    }
  }
}

function wipeSandAt(x, y, r) {
  const ctx = sandLayer.drawingContext;
  ctx.save();
  ctx.globalCompositeOperation = "destination-out";
  const g = ctx.createRadialGradient(x, y, r * 0.2, x, y, r);
  g.addColorStop(0, "rgba(0,0,0,1)");
  g.addColorStop(0.55, "rgba(0,0,0,0.92)");
  g.addColorStop(0.82, "rgba(0,0,0,0.45)");
  g.addColorStop(1, "rgba(0,0,0,0)");
  ctx.fillStyle = g;
  ctx.beginPath();
  ctx.arc(x, y, r, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();

  markSandCell(x, y, r * 0.9);
}

function updateSandReveal() {
  if (!sandLayer) return;

  if (sandLastWipeX === null) {
    sandLastWipeX = lightX;
    sandLastWipeY = lightY;
    return;
  }

  const dx = lightX - sandLastWipeX;
  const dy = lightY - sandLastWipeY;
  const moved = Math.hypot(dx, dy);

  // 手在动才抹沙；停下时不动
  if (handPresent && moved > 1.6) {
    const r = 66 + lightRadius * 0.12;
    const steps = Math.max(1, Math.ceil(moved / (r * 0.45)));
    for (let i = 1; i <= steps; i++) {
      const t = i / steps;
      wipeSandAt(
        sandLastWipeX + dx * t,
        sandLastWipeY + dy * t,
        r
      );
    }
    sandLastWipeX = lightX;
    sandLastWipeY = lightY;

    if (moved > 6) Sfx.play("stroke");
  } else if (!handPresent) {
    sandLastWipeX = lightX;
    sandLastWipeY = lightY;
  }

  let cleared = 0;
  for (let i = 0; i < sandGrid.length; i++) if (sandGrid[i]) cleared++;
  sandProgress = cleared / sandGrid.length;

  if (sandProgress >= 0.4 && !unlocked.sand && !story) {
    openStory("sand", () => {
      unlocked.sand = true;
      saveProgress();
      checkAllUnlocked();
    });
  }
}

function drawSandScene(dt) {
  updateSandReveal();

  // 底下是壁画
  if (sandMural) {
    const s = Math.max(width / sandMural.width, height / sandMural.height);
    image(
      sandMural,
      (width - sandMural.width * s) / 2,
      (height - sandMural.height * s) / 2,
      sandMural.width * s,
      sandMural.height * s
    );
  } else {
    background(28, 22, 14);
  }

  // 壁画压一点暖暗，跟沙面更贴
  noStroke();
  fill(52, 36, 18, 28);
  rect(0, 0, width, height);

  // 上面盖一层沙
  if (sandLayer) image(sandLayer, 0, 0);

  // 手的位置加一点暖光，方便看清抹到哪儿
  noStroke();
  for (let i = 3; i >= 1; i--) {
    fill(236, 202, 146, 6 * i);
    circle(lightX, lightY, 58 * i);
  }

  drawRealmProgress(sandProgress, "抹开沙子（到 40% 即可）", [214, 178, 116]);
  drawRealmHint("左右抹开覆盖的沙子 · 露出下面的壁画");
}
//  空间二：万花筒 —— 手的轨迹被镜像成 10 个花瓣
// ------------------------------------------------------------
let kaleidoTrail = [];
let kaleidoRot = 0;

function initKaleido() {
  kaleidoTrail = [];
  kaleidoRot = 0;
  kaleidoEnterAt = performance.now();
}

function drawKaleidoScene(dt) {
  const cx = width / 2;
  const cy = height / 2;
  const now = performance.now();
  kaleidoRot += dt * 0.12;

  const last = kaleidoTrail[kaleidoTrail.length - 1];
  if (!last || Math.hypot(lightX - last.x, lightY - last.y) > 4) {
    kaleidoTrail.push({ x: lightX, y: lightY, t: now });
    if (kaleidoTrail.length > 80) kaleidoTrail.shift();
  }
  while (kaleidoTrail.length && now - kaleidoTrail[0].t > 5000) kaleidoTrail.shift();

  const pal = [
    [92, 122, 196],
    [140, 168, 220],
    [206, 170, 104],
    [76, 106, 170],
    [188, 154, 96],
  ];
  const SECT = 10;

  push();
  translate(cx, cy);
  blendMode(ADD);

  for (let s = 0; s < SECT; s++) {
    push();
    rotate(kaleidoRot + (s / SECT) * TWO_PI);
    if (s % 2 === 1) scale(1, -1);

    const col = pal[s % pal.length];
    for (let i = 1; i < kaleidoTrail.length; i++) {
      const a0 = kaleidoTrail[i - 1];
      const a1 = kaleidoTrail[i];
      const age = (now - a1.t) / 5000;
      stroke(col[0], col[1], col[2], 95 * (1 - age));
      strokeWeight(2.2);
      line(a0.x - cx, a0.y - cy, a1.x - cx, a1.y - cy);
    }
    pop();
  }

  // 中心的放射花
  const t = now / 1000;
  for (let ring = 1; ring <= 3; ring++) {
    const rr = 42 + ring * 56 + Math.sin(t * 0.8 + ring) * 10;
    for (let s = 0; s < 12; s++) {
      const a = kaleidoRot * (ring % 2 ? 1 : -1) + (s / 12) * TWO_PI;
      const col = pal[(s + ring) % pal.length];
      stroke(col[0], col[1], col[2], 55);
      strokeWeight(1.3);
      line(
        Math.cos(a) * rr * 0.72, Math.sin(a) * rr * 0.72,
        Math.cos(a) * rr, Math.sin(a) * rr
      );
    }
  }

  blendMode(BLEND);
  pop();

  for (let i = 3; i >= 1; i--) {
    fill(120, 158, 214, 7 * i);
    circle(lightX, lightY, 52 * i);
  }
}

// ------------------------------------------------------------
//  空间三：抓光点 —— 手停上去 180ms 就算抓住
// ------------------------------------------------------------
let targets = [];
let catchScore = 0;
let catchBursts = [];
let catchHeld = null;

function initCatchGame() {
  targets = [];
  catchBursts = [];
  catchHeld = null;
  catchScore = 0;
  spawnTarget();
  spawnTarget();
}

function spawnTarget() {
  let x = width / 2;
  let y = height / 2;
  for (let k = 0; k < 30; k++) {
    x = random(width * 0.12, width * 0.88);
    y = random(height * 0.16, height * 0.84);
    let ok = true;
    for (let i = 0; i < targets.length; i++) {
      if (Math.hypot(targets[i].x - x, targets[i].y - y) < 170) ok = false;
    }
    if (ok) break;
  }
  targets.push({ x, y, r: random(34, 46), born: performance.now(), phase: random(TWO_PI) });
}

function drawCatchScene(dt) {
  const now = performance.now();

  for (let i = targets.length - 1; i >= 0; i--) {
    const t = targets[i];
    const d = Math.hypot(t.x - lightX, t.y - lightY);
    if (d < t.r + 30) {
      if (!catchHeld || catchHeld.target !== t) {
        catchHeld = { target: t, since: now };
      } else if (now - catchHeld.since > 180) {
        catchBursts.push({ x: t.x, y: t.y, r: t.r, born: now });
        targets.splice(i, 1);
        catchScore++;
        catchHeld = null;
        spawnTarget();
        Sfx.play("catch");

        if (catchScore >= CATCH_STORY_SCORE && !unlocked.forest && !story) {
          openStory("forest", () => {
            unlocked.forest = true;
            saveProgress();
            checkAllUnlocked();
          });
        }
      }
    }
  }

  noStroke();
  for (let i = 0; i < targets.length; i++) {
    const t = targets[i];
    const pulse = 0.5 + 0.5 * Math.sin(now / 320 + t.phase);
    const near = Math.hypot(t.x - lightX, t.y - lightY) < t.r + 30;

    for (let k = 3; k >= 1; k--) {
      fill(168, 214, 186, (near ? 22 : 12) * k * (0.6 + pulse * 0.6));
      circle(t.x, t.y, t.r * (k + 1) * 0.9);
    }
    noFill();
    // 外圈一道细金环，像镶了金的护符
    stroke(206, 170, 104, near ? 190 : 110);
    strokeWeight(1);
    circle(t.x, t.y, t.r * (1.7 + pulse * 0.1));
    stroke(196, 236, 208, near ? 230 : 150);
    strokeWeight(1.6 + pulse);
    circle(t.x, t.y, t.r * (1.35 + pulse * 0.12));
    noStroke();
    fill(228, 248, 232, near ? 255 : 200);
    circle(t.x, t.y, t.r * (0.34 + pulse * 0.1));
  }

  for (let i = catchBursts.length - 1; i >= 0; i--) {
    const b = catchBursts[i];
    const k = (now - b.born) / 650;
    if (k >= 1) {
      catchBursts.splice(i, 1);
      continue;
    }
    noFill();
    stroke(200, 240, 214, 210 * (1 - k));
    strokeWeight(2);
    circle(b.x, b.y, b.r * 2 * (1 + k * 2.4));
    noStroke();
  }

  for (let k = 3; k >= 1; k--) {
    fill(150, 208, 176, 7 * k);
    circle(lightX, lightY, 48 * k);
  }

  push();
  textAlign(CENTER, TOP);
  textSize(15);
  fill(222, 246, 228, 215);
  text("抓住 " + catchScore, width / 2, 24);
  pop();
}

// ============================================================
//  设置（存在 localStorage 里）
// ============================================================
const SETTINGS_KEY = "lightchaser-settings-v1";
const PROGRESS_KEY = "lightchaser-progress-v1";

const settings = {
  music: 0.7,
  sfx: 0.7,
  storyMode: true,
  mirror: true,
  preview: true,
  hud: true,
  perf: false,
};

function loadSettings() {
  try {
    const raw = JSON.parse(localStorage.getItem(SETTINGS_KEY) || "{}");
    Object.keys(settings).forEach((k) => {
      if (typeof raw[k] === typeof settings[k]) settings[k] = raw[k];
    });
  } catch (e) {
    /* 忽略损坏的存档 */
  }
  try {
    const p = JSON.parse(localStorage.getItem(PROGRESS_KEY) || "{}");
    unlocked.sand = !!p.sand;
    unlocked.light = !!p.light;
    unlocked.forest = !!p.forest;
    unlocked.water = !!p.water;
    unlocked.sound = !!p.sound;
    unlocked.stone = !!p.stone;
    unlocked.cloud = !!p.cloud;
    // 旧存档里如果记着"已看完结局"，但其实是三个国度时代的规则，
    // 这里按新规则（七个）重新判定一次，避免新的结局永远不出现
    finaleShown = !!p.finale && allStoriesUnlocked();
  } catch (e) {
    /* 忽略 */
  }
}

function saveSettings() {
  try {
    localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings));
  } catch (e) {
    /* 隐私模式下可能写不了，忽略 */
  }
}

function saveProgress() {
  try {
    localStorage.setItem(
      PROGRESS_KEY,
      JSON.stringify({
        sand: unlocked.sand,
        light: unlocked.light,
        forest: unlocked.forest,
        water: unlocked.water,
        sound: unlocked.sound,
        stone: unlocked.stone,
        cloud: unlocked.cloud,
        finale: finaleShown,
      })
    );
  } catch (e) {
    /* 忽略 */
  }
}

function applySettings() {
  usingMirror = settings.mirror;
  syncMirrorClass();

  if (hudEl) hudEl.classList.toggle("settings-hidden", !settings.hud);
  if (video) video.classList.toggle("settings-hidden", !settings.preview);
  const camOv = document.getElementById("cam-overlay");
  if (camOv) camOv.classList.toggle("settings-hidden", !settings.preview);

  Music.setVolume(settings.music);
  Sfx.setVolume(settings.sfx);

  if (!settings.storyMode && story) closeStory();
}

function wireSettingsUI() {
  const byId = (id) => document.getElementById(id);
  const gear = byId("gearBtn");
  const panel = byId("settingsPanel");
  if (!gear || !panel) return;

  gear.addEventListener("click", () => {
    panel.classList.toggle("hidden");
    Sfx.play("click");
  });

  const musicInput = byId("setMusic");
  const sfxInput = byId("setSfx");
  const storyInput = byId("setStory");
  const mirrorInput = byId("setMirror");
  const previewInput = byId("setPreview");
  const hudInput = byId("setHud");
  const perfInput = byId("setPerf");

  musicInput.value = Math.round(settings.music * 100);
  sfxInput.value = Math.round(settings.sfx * 100);
  storyInput.checked = settings.storyMode;
  mirrorInput.checked = settings.mirror;
  previewInput.checked = settings.preview;
  hudInput.checked = settings.hud;
  perfInput.checked = settings.perf;

  musicInput.addEventListener("input", () => {
    settings.music = musicInput.value / 100;
    applySettings();
    saveSettings();
  });

  sfxInput.addEventListener("input", () => {
    settings.sfx = sfxInput.value / 100;
    applySettings();
    saveSettings();
  });

  storyInput.addEventListener("change", () => {
    settings.storyMode = storyInput.checked;
    applySettings();
    saveSettings();
    Sfx.play("click");
  });

  mirrorInput.addEventListener("change", () => {
    settings.mirror = mirrorInput.checked;
    applySettings();
    saveSettings();
  });

  previewInput.addEventListener("change", () => {
    settings.preview = previewInput.checked;
    applySettings();
    saveSettings();
  });

  hudInput.addEventListener("change", () => {
    settings.hud = hudInput.checked;
    applySettings();
    saveSettings();
  });

  perfInput.addEventListener("change", () => {
    settings.perf = perfInput.checked;
    applySettings();
    saveSettings();
    initObjects();
    if (scene === "sand") initSand();
  });

  byId("setReset").addEventListener("click", () => {
    unlocked.sand = false;
    unlocked.light = false;
    unlocked.forest = false;
    unlocked.water = false;
    unlocked.sound = false;
    unlocked.stone = false;
    unlocked.cloud = false;
    finaleShown = false;
    saveProgress();
    Sfx.play("click");
    toast("探险进度已重置");
    panel.classList.add("hidden");
  });

  byId("setClose").addEventListener("click", () => {
    panel.classList.add("hidden");
    Sfx.play("click");
  });
}

// ============================================================
//  四个新空间：水 / 音 / 石 / 云
//  共同点：用手势把"散乱的东西"重新聚拢，进度满了就解锁故事
// ============================================================
function drawRealmProgress(p, label, col) {
  push();
  rectMode(CORNER);
  textAlign(CENTER, CENTER);
  textSize(13);
  noStroke();
  fill(226, 230, 238, 205);
  text(label + "   " + Math.round(constrain(p, 0, 1) * 100) + "%", width / 2, 40);

  noFill();
  stroke(col[0], col[1], col[2], 110);
  strokeWeight(1.5);
  rect(width / 2 - 120, 58, 240, 5, 3);
  noStroke();
  fill(col[0], col[1], col[2], 220);
  rect(width / 2 - 120, 58, 240 * constrain(p, 0, 1), 5, 3);
  pop();
}

function drawRealmHint(label) {
  push();
  textAlign(CENTER, BOTTOM);
  textSize(12);
  noStroke();
  fill(236, 232, 220, 145);
  text(label, width / 2, height - 42);
  pop();
}

// ------------------------------------------------------------
//  水之国：手掌引流；双手分开 → 水流散开；双手靠拢 → 汇聚
// ------------------------------------------------------------
const WATER_COUNT = 170;
let waterDrops = [];
let waterProgress = 0;

function waterChannelX(y) {
  return width * 0.5 + Math.sin((y / height) * TWO_PI * 1.1) * width * 0.15;
}

function initWater() {
  waterDrops = [];
  for (let i = 0; i < WATER_COUNT; i++) {
    // 出生时避开河道，否则一进来就自动归位了一部分
    let x = 0;
    let y = 0;
    for (let k = 0; k < 12; k++) {
      x = random(width);
      y = random(height);
      if (Math.abs(x - waterChannelX(y)) > 90) break;
    }
    waterDrops.push({
      x,
      y,
      vx: random(-0.3, 0.3),
      vy: random(-0.3, 0.3),
      r: random(1.6, 3.2),
      settled: false,
    });
  }
  waterProgress = 0;
}

function updateWater() {
  // 伸出一根食指 → 水滴跟着指尖走，把它领进河道
  const pointing = currentGesture === "Pointing_Up";
  const now = performance.now();
  const fingerInChannel = Math.abs(lightX - waterChannelX(lightY)) < 74;

  for (let i = 0; i < waterDrops.length; i++) {
    const d = waterDrops[i];
    if (d.settled) continue;

    const dx = lightX - d.x;
    const dy = lightY - d.y;
    const dist = Math.hypot(dx, dy) || 1;

    if (pointing) {
      // 指尖的吸力：近的拉得紧，远的慢慢靠
      const reach = 430;
      if (dist < reach) {
        const pull = (1 - dist / reach) * 0.95;
        d.vx += (dx / dist) * pull;
        d.vy += (dy / dist) * pull;
      }
    } else if (dist < 150) {
      // 不伸手时，光斑边缘轻轻推开
      const push = (1 - dist / 150) * 0.12;
      d.vx -= (dx / dist) * push;
      d.vy -= (dy / dist) * push;
    }

    // 河道的整体流向
    d.vx += Math.sin(d.y * 0.012 + now / 3200) * 0.03;

    d.vx = constrain(d.vx * 0.93, -8, 8);
    d.vy = constrain(d.vy * 0.93, -8, 8);
    d.x = constrain(d.x + d.vx, 0, width);
    d.y = constrain(d.y + d.vy, 0, height);

    // 指尖伸进河道 → 身边的水滴顺势落下
    const cx = waterChannelX(d.y);
    const inChannel = Math.abs(d.x - cx) < 62;
    if (inChannel && (Math.hypot(d.vx, d.vy) < 0.9 || (pointing && fingerInChannel && dist < 220))) {
      d.settled = true;
      d.x = cx + random(-34, 34);
      d.vx = 0;
      d.vy = 0;
    }
  }

  let settled = 0;
  for (let i = 0; i < waterDrops.length; i++) if (waterDrops[i].settled) settled++;
  waterProgress = settled / waterDrops.length;

  if (waterProgress >= 0.4 && !unlocked.water && !story) {
    openStory("water", () => {
      unlocked.water = true;
      saveProgress();
      checkAllUnlocked();
    });
  }
}

function drawWaterScene(dt) {
  updateWater();

  // 河道：两层水色 + 流动的亮纹
  noFill();
  stroke(70, 116, 168, 60);
  strokeWeight(120);
  beginShape();
  for (let y = -30; y <= height + 30; y += 26) vertex(waterChannelX(y), y);
  endShape();

  stroke(120, 176, 226, 40);
  strokeWeight(96);
  beginShape();
  for (let y = -30; y <= height + 30; y += 26) vertex(waterChannelX(y), y);
  endShape();

  const flow = (performance.now() / 26) % 90;
  noFill();
  stroke(200, 232, 255, 34);
  strokeWeight(2);
  for (let k = 0; k < 3; k++) {
    for (let y = -60 + ((flow + k * 30) % 90); y < height; y += 90) {
      const x = waterChannelX(y) + (k - 1) * 26;
      line(x - 9, y, x + 9, y + 16);
    }
  }

  // 水滴
  noStroke();
  for (let i = 0; i < waterDrops.length; i++) {
    const d = waterDrops[i];
    if (d.settled) {
      fill(190, 226, 255, 165);
      circle(d.x, d.y, d.r * 2.4);
      fill(255, 255, 255, 70);
      circle(d.x - d.r * 0.3, d.y - d.r * 0.3, d.r);
    } else {
      fill(130, 186, 236, 150);
      circle(d.x, d.y, d.r * 2);
    }
  }

  drawRealmProgress(waterProgress, "水流归道（到 40% 即可）", [120, 180, 230]);
  drawRealmHint("伸出一根食指 · 水滴会跟着指尖走 · 把它引进河道");
}

// ------------------------------------------------------------
//  音之国：挥手生成音符；握拳消散噪音；收集安静的音符
// ------------------------------------------------------------
const NOTE_TARGET = 10;
let soundNotes = [];
let soundCollected = 0;
let soundLastX = null;
let soundLastY = null;

function initSound() {
  soundNotes = [];
  soundCollected = 0;
  soundLastX = null;
  soundLastY = null;
}

function updateSound() {
  const now = performance.now();
  const dx = soundLastX === null ? 0 : lightX - soundLastX;
  const dy = soundLastY === null ? 0 : lightY - soundLastY;
  const speed = Math.hypot(dx, dy);
  soundLastX = lightX;
  soundLastY = lightY;

  if (speed > 6 && soundNotes.length < 44 && Math.random() < 0.55) {
    soundNotes.push({
      x: lightX + random(-40, 40),
      y: lightY + random(-40, 40),
      vy: -random(0.15, 0.5),
      r: random(10, 17),
      quiet: Math.random() < 0.4,
      born: now,
      fade: 0,
    });
    Sfx.play("click");
  }

  const fist = currentGesture === "Closed_Fist";
  for (let i = soundNotes.length - 1; i >= 0; i--) {
    const n = soundNotes[i];
    n.y += n.vy;
    n.x += Math.sin(now / 900 + n.born * 0.001) * 0.35;

    if (fist && !n.quiet) {
      n.fade += 0.07;
      if (n.fade >= 1) soundNotes.splice(i, 1);
      continue;
    }
    if (n.quiet) {
      const d = Math.hypot(n.x - lightX, n.y - lightY);
      if (d < 48) {
        soundNotes.splice(i, 1);
        soundCollected++;
        Sfx.play("catch");
      }
    }
    if (n.y < -30) soundNotes.splice(i, 1);
  }

  if (soundCollected >= NOTE_TARGET && !unlocked.sound && !story) {
    openStory("sound", () => {
      unlocked.sound = true;
      saveProgress();
      checkAllUnlocked();
    });
  }
}

function drawSoundScene(dt) {
  updateSound();

  noStroke();
  for (let i = 0; i < soundNotes.length; i++) {
    const n = soundNotes[i];
    const fade = 1 - n.fade;
    const rgb = n.quiet ? [255, 236, 190] : [214, 128, 96];
    push();
    translate(n.x, n.y);
    scale(n.r / 10);
    // 符头
    noStroke();
    fill(rgb[0], rgb[1], rgb[2], (n.quiet ? 200 : 150) * fade);
    push();
    translate(-3, 6);
    rotate(-0.35);
    ellipse(0, 0, 9, 6.6);
    pop();
    // 符干与符尾
    stroke(rgb[0], rgb[1], rgb[2], (n.quiet ? 220 : 160) * fade);
    strokeWeight(1.6);
    line(1.2, 5, 1.2, -10);
    noFill();
    beginShape();
    vertex(1.2, -10);
    bezierVertex(7.5, -7.5, 7.2, -1, 3, 0.5);
    endShape();
    pop();
    // 安静的音符外面套一圈光
    if (n.quiet) {
      noFill();
      stroke(255, 240, 205, 80 * fade);
      strokeWeight(1.2);
      circle(n.x, n.y, n.r * 3.4);
      noStroke();
    }
  }

  drawRealmProgress(soundCollected / NOTE_TARGET, "安静的音符   " + soundCollected + "/" + NOTE_TARGET, [214, 180, 120]);
  drawRealmHint("挥手生出音符 · 握拳驱散噪音 · 碰一碰发亮的音符收集它");
}

// ------------------------------------------------------------
//  石之国：一座石山，比赞一点一点把石头凿下来，握拳再拼回去
// ------------------------------------------------------------
//  石之国：一座石山，比赞一点一点把石头凿下来，握拳再拼回去
// ------------------------------------------------------------
const STONE_ROWS = 10;
let stoneBlocks = [];
let stoneDust = [];
let stoneCollapse = 0;
let stoneProfile = [];   // 每一行山体的左右边界，用来画轮廓和排石头

function mountainHalfWidth(rowT) {
  // 底宽顶窄，叠一点起伏，别是完美的三角形
  const base = lerp(0.34, 0.045, Math.pow(rowT, 0.82));
  const wobble =
    Math.sin(rowT * 5.2) * 0.022 +
    Math.sin(rowT * 11.3 + 1.1) * 0.011;
  return (base + wobble) * width;
}

function initStone() {
  stoneBlocks = [];
  stoneDust = [];
  stoneCollapse = 0;
  stoneProfile = [];

  const cx = width * 0.5;
  const baseY = height * 0.9;
  const rowH = (height * 0.72) / STONE_ROWS;

  for (let row = 0; row < STONE_ROWS; row++) {
    const t = row / (STONE_ROWS - 1);
    const y = baseY - row * rowH * 0.94;
    const half = mountainHalfWidth(t);
    const blockW = rowH * lerp(1.9, 1.35, t);   // 顶上石头小一点

    const count = Math.max(1, Math.round((half * 2) / (blockW * 0.9)));
    const usable = (half * 2) / count;

    let leftMost = Infinity;
    let rightMost = -Infinity;

    for (let c = 0; c < count; c++) {
      const x = cx - half + usable * (c + 0.5) + random(-usable * 0.12, usable * 0.12);
      const yy = y + random(-rowH * 0.12, rowH * 0.12);
      const w = usable * random(0.78, 1.04);
      const h = rowH * random(1.0, 1.35);
      leftMost = Math.min(leftMost, x - w * 0.6);
      rightMost = Math.max(rightMost, x + w * 0.6);

      // 每块石头自己的不规则轮廓
      const verts = [];
      const n = Math.floor(random(5, 7));
      for (let k = 0; k < n; k++) {
        const a = (k / n) * TWO_PI - HALF_PI;
        const rr = random(0.72, 1.0);
        verts.push({ x: Math.cos(a) * rr * 0.5, y: Math.sin(a) * rr * 0.5 });
      }

      stoneBlocks.push({
        hx: x,
        hy: yy,
        x,
        y: yy,
        vx: 0,
        vy: 0,
        rot: random(-0.16, 0.16),
        spin: 0,
        w,
        h,
        verts,
        tone: random(1),
        attached: true,
      });
    }

    stoneProfile.push({ y, left: leftMost, right: rightMost, half });
  }
}

function spawnStoneDust(x, y) {
  for (let i = 0; i < 9; i++) {
    stoneDust.push({
      x,
      y,
      vx: random(-1.8, 1.8),
      vy: random(-2.6, -0.2),
      life: 1,
      r: random(1.2, 3.6),
    });
  }
}

function updateStone() {
  const thumb = currentGesture === "Thumb_Up";
  const fist = currentGesture === "Closed_Fist";

  for (let i = 0; i < stoneBlocks.length; i++) {
    const b = stoneBlocks[i];

    if (b.attached) {
      // 比赞：手边的石头被一点一点凿下来
      if (thumb && Math.hypot(b.x - lightX, b.y - lightY) < 160) {
        b.attached = false;
        b.vx = (b.x - lightX) * 0.04 + random(-1.6, 1.6);
        b.vy = -random(0.5, 2.6);
        b.spin = random(-0.09, 0.09);
        spawnStoneDust(b.x, b.y);
        Sfx.play("stroke");
      }
      continue;
    }

    if (fist) {
      // 握拳：碎石一块块飞回去
      b.vx += (b.hx - b.x) * 0.05;
      b.vy += (b.hy - b.y) * 0.05;
      b.vx *= 0.88;
      b.vy *= 0.88;
      b.rot += (0 - b.rot) * 0.15;
      if (Math.hypot(b.x - b.hx, b.y - b.hy) < 7) {
        b.x = b.hx;
        b.y = b.hy;
        b.vx = 0;
        b.vy = 0;
        b.rot = 0;
        b.attached = true;
        continue;
      }
    } else {
      // 自由落体，落到地上堆着
      b.vy += 0.62;
      b.vx *= 0.995;
      b.rot += b.spin;
      const ground = height * 0.96 - (i % 6) * 5;
      if (b.y > ground) {
        b.y = ground;
        b.vy *= -0.22;
        b.vx *= 0.65;
        b.spin *= 0.5;
        if (Math.abs(b.vy) < 0.5) {
          b.vy = 0;
          b.vx = 0;
          b.spin = 0;
        }
      }
    }

    b.x = constrain(b.x + b.vx, 12, width - 12);
    b.y += b.vy;
  }

  for (let i = stoneDust.length - 1; i >= 0; i--) {
    const d = stoneDust[i];
    d.x += d.vx;
    d.y += d.vy;
    d.vy += 0.06;
    d.life -= 0.02;
    if (d.life <= 0) stoneDust.splice(i, 1);
  }

  let detached = 0;
  for (let i = 0; i < stoneBlocks.length; i++) if (!stoneBlocks[i].attached) detached++;
  stoneCollapse = stoneBlocks.length ? detached / stoneBlocks.length : 0;

  if (stoneCollapse >= 0.6 && !unlocked.stone && !story) {
    openStory("stone", () => {
      unlocked.stone = true;
      saveProgress();
      checkAllUnlocked();
    });
  }
}

function drawStoneBlock(b, alpha) {
  push();
  translate(b.x, b.y);
  rotate(b.rot);
  const t = b.tone;
  const cr = lerp(104, 196, t);
  const cg = lerp(92, 174, t);
  const cb = lerp(78, 150, t);

  noStroke();
  fill(cr, cg, cb, alpha);
  beginShape();
  for (let k = 0; k < b.verts.length; k++) {
    vertex(b.verts[k].x * b.w * 1.34, b.verts[k].y * b.h * 1.3);
  }
  endShape(CLOSE);

  // 上缘受光
  stroke(255, 236, 206, alpha * 0.22);
  strokeWeight(1.2);
  beginShape();
  for (let k = 0; k < Math.ceil(b.verts.length / 2); k++) {
    vertex(b.verts[k].x * b.w * 1.1, b.verts[k].y * b.h * 1.1);
  }
  endShape();
  pop();
}

function drawStoneScene(dt) {
  updateStone();

  // 山体的暗底：沿着每一行边界连起来的不规则轮廓
  if (stoneProfile.length) {
    noStroke();
    fill(48, 42, 35, 235);
    beginShape();
    for (let i = 0; i < stoneProfile.length; i++) {
      const p = stoneProfile[i];
      vertex(p.left - 10, p.y - 14);
    }
    vertex(width * 0.5, stoneProfile[stoneProfile.length - 1].y - 60);
    for (let i = stoneProfile.length - 1; i >= 0; i--) {
      const p = stoneProfile[i];
      vertex(p.right + 10, p.y - 14);
    }
    vertex(width * 0.86, height);
    vertex(width * 0.14, height);
    endShape(CLOSE);
  }

  for (let i = 0; i < stoneBlocks.length; i++) {
    const b = stoneBlocks[i];
    drawStoneBlock(b, b.attached ? 255 : 200);
  }

  noStroke();
  for (let i = 0; i < stoneDust.length; i++) {
    const d = stoneDust[i];
    fill(208, 192, 170, 190 * d.life);
    circle(d.x, d.y, d.r * (0.6 + d.life));
  }

  drawRealmProgress(stoneCollapse, "山体崩塌（到 60% 即可）", [176, 160, 142]);
  drawRealmHint("比赞凿落石头 · 握拳把碎石拼回山上");
}
// ------------------------------------------------------------
//  云之国：手掌慢推云走；双手合十 → 云团汇聚
// ------------------------------------------------------------
const CLOUD_COUNT = 34;
let cloudPuffs = [];
let cloudProgress = 0;

function initCloud() {
  cloudPuffs = [];
  for (let i = 0; i < CLOUD_COUNT; i++) {
    cloudPuffs.push({
      x: random(width),
      y: random(height * 0.75),
      vx: random(-0.2, 0.2),
      vy: random(-0.1, 0.1),
      r: random(26, 58),
      phase: random(TWO_PI),
      gathered: false,
    });
  }
  cloudProgress = 0;
}

function updateCloud() {
  // 握拳 → 云团被收拢到手中，聚成一团
  const fist = currentGesture === "Closed_Fist";
  const now = performance.now();

  for (let i = 0; i < cloudPuffs.length; i++) {
    const c = cloudPuffs[i];

    if (fist) {
      const dx = lightX - c.x;
      const dy = lightY - c.y;
      const d = Math.hypot(dx, dy) || 1;
      const reach = 700;
      if (d < reach) {
        const k = (1 - d / reach) * 1.15;
        c.vx += (dx / d) * k;
        c.vy += (dy / d) * k;
      }
      if (d < 100) c.gathered = true;
    } else {
      // 手掌只是把云推开、带着飘
      const dx = c.x - lightX;
      const dy = c.y - lightY;
      const d = Math.hypot(dx, dy) || 1;
      if (d < 220) {
        const k = (1 - d / 220) * 0.22;
        c.vx += (dx / d) * k;
        c.vy += (dy / d) * k;
      }
      c.vx += Math.sin(now / 2600 + c.phase) * 0.02;
      c.vy += Math.cos(now / 2400 + c.phase) * 0.01;
    }

    c.vx *= 0.94;
    c.vy *= 0.94;
    c.x = constrain(c.x + c.vx, 0, width);
    c.y = constrain(c.y + c.vy, 0, height);
  }

  let gathered = 0;
  for (let i = 0; i < cloudPuffs.length; i++) if (cloudPuffs[i].gathered) gathered++;
  cloudProgress = gathered / cloudPuffs.length;

  if (cloudProgress >= 0.62 && !unlocked.cloud && !story) {
    openStory("cloud", () => {
      unlocked.cloud = true;
      saveProgress();
      checkAllUnlocked();
    });
  }
}

function drawCloudScene(dt) {
  updateCloud();

  noStroke();
  for (let i = 0; i < cloudPuffs.length; i++) {
    const c = cloudPuffs[i];
    for (let k = 3; k >= 1; k--) {
      fill(198, 210, 230, (c.gathered ? 26 : 15) * k * 0.5);
      circle(c.x, c.y, c.r * k * 0.9);
    }
    fill(236, 242, 252, c.gathered ? 90 : 55);
    circle(c.x, c.y, c.r * 0.7);
  }

  drawRealmProgress(cloudProgress, "云雾重聚", [180, 198, 224]);
  drawRealmHint("手掌推着云走 · 握拳把云收拢成团");
}

// ============================================================
//  叙事层
//  开场、三段世界往事、结局，都是同一套"黑幕 + 金色文字 + 浮尘"的呈现
// ============================================================
const LINE_MS = 1250;        // 每行文字落下的间隔
const STORY_HOLD_MS = 5200;  // 最后一行落定后停留多久自动继续

const STORIES = {
  intro: {
    color: [234, 209, 156],
    lines: [
      "你好啊，误入此地的年轻人。",
      "欢迎来到这座古城。",
      "",
      "如今，以手为光，",
      "去探索它的奥秘吧。",
    ],
  },
  sand: {
    color: [218, 178, 116],
    lines: [
      "很久以前，这里曾是一片葱郁的森林。",
      "人们伐木、开垦、烧荒，",
      "以为富足没有尽头。",
      "",
      "风先带走了树，随后带走了水；",
      "最后，黄沙掩埋了宫殿与街市。",
      "沙之国，从此只剩风声。",
    ],
  },
  light: {
    color: [150, 178, 226],
    lines: [
      "光之国的人们日出而作，日落而息。",
      "直到有人点亮了第一盏不灭的灯。",
      "",
      "夜被驱散，白昼被无限拉长，",
      "人们不再休息，也不再抬头看星星。",
      "天空亮得再也分不出昼夜，",
      "光之国在无休止的劳作里黯淡下去。",
    ],
  },
  forest: {
    color: [150, 200, 165],
    lines: [
      "森之国的人以捕猎为生。",
      "他们的箭越来越准，欲望也越来越大。",
      "",
      "当最后一只鹿倒下，森林安静得可怕。",
      "没有猎物的猎人，被饥饿与风沙吞没。",
      "森之国，只留下一片沉默的树桩。",
    ],
  },
  water: {
    color: [150, 192, 232],
    lines: [
      "水之国曾被河网分成无数岛屿。",
      "人们筑坝、引渠，把河逼进更窄的河道，",
      "又把污秽倒回水里。",
      "",
      "河床一年年抬高，水一年年少，",
      "最后一条支流断在城门外。",
      "水城连同它的倒影，一起埋进了干涸的河床。",
    ],
  },
  sound: {
    color: [216, 182, 122],
    lines: [
      "音之国的一切声音都来自天地：",
      "风过芦苇，泉水滴石，鸟在黎明里应答。",
      "",
      "后来人们造出越来越响的器械，",
      "把自然之声一点点挤出耳朵。",
      "喧闹日夜不休，没人再记得安静的样子。",
      "国度在长久的轰鸣中沉寂下来。",
    ],
  },
  stone: {
    color: [190, 176, 160],
    lines: [
      "石之国背靠群山，山腹里埋着金与铜。",
      "人们凿开山体，把矿脉连根挖出。",
      "",
      "山被掏空的那一年，地面第一次裂开。",
      "坍塌、落石、地震，一座座城镇被压进岩层。",
      "石之国最终成了自己的坟墓。",
    ],
  },
  cloud: {
    color: [198, 210, 230],
    lines: [
      "云之国终年笼在温润的云雾里，",
      "雨按时落下，风按时停歇。",
      "",
      "人们想彻底掌控天气：",
      "驱散云层，截住雨水，把湿润锁进自己的池子。",
      "云不再回来，天空一寸寸变干。",
      "云之国最后散成了一阵风。",
    ],
  },
  finale: {
    color: [234, 209, 156],
    lines: [
      "恭喜你，探险者。",
      "这座古城的秘密，你已经一一知晓。",
      "接下来，请尽情自由探索吧。",
    ],
  },
};

// 故事背景图：全部是 Cloudinary 上的 webp 链接，
// 压暗 / 做旧通过 Cloudinary 的变换参数在 URL 里做（e_brightness, w_, f_webp）
const CLD_BASE = "https://res.cloudinary.com/bok0xgti/image/upload";
const CLD_TX = "e_brightness:-48,w_1200,q_auto:eco,f_webp";
const STORY_IMG_PATHS = {
  intro: CLD_BASE + "/" + CLD_TX + "/v1796807394/06f805eaa8e13ad41433456a89df0dcd.webp",
  sand: CLD_BASE + "/" + CLD_TX + "/v1796807394/b8876fd21b4e5f756995ac420fb48825.webp",
  light: CLD_BASE + "/" + CLD_TX + "/v1796807394/ccb4fc73c17036e1930f206a76d67155.webp",
  forest: CLD_BASE + "/" + CLD_TX + "/v1796807394/95ae6d3121fd9e40624c7fd9cdb587cc.webp",
  water: CLD_BASE + "/" + CLD_TX + "/v1796828281/jimeng-2026-12-09-9076-%E5%8F%A4%E5%9F%83%E5%8F%8A%E5%8F%99%E4%BA%8B%E5%A3%81%E7%94%BB_%E5%B9%B3%E9%9D%A2%E6%9E%84%E5%9B%BE_%E7%B2%97%E9%BB%91%E8%BD%AE%E5%BB%93%E7%BA%BF_%E5%B9%B3%E6%B6%82%E8%89%B2%E5%9D%97_%E7%94%BB%E9%9D%A2%E6%8F%8F%E7%BB%98%E6%B0%B4%E5%9F%8E%E9%A3%8E%E5%85%89_%E6%B2%B3%E9%81%93%E8%9C%BF%E8%9C%92_%E5%B1%85%E6%B0%91....webp",
  sound: CLD_BASE + "/" + CLD_TX + "/v1796828281/jimeng-2026-12-09-8305-%E5%8F%A4%E5%9F%83%E5%8F%8A%E5%8F%99%E4%BA%8B%E5%A3%81%E7%94%BB_%E5%B9%B3%E9%9D%A2%E8%A3%85%E9%A5%B0%E7%94%BB_%E7%94%BB%E5%9C%A8%E5%9C%9F%E9%BB%84%E8%89%B2%E5%B2%A9%E5%A3%81%E4%B8%8A_%E7%94%BB%E9%9D%A2%E5%8F%AA%E8%A1%A8%E7%8E%B0%E5%AE%89%E5%AE%81%E7%9A%84%E9%9F%B3%E4%B9%8B%E5%9B%BD%E7%9B%9B%E6%99%AF_%E5%8F%A4%E5%9F%83%E5%8F%8A....webp",
  stone: CLD_BASE + "/" + CLD_TX + "/v1796828282/jimeng-2026-12-09-5178-%E5%8F%A4%E5%9F%83%E5%8F%8A%E5%8F%99%E4%BA%8B%E5%A3%81%E7%94%BB_%E5%B9%B3%E9%9D%A2%E6%9E%84%E5%9B%BE_%E7%B2%97%E9%BB%91%E8%BD%AE%E5%BB%93%E7%BA%BF_%E5%B9%B3%E6%B6%82%E8%89%B2%E5%9D%97_%E7%94%BB%E9%9D%A2%E4%B8%AD%E5%B1%85%E6%B0%91%E5%9C%A8%E5%B1%B1%E4%BD%93%E5%BC%80%E9%87%87%E7%9F%BF%E7%9F%B3_%E4%B8%80%E6%97%81%E6%98%AF....webp",
  cloud: CLD_BASE + "/" + CLD_TX + "/v1796828281/jimeng-2026-12-09-7081-%E5%8F%A4%E5%9F%83%E5%8F%8A%E5%8F%99%E4%BA%8B%E5%A3%81%E7%94%BB_%E5%B9%B3%E9%9D%A2%E6%9E%84%E5%9B%BE_%E7%B2%97%E9%BB%91%E8%BD%AE%E5%BB%93%E7%BA%BF_%E5%B9%B3%E6%B6%82%E8%89%B2%E5%9D%97_%E7%94%BB%E9%9D%A2%E4%B8%80%E4%BE%A7%E6%98%AF%E5%B1%85%E6%B0%91%E5%9C%A8%E4%BA%91%E9%9B%BE%E4%B9%8B%E4%B8%8B%E5%AE%89%E7%A8%B3%E8%80%95%E4%BD%9C....webp",
};
// 主界面最底层的墙面背景（Cloudinary webp，同样走变换参数压暗做旧）
const MAIN_BG_URL =
  CLD_BASE + "/" + CLD_TX + "/v1796818229/7a887cbde49de06bb7862b5d786358fc.webp";
let mainBgImage = null;

function loadMainBackground() {
  loadImage(
    MAIN_BG_URL,
    (img) => {
      mainBgImage = img;
    },
    () => {
      /* 失败就保持纯色 */
    }
  );
}

let storyImages = {};

function loadStoryImages() {
  Object.keys(STORY_IMG_PATHS).forEach((key) => {
    loadImage(
      STORY_IMG_PATHS[key],
      (img) => {
        storyImages[key] = img;
      },
      () => {
        /* 加载失败就退回纯黑 */
      }
    );
  });
}

let story = null;
const unlocked = { sand: false, light: false, forest: false, water: false, sound: false, stone: false, cloud: false };
let finaleShown = false;

function openStory(key, onClose) {
  if (!settings.storyMode) return;
  const def = STORIES[key];
  if (!def) return;

  const specks = [];
  for (let i = 0; i < 70; i++) {
    specks.push({
      x: random(width),
      y: random(height),
      vx: random(-0.42, 0.42),
      vy: random(-0.22, 0.22),
      s: random(0.7, 2.4),
      a: random(35, 140),
      phase: random(TWO_PI),
    });
  }

  story = {
    key,
    def,
    t0: performance.now(),
    sand: [],
    spawned: 0,
    specks,
    onClose: onClose || null,
  };

  Sfx.play("unlock");

  // 开场遮罩可能还在 0.9s 的淡出里，直接收掉，别透在故事后面
  if (overlayEl) {
    overlayEl.classList.add("hidden");
    overlayEl.style.display = "none";
  }

  if (gearBtnEl) gearBtnEl.classList.add("gear-hidden");
  if (hudEl) hudEl.style.opacity = "0";
  if (storyBtnEl) storyBtnEl.classList.remove("visible");
  if (video && video.classList) video.classList.remove("visible");
  const camOv = document.getElementById("cam-overlay");
  if (camOv) camOv.classList.remove("visible");
}

function closeStory() {
  const s = story;
  story = null;
  if (hudEl) hudEl.style.opacity = "";
  if (gearBtnEl) gearBtnEl.classList.remove("gear-hidden");
  if (started) {
    if (video && video.classList) video.classList.add("visible");
    const camOv = document.getElementById("cam-overlay");
    if (camOv) camOv.classList.add("visible");
  }
  if (s && s.onClose) s.onClose();
}

// 点一下：把剩下的行一次放完，再点一下关闭
function advanceStory() {
  if (!story) return;
  const lastStart = Math.max(0, story.def.lines.length - 1) * LINE_MS;
  const elapsed = performance.now() - story.t0;
  if (elapsed < lastStart + 400) story.t0 = performance.now() - lastStart - 400;
  else closeStory();
}

// ------------------------------------------------------------
//  叙事文字：淡金色字浮现，同时从上方倾泻细沙
// ------------------------------------------------------------
function storySize() {
  return width < 640 ? 15 : 19;
}

function storyLineY(i, size, count) {
  const lineH = size * 2.15;
  const totalH = count * lineH;
  return height / 2 - totalH / 2 + lineH / 2 + 8 + i * lineH;
}

// 一行文字出现时，从上方撒下一把沙
function spawnLineSand(i) {
  const size = storySize();
  const cy = storyLineY(i, size, story.def.lines.length);
  const halfW = Math.min(width * 0.42, 340);
  const now = performance.now();

  for (let k = 0; k < 130; k++) {
    story.sand.push({
      x: width / 2 + random(-halfW, halfW),
      y: cy - size * 0.6 - random(10, 180),
      vx: random(-0.22, 0.22),
      vy: random(0.45, 1.5),
      s: random(0.9, 2.6),
      born: now,
      life: random(900, 1700),
      ph: random(TWO_PI),
    });
  }
}

function drawStorySand(now, col) {
  const arr = story.sand;
  for (let i = arr.length - 1; i >= 0; i--) {
    const p = arr[i];
    const age = now - p.born;
    if (age > p.life) {
      arr.splice(i, 1);
      continue;
    }
    p.vy += 0.012;
    p.x += p.vx + Math.sin(age / 420 + p.ph) * 0.18;
    p.y += p.vy;

    const k = 1 - age / p.life;
    stroke(col[0], col[1], col[2], 215 * k);
    strokeWeight(p.s * (0.6 + k * 0.7));
    point(p.x, p.y);
  }
}

function drawMainBackground() {
  if (!mainBgImage) return;
  const s = Math.max(width / mainBgImage.width, height / mainBgImage.height);
  const w = mainBgImage.width * s;
  const h = mainBgImage.height * s;
  image(mainBgImage, (width - w) / 2, (height - h) / 2, w, h);
}

function drawStoryBackdrop(fade) {
  const a = fade === undefined ? 1 : fade;
  const key = story.key === "finale" ? "intro" : story.key;
  const img = storyImages[key];

  if (!img) {
    noStroke();
    fill(0, 0, 0, 252 * a);
    rect(0, 0, width, height);
    return;
  }

  // cover 铺满
  const s = Math.max(width / img.width, height / img.height);
  const w = img.width * s;
  const h = img.height * s;
  tint(255, 255 * a);
  image(img, (width - w) / 2, (height - h) / 2, w, h);
  noTint();

  // 再压一层暗 + 一点暖色，让文字读得清
  noStroke();
  fill(0, 0, 0, 58 * a);
  rect(0, 0, width, height);
  fill(40, 28, 16, 22 * a);
  rect(0, 0, width, height);

  drawVignette();

  // 文字区域再压暗一点，保证可读
  const ctx = drawingContext;
  const R = Math.max(width, height) * 0.62;
  const g = ctx.createRadialGradient(
    width / 2, height / 2, R * 0.12,
    width / 2, height / 2, R
  );
  g.addColorStop(0, "rgba(0,0,0,0.46)");
  g.addColorStop(0.55, "rgba(0,0,0,0.26)");
  g.addColorStop(1, "rgba(0,0,0,0)");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, width, height);
}

function drawStory() {
  if (!story) return;

  const now = performance.now();
  const col = story.def.color;
  const elapsed = now - story.t0;
  const lines = story.def.lines;
  const size = storySize();
  const lastStart = Math.max(0, lines.length - 1) * LINE_MS;

  // 从沙之国进来的话：先留着刚才的沙面，让壁画缓缓淡上来
  const fade = constrain(elapsed / 900, 0, 1);
  if (fade < 1 && story.key === "sand" && sandLayer) {
    if (sandMural) {
      const s = Math.max(width / sandMural.width, height / sandMural.height);
      image(
        sandMural,
        (width - sandMural.width * s) / 2,
        (height - sandMural.height * s) / 2,
        sandMural.width * s,
        sandMural.height * s
      );
    }
    image(sandLayer, 0, 0);
  }

  drawStoryBackdrop(fade);

  // 背景浮尘：像被一束光照着的沙
  const drift = story.key === "sand" ? 1.5 : 0.45;
  for (let i = 0; i < story.specks.length; i++) {
    const s = story.specks[i];
    s.x += s.vx * drift + Math.sin(now / 2600 + s.phase) * 0.12;
    s.y += s.vy * drift;
    if (s.x < -10) s.x = width + 10;
    if (s.x > width + 10) s.x = -10;
    if (s.y < -10) s.y = height + 10;
    if (s.y > height + 10) s.y = -10;
    fill(col[0], col[1], col[2], s.a * 0.3);
    circle(s.x, s.y, s.s);
  }

  // 逐行出现：文字淡入，同时撒一把沙
  const active = Math.min(lines.length, Math.floor(elapsed / LINE_MS) + 1);
  while (story.spawned < active) {
    spawnLineSand(story.spawned);
    story.spawned++;
  }

  push();
  textAlign(CENTER, CENTER);
  textSize(size);
  for (let i = 0; i < lines.length; i++) {
    const lt = elapsed - i * LINE_MS;
    if (lt < 0) break;
    if (!lines[i]) continue;
    const a = 232 * constrain(lt / 500, 0, 1);
    const yy = storyLineY(i, size, lines.length);
    fill(0, 0, 0, a * 0.55);
    text(lines[i], width / 2 + 1.5, yy + 1.5);
    fill(col[0], col[1], col[2], a);
    text(lines[i], width / 2, yy);
  }
  pop();

  blendMode(ADD);
  drawStorySand(now, col);
  blendMode(BLEND);

  if (elapsed > lastStart + 1500) {
    push();
    noStroke();
    textAlign(CENTER, BOTTOM);
    textSize(11);
    fill(col[0], col[1], col[2], 110 + 55 * Math.sin(now / 620));
    text("轻触 / 空格 继续", width / 2, height - 46);
    pop();
  }

  if (elapsed > lastStart + STORY_HOLD_MS) closeStory();
}
function allStoriesUnlocked() {
  return (
    unlocked.sand && unlocked.light && unlocked.forest &&
    unlocked.water && unlocked.sound && unlocked.stone && unlocked.cloud
  );
}

// 万花筒里待够时间后，"光之国的故事"才算可读（点击 / 比赞都行）
function lightStoryAvailable() {
  return (
    settings.storyMode &&
    !unlocked.light &&
    !story &&
    scene === "kaleido" &&
    performance.now() - kaleidoEnterAt > KALEIDO_BTN_DELAY
  );
}

function openLightStory() {
  if (!lightStoryAvailable()) return;
  openStory("light", () => {
    unlocked.light = true;
    saveProgress();
    checkAllUnlocked();
  });
}

function checkAllUnlocked() {
  if (finaleShown || !allStoriesUnlocked()) return;
  finaleShown = true;
  saveProgress();
  setTimeout(() => openStory("finale", () => saveProgress()), 800);
}

// ------------------------------------------------------------
//  沙之国：手掌匀速左右擦三下
// ------------------------------------------------------------
let sandDir = 0;
let sandAcc = 0;
let sandStrokes = 0;
let sandLastX = null;

function resetSandStrokes() {
  sandDir = 0;
  sandAcc = 0;
  sandStrokes = 0;
  sandLastX = null;
}

function trackSandStrokes() {
  if (story || unlocked.sand) return;
  if (sandLastX === null) {
    sandLastX = lightX;
    return;
  }

  const dx = lightX - sandLastX;
  sandLastX = lightX;
  if (Math.abs(dx) < 0.8) return;

  const dir = Math.sign(dx);
  if (dir !== sandDir) {
    if (sandDir !== 0 && sandAcc > width * 0.1) {
      sandStrokes++;
      Sfx.play("stroke");
      if (sandStrokes >= 3) {
        openStory("sand", () => {
          unlocked.sand = true;
          saveProgress();
          checkAllUnlocked();
        });
        return;
      }
    }
    sandDir = dir;
    sandAcc = 0;
  }
  sandAcc += Math.abs(dx);
}

// ------------------------------------------------------------
//  光之国：在万花筒里待满 5 秒，浮现按钮
// ------------------------------------------------------------
const KALEIDO_BTN_DELAY = 5000;
let kaleidoEnterAt = 0;

// ------------------------------------------------------------
//  森之国：抓光点累计到这个分数
// ------------------------------------------------------------
const CATCH_STORY_SCORE = 8;
// ============================================================
//  手电筒遮罩
//  整块画布盖一层"纯背景色"，只在光斑位置用径向渐变挖一个软边洞，
//  于是没照到的地方什么都看不见，照到才显形。
// ============================================================
let maskG = null;

function ensureMask() {
  if (!maskG || maskG.width !== width || maskG.height !== height) {
    maskG = createGraphics(width, height);
    maskG.pixelDensity(1);
    maskG.noStroke();
  }
}

function drawMaskOverlay() {
  ensureMask();
  const ctx = maskG.drawingContext;
  const w = maskG.width;
  const h = maskG.height;

  ctx.globalCompositeOperation = "source-over";
  ctx.globalAlpha = 1;
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle =
    "rgb(" +
    Math.round(bgCurrent[0]) + "," +
    Math.round(bgCurrent[1]) + "," +
    Math.round(bgCurrent[2]) + ")";
  ctx.fillRect(0, 0, w, h);

  const power = constrain(lightPower, 0, 1);
  if (power > 0.01) {
    const lr = Math.max(38, lightRadius * 0.92);

    ctx.globalCompositeOperation = "destination-out";
    ctx.globalAlpha = power;

    const grad = ctx.createRadialGradient(lightX, lightY, lr * 0.25, lightX, lightY, lr);
    grad.addColorStop(0, "rgba(0,0,0,1)");
    grad.addColorStop(0.7, "rgba(0,0,0,0.98)");
    grad.addColorStop(0.87, "rgba(0,0,0,0.6)");
    grad.addColorStop(0.95, "rgba(0,0,0,0.18)");
    grad.addColorStop(1, "rgba(0,0,0,0)");

    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(lightX, lightY, lr, 0, Math.PI * 2);
    ctx.fill();

    ctx.globalAlpha = 1;
    ctx.globalCompositeOperation = "source-over";
  }

  image(maskG, 0, 0, width, height);
}

function starPoints(R, cx, cy) {
  const pts = [];
  const spikes = 5;
  const inner = R * 0.45;
  for (let i = 0; i < spikes * 2; i++) {
    const rr = i % 2 === 0 ? R : inner;
    const a = -Math.PI / 2 + (i * Math.PI) / spikes;
    pts.push([cx + rr * Math.cos(a), cy + rr * Math.sin(a)]);
  }
  return pts;
}

function hexPoints(R, cx, cy) {
  const pts = [];
  for (let i = 0; i < 6; i++) {
    const a = -Math.PI / 2 + (i * Math.PI) / 3;
    pts.push([cx + R * Math.cos(a), cy + R * Math.sin(a)]);
  }
  return pts;
}

// 月牙 = 大圆减去（向右偏移的）小圆，用两段圆弧拼成一个闭合多边形
function crescentPoints(R, cx, cy) {
  const r2 = R * 0.78;
  const d = R * 0.35;
  const a = (d * d + R * R - r2 * r2) / (2 * d);
  const h = Math.sqrt(Math.max(0, R * R - a * a));
  const th = Math.atan2(h, a);      // 大圆上的交点角
  const ph = Math.atan2(h, a - d);  // 小圆上的交点角
  const pts = [];
  const N = 40;

  // 大圆：从 +th 逆时针扫到 -th（经过 π，也就是月牙的“背”）
  for (let i = 0; i <= N; i++) {
    const t = th + (Math.PI * 2 - 2 * th) * (i / N);
    pts.push([cx + R * Math.cos(t), cy + R * Math.sin(t)]);
  }
  // 小圆：从 -ph 顺时针扫回 +ph（经过 π，也就是“凹”进去的那条边）
  for (let i = 0; i <= N; i++) {
    const t = -ph - (Math.PI * 2 - 2 * ph) * (i / N);
    pts.push([cx + d + r2 * Math.cos(t), cy + r2 * Math.sin(t)]);
  }
  return pts;
}

// 画一层形状（rgb 为 [r,g,b]，alpha 单独给）
function drawShape(kind, cx, cy, R, rgb, alpha) {
  noStroke();
  fill(rgb[0], rgb[1], rgb[2], alpha);

  if (kind === "circle") {
    ellipse(cx, cy, R * 2);
    return;
  }

  // 四叶草：四个叶片斜着摆，中间留一点缝，才像草不像花
  if (kind === "clover") {
    const lobe = R * 0.52;
    const off = R * 0.54;
    for (let i = 0; i < 4; i++) {
      const a = Math.PI / 4 + (i * Math.PI) / 2;
      ellipse(cx + Math.cos(a) * off, cy + Math.sin(a) * off, lobe * 2);
    }
    return;
  }

  const pts =
    kind === "star" ? starPoints(R, cx, cy)
    : kind === "hexagon" ? hexPoints(R, cx, cy)
    : crescentPoints(R, cx, cy);

  beginShape();
  for (let i = 0; i < pts.length; i++) vertex(pts[i][0], pts[i][1]);
  endShape(CLOSE);
}

// ============================================================
//  绘制柔光层
//  圆形沿用原来的 5 层同心圆（叠出柔和渐变）；
//  其它形状改成「圆形柔光晕 + 一层形状本体」，
//  因为形状同心缩放会变成一圈圈"同心星环"，很难看。
// ============================================================
const SHAPE_SCALE = { circle: 1, star: 1, crescent: 1, hexagon: 1, clover: 0.72 };
const SHAPE_ALPHA = { circle: 1, star: 1, crescent: 1, hexagon: 1, clover: 0.5 };

const CIRCLE_LAYERS = [
  { k: 3.0, a: 10, rgb: [255, 240, 200] },
  { k: 2.0, a: 16, rgb: [255, 244, 208] },
  { k: 1.35, a: 22, rgb: [255, 248, 220] },
  { k: 0.85, a: 30, rgb: [255, 250, 232] },
  { k: 0.45, a: 40, rgb: [255, 252, 240] },
];

const HALO_LAYERS = [
  { k: 3.0, a: 6, rgb: [255, 236, 192] },
  { k: 2.3, a: 8, rgb: [255, 238, 196] },
  { k: 1.75, a: 10, rgb: [255, 242, 202] },
  { k: 1.35, a: 12, rgb: [255, 246, 210] },
  { k: 1.0, a: 15, rgb: [255, 248, 222] },
  { k: 0.72, a: 18, rgb: [255, 250, 232] },
  { k: 0.5, a: 22, rgb: [255, 252, 240] },
];

function drawLight(power) {
  noStroke();

  if (currentShape === "circle") {
    for (let i = 0; i < CIRCLE_LAYERS.length; i++) {
      const L = CIRCLE_LAYERS[i];
      fill(L.rgb[0], L.rgb[1], L.rgb[2], L.a * power * 0.45);
      ellipse(lightX, lightY, lightRadius * L.k * 1.15);
    }
    return;
  }

  const s = SHAPE_SCALE[currentShape] || 1;
  const dim = SHAPE_ALPHA[currentShape] || 1;

  // 柔光晕
  const haloScale = currentShape === "clover" ? 0.78 : 1;
  for (let i = 0; i < HALO_LAYERS.length; i++) {
    const L = HALO_LAYERS[i];
    fill(L.rgb[0], L.rgb[1], L.rgb[2], L.a * power);
    ellipse(lightX, lightY, lightRadius * L.k * haloScale * 2);
  }

  // 形状本体
  drawShape(currentShape, lightX, lightY, lightRadius * 0.85 * s, [255, 246, 214], 44 * power * dim);
  drawShape(currentShape, lightX, lightY, lightRadius * 0.48 * s, [255, 252, 238], 32 * power * dim);
}

// ============================================================
//  光痕：指一指时在地面留下的淡淡印记，会自己化开
// ============================================================
function spawnImprint() {
  const now = performance.now();
  if (now - lastImprintAt < IMPRINT_GAP_MS) return;
  const last = imprints.length ? imprints[imprints.length - 1] : null;
  if (last && Math.hypot(lightX - last.x, lightY - last.y) < IMPRINT_MIN_DIST) return;

  imprints.push({
    x: lightX,
    y: lightY,
    r: Math.min(70, Math.max(12, lightRadius * 0.18)),
    born: now,
    shape: currentShape,
  });
  if (imprints.length > IMPRINT_MAX) imprints.shift();
  lastImprintAt = now;
}

function drawImprints() {
  const now = performance.now();
  for (let i = imprints.length - 1; i >= 0; i--) {
    const im = imprints[i];
    const age = now - im.born;
    if (age > IMPRINT_LIFE) {
      imprints.splice(i, 1);
      continue;
    }
    const k = 1 - age / IMPRINT_LIFE;
    const a = 24 * k * k;
    // 两层：外圈更淡、里圈稍实，边缘不至于像贴了一张圆片
    drawShape(im.shape, im.x, im.y, im.r * 1.5, [255, 236, 194], a * 0.35);
    drawShape(im.shape, im.x, im.y, im.r * 0.8, [255, 244, 210], a * 0.9);
  }
}

function updateTrail() {
  if (!handPresent || currentGesture !== "Pointing_Up") return;
  spawnImprint();
}

// ============================================================
//  背景底色：在深色之间平滑过渡
// ============================================================
function updateBackground() {
  for (let i = 0; i < 3; i++) {
    bgCurrent[i] += (bgTarget[i] - bgCurrent[i]) * 0.07;
  }
  background(bgCurrent[0], bgCurrent[1], bgCurrent[2]);
}

function cycleBackground() {
  bgIndex = (bgIndex + 1) % BG_PALETTE.length;
  if (!cloverActive) {
    bgTarget = BG_PALETTE[bgIndex].c.slice();
  }
  toast("背景 · " + BG_PALETTE[bgIndex].name);
}

// ============================================================
//  形状切换（比赞触发；S 键也能手动试）
// ============================================================
function switchShape(force) {
  const now = performance.now();
  if (!force && now - lastShapeSwitchAt < 450) return;
  lastShapeSwitchAt = now;

  const pool = SHAPE_LIST.filter((s) => s !== currentShape && s !== "clover");
  let next = pool[Math.floor(Math.random() * pool.length)];
  if (currentShape !== "clover" && Math.random() < CLOVER_CHANCE) next = "clover";

  currentShape = next;
  cloverActive = currentShape === "clover";
  bgTarget = (cloverActive ? CLOVER_BG : BG_PALETTE[bgIndex].c).slice();
  Music.play(currentMood());

  toast(
    cloverActive
      ? "四叶草 · 好运！"
      : "光斑 · " + SHAPE_LABELS[currentShape]
  );
}

// ============================================================
//  画布上的浮动提示
// ============================================================
// 小粒子：给浮动提示一点"撒出来"的感觉
let sparkles = [];

function emitSparkles(x, y, spread, color, n) {
  for (let i = 0; i < n; i++) {
    sparkles.push({
      x: x + random(-spread, spread),
      y: y + random(-6, 6),
      vx: random(-0.5, 0.5),
      vy: random(-1.5, -0.25),
      born: performance.now(),
      life: random(700, 1400),
      s: random(0.8, 2.2),
      color: color || [255, 236, 190],
    });
  }
}

function drawSparkles(now) {
  for (let i = sparkles.length - 1; i >= 0; i--) {
    const s = sparkles[i];
    const age = now - s.born;
    if (age > s.life) {
      sparkles.splice(i, 1);
      continue;
    }
    s.x += s.vx;
    s.y += s.vy;
    s.vy += 0.012;
    const k = 1 - age / s.life;
    fill(s.color[0], s.color[1], s.color[2], 160 * k);
    circle(s.x, s.y, s.s * (0.6 + k * 0.8));
  }
}

function toast(text) {
  toastText = text;
  toastUntil = performance.now() + 1500;
  emitSparkles(width / 2, height - 64, 92, [255, 236, 190], 18);
}

function drawToast() {
  const now = performance.now();
  blendMode(ADD);
  noStroke();
  drawSparkles(now);
  blendMode(BLEND);
  if (now >= toastUntil) return;
  const k = Math.min(1, (toastUntil - now) / 400);
  push();
  textAlign(CENTER, CENTER);
  textSize(15);
  noStroke();
  fill(255, 240, 200, 230 * k);
  text(toastText, width / 2, height - 64);
  pop();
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
  initObjects(); initSpecials();
  lightX = targetX = width / 2;
  lightY = targetY = height / 2;
}
