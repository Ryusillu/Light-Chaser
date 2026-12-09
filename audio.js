// ============================================================
//  Music —— 程序化背景音乐（Web Audio 实时合成，无音频文件）
//
//  这一版按"笛子 + 框鼓"重写：
//    · 笛声（奈伊）是主角：正弦 + 谐波 + 颤音 + 气声
//    · 低音只用纯正弦做持续 drone（不再用锯齿波，避免拍频嗡鸣）
//    · 框鼓：doum 是 100Hz 左右的短鼓皮，tek 是高一点的鼓边
//    · 混响收敛一些，避免糊成一片
// ============================================================
const Music = (() => {
  let ctx = null;
  let master = null;
  let reverb = null;
  let convolver = null;

  let droneGain = null;
  let droneFilter = null;
  let droneOscs = [];

  let noiseGain = null;
  let noiseFilter = null;
  let analyser = null;

  let timer = null;
  let moodName = "main";
  let mood = null;
  let step = 0;
  let nextTime = 0;
  let muted = false;
  let started = false;
  let volume = 0.75;

  const MASTER = 1.0;

  // 埃及调式
  const HIJAZ = [0, 1, 4, 5, 7, 8, 10];
  const DOUBLE_HARMONIC = [0, 1, 4, 5, 7, 8, 11];
  const NILE = [0, 2, 4, 5, 7, 9];

  const MOODS = {
    // 启动页：和主界面同一套，但更轻
    lobby: {
      bpm: 52, root: 50,
      scale: HIJAZ,
      chord: [-12, 0, 7],
      phrase: [
        { at: 0, deg: 0, len: 9 },
        { at: 9, deg: 1, len: 5 },
        { at: 14, deg: 2, len: 7 },
        { at: 21, deg: 3, len: 11 },
      ],
      oudProb: 0.015, perc: { doum: [0, 16], tek: [24] },
      filter: 1800, noise: 0.005, chirpProb: 0, gain: 0.42,
    },
    main: {
      bpm: 52, root: 50,
      scale: HIJAZ,
      chord: [-12, 0, 7],
      phrase: [
        { at: 0, deg: 0, len: 9 },
        { at: 9, deg: 1, len: 5 },
        { at: 14, deg: 2, len: 7 },
        { at: 21, deg: 3, len: 11 },
      ],
      oudProb: 0.02, perc: { doum: [0, 16], tek: [8, 24] },
      filter: 1800, noise: 0.006, chirpProb: 0,
    },
    sand: {
      bpm: 46, root: 45,
      scale: HIJAZ,
      chord: [-12, 0, 5],
      phrase: [
        { at: 0, deg: 0, len: 13 },
        { at: 13, deg: 5, oct: -1, len: 9 },
        { at: 22, deg: 2, len: 10 },
      ],
      oudProb: 0.015, perc: { doum: [0], tek: [16] },
      filter: 1300, noise: 0.05, chirpProb: 0, gain: 0.85,
    },
    kaleido: {
      bpm: 58, root: 60,
      scale: DOUBLE_HARMONIC,
      chord: [-12, 0, 7],
      phrase: [
        { at: 0, deg: 2, len: 8 },
        { at: 8, deg: 3, len: 6 },
        { at: 14, deg: 4, len: 10 },
        { at: 24, deg: 1, len: 8 },
      ],
      oudProb: 0.02, perc: { doum: [0, 16], tek: [8, 24] },
      filter: 2400, noise: 0.005, chirpProb: 0, gain: 0.55,
    },
    catch: {
      bpm: 68, root: 55,
      scale: NILE,
      chord: [-12, 0, 7],
      phrase: [
        { at: 0, deg: 2, len: 7 },
        { at: 7, deg: 4, len: 6 },
        { at: 13, deg: 3, len: 8 },
        { at: 21, deg: 1, len: 7 },
      ],
      oudProb: 0.03, perc: { doum: [0, 16], tek: [8, 24] },
      filter: 1900, noise: 0.025, chirpProb: 0.04, gain: 0.75,
    },
    water: {
      bpm: 48, root: 48,
      scale: HIJAZ,
      chord: [-12, 0, 5],
      phrase: [
        { at: 0, deg: 2, len: 10 },
        { at: 10, deg: 4, len: 7 },
        { at: 18, deg: 3, len: 9 },
      ],
      oudProb: 0.02, perc: { doum: [0], tek: [16] },
      filter: 1600, noise: 0.03, chirpProb: 0, gain: 0.8,
    },
    sound: {
      bpm: 60, root: 57,
      scale: HIJAZ,
      chord: [-12, 0, 7],
      phrase: [
        { at: 0, deg: 0, len: 8 },
        { at: 8, deg: 2, len: 6 },
        { at: 15, deg: 4, len: 10 },
        { at: 26, deg: 1, len: 6 },
      ],
      oudProb: 0.03, perc: { doum: [0, 16], tek: [8, 24] },
      filter: 2100, noise: 0.008, chirpProb: 0.06, gain: 0.8,
    },
    stone: {
      bpm: 42, root: 43,
      scale: HIJAZ,
      chord: [-12, 0, 5],
      phrase: [
        { at: 0, deg: 0, len: 14 },
        { at: 14, deg: 3, len: 10 },
        { at: 25, deg: 1, len: 7 },
      ],
      oudProb: 0.015, perc: { doum: [0, 16], tek: [] },
      filter: 1200, noise: 0.012, chirpProb: 0, gain: 0.85,
    },
    cloud: {
      bpm: 54, root: 55,
      scale: NILE,
      chord: [-12, 0, 7],
      phrase: [
        { at: 0, deg: 3, len: 9 },
        { at: 9, deg: 4, len: 7 },
        { at: 17, deg: 2, len: 11 },
      ],
      oudProb: 0.01, perc: { doum: [0], tek: [24] },
      filter: 2000, noise: 0.04, chirpProb: 0.02, gain: 0.75,
    },
    clover: {
      bpm: 78, root: 60,
      scale: NILE,
      chord: [-12, 0, 4],
      phrase: [
        { at: 0, deg: 0, len: 6 },
        { at: 6, deg: 2, len: 5 },
        { at: 11, deg: 1, len: 5 },
        { at: 16, deg: 4, len: 9 },
        { at: 25, deg: 2, len: 7 },
      ],
      oudProb: 0.05, perc: { doum: [0, 8, 16, 24], tek: [4, 12, 20, 28] },
      filter: 2600, noise: 0.005, chirpProb: 0.02, gain: 0.6,
    },
  };

  const mtof = (n) => 440 * Math.pow(2, (n - 69) / 12);

  function makeImpulse(seconds, decay) {
    const rate = ctx.sampleRate;
    const len = Math.floor(rate * seconds);
    const buf = ctx.createBuffer(2, len, rate);
    for (let ch = 0; ch < 2; ch++) {
      const data = buf.getChannelData(ch);
      for (let i = 0; i < len; i++) {
        data[i] = (Math.random() * 2 - 1) * Math.pow(1 - i / len, decay);
      }
    }
    return buf;
  }

  function makeNoise() {
    const rate = ctx.sampleRate;
    const len = rate * 4;
    const buf = ctx.createBuffer(1, len, rate);
    const data = buf.getChannelData(0);
    let last = 0;
    for (let i = 0; i < len; i++) {
      last = last * 0.97 + (Math.random() * 2 - 1) * 0.03;
      data[i] = last * 3;
    }
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.loop = true;

    noiseFilter = ctx.createBiquadFilter();
    noiseFilter.type = "bandpass";
    noiseFilter.frequency.value = 420;
    noiseFilter.Q.value = 0.6;

    noiseGain = ctx.createGain();
    noiseGain.gain.value = 0;

    src.connect(noiseFilter);
    noiseFilter.connect(noiseGain);
    noiseGain.connect(master);
    src.start();
  }

  // 持续低音：纯正弦，避免锯齿波的低频拍频
  function makeDrone() {
    droneFilter = ctx.createBiquadFilter();
    droneFilter.type = "lowpass";
    droneFilter.frequency.value = 800;
    droneFilter.Q.value = 0.4;

    droneGain = ctx.createGain();
    droneGain.gain.value = 0;

    droneOscs = [];
    for (let i = 0; i < 3; i++) {
      const o = ctx.createOscillator();
      o.type = "sine";
      o.detune.value = (i - 1) * 6;
      o.connect(droneFilter);
      o.start();
      droneOscs.push(o);
    }

    // 呼吸般的音量起伏
    const lfo = ctx.createOscillator();
    lfo.frequency.value = 0.08;
    const lfoGain = ctx.createGain();
    lfoGain.gain.value = 0.25;
    lfo.connect(lfoGain);
    lfoGain.connect(droneGain.gain);
    lfo.start();

    droneFilter.connect(droneGain);
    droneGain.connect(master);
    droneGain.connect(reverb);
  }

  function moodGain() {
    return mood && mood.gain ? mood.gain : 1;
  }

  function init() {
    if (ctx) return;
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) return;

    ctx = new AC();

    master = ctx.createGain();
    master.gain.value = 0;

    const comp = ctx.createDynamicsCompressor();
    comp.threshold.value = -12;
    comp.knee.value = 12;
    comp.ratio.value = 3;
    comp.attack.value = 0.006;
    comp.release.value = 0.3;

    // 切掉 45Hz 以下，避免低频轰隆
    const hp = ctx.createBiquadFilter();
    hp.type = "highpass";
    hp.frequency.value = 45;
    hp.Q.value = 0.7;

    master.connect(hp);
    hp.connect(comp);
    comp.connect(ctx.destination);

    convolver = ctx.createConvolver();
    convolver.buffer = makeImpulse(3.2, 2.4);
    reverb = ctx.createGain();
    reverb.gain.value = 0.5;
    reverb.connect(convolver);
    convolver.connect(master);

    makeNoise();
    makeDrone();

    analyser = ctx.createAnalyser();
    analyser.fftSize = 2048;
    master.connect(analyser);

    mood = MOODS[moodName];
    setDroneTo(mood, true, 0.5);
    nextTime = ctx.currentTime + 0.2;
    step = 0;
    timer = setInterval(scheduler, 120);
    started = true;

    master.gain.setTargetAtTime(muted ? 0 : MASTER * volume * moodGain(), ctx.currentTime, 1.6);
    droneGain.gain.setTargetAtTime(0.14 * volume * moodGain(), ctx.currentTime, 3);
    noiseGain.gain.setTargetAtTime(mood.noise * (muted ? 0 : 1), ctx.currentTime, 2.0);
  }

  // 换板块时低音滑过去，不断开
  function setDroneTo(m, immediate, when) {
    const t = ctx.currentTime + (when || 0);
    const base = mtof(m.root - 12);
    const freqs = [base, base * 1.5, base * 2];
    for (let i = 0; i < droneOscs.length; i++) {
      if (immediate) droneOscs[i].frequency.setValueAtTime(freqs[i], t);
      else droneOscs[i].frequency.setTargetAtTime(freqs[i], t, 1.8);
    }
    if (droneFilter) droneFilter.frequency.setTargetAtTime(m.filter * 0.55, t, 1.8);
  }

  // ---------- 音色 ----------

  function pad(note, t, dur, gain) {
    const f = mtof(note);
    const env = ctx.createGain();
    env.gain.setValueAtTime(0.0001, t);
    env.gain.linearRampToValueAtTime(gain, t + Math.min(2.2, dur * 0.25));
    env.gain.linearRampToValueAtTime(0.0001, t + dur);

    const filt = ctx.createBiquadFilter();
    filt.type = "lowpass";
    filt.frequency.value = mood.filter;
    filt.Q.value = 0.3;

    for (let i = 0; i < 2; i++) {
      const o = ctx.createOscillator();
      o.type = "triangle";
      o.frequency.value = f;
      o.detune.value = (i - 0.5) * 8;
      o.connect(filt);
      o.start(t);
      o.stop(t + dur + 0.1);
    }
    filt.connect(env);
    env.connect(master);
    env.connect(reverb);
  }

  // 奈伊笛：主角
  function ney(note, t, dur, gain) {
    const f = mtof(note);

    const env = ctx.createGain();
    env.gain.setValueAtTime(0.0001, t);
    env.gain.linearRampToValueAtTime(gain, t + 0.4);
    env.gain.setValueAtTime(gain, t + Math.max(0.5, dur - 0.9));
    env.gain.linearRampToValueAtTime(0.0001, t + dur);

    const o = ctx.createOscillator();
    o.type = "sine";
    o.frequency.setValueAtTime(f * 0.99, t);
    o.frequency.setTargetAtTime(f, t + 0.03, 0.3);

    // 二次谐波，让笛声有点"芯"
    const o2 = ctx.createOscillator();
    o2.type = "sine";
    o2.frequency.value = f * 2;
    const h = ctx.createGain();
    h.gain.value = 0.12;

    // 颤音
    const lfo = ctx.createOscillator();
    lfo.frequency.value = 4.2;
    const lfoGain = ctx.createGain();
    lfoGain.gain.value = f * 0.006;
    lfo.connect(lfoGain);
    lfoGain.connect(o.frequency);
    lfoGain.connect(o2.frequency);

    // 气声
    const len = Math.floor(ctx.sampleRate * Math.min(1.2, dur));
    const buf = ctx.createBuffer(1, len, ctx.sampleRate);
    const d = buf.getChannelData(0);
    for (let i = 0; i < len; i++) d[i] = Math.random() * 2 - 1;
    const breath = ctx.createBufferSource();
    breath.buffer = buf;
    const bFilter = ctx.createBiquadFilter();
    bFilter.type = "bandpass";
    bFilter.frequency.value = f * 2.4;
    bFilter.Q.value = 2;
    const bGain = ctx.createGain();
    bGain.gain.value = 0.012;
    breath.connect(bFilter);
    bFilter.connect(bGain);
    bGain.connect(master);
    bGain.connect(reverb);
    breath.start(t);

    o.connect(env);
    o2.connect(h);
    h.connect(env);
    env.connect(master);
    env.connect(reverb);

    o.start(t); o2.start(t); lfo.start(t);
    o.stop(t + dur + 0.1); o2.stop(t + dur + 0.1); lfo.stop(t + dur + 0.1);
  }

  // 乌德琴：只做点缀
  function oud(note, t, gain) {
    const f = mtof(note);
    const env = ctx.createGain();
    env.gain.setValueAtTime(0.0001, t);
    env.gain.linearRampToValueAtTime(gain, t + 0.012);
    env.gain.exponentialRampToValueAtTime(0.0001, t + 1.2);

    const filt = ctx.createBiquadFilter();
    filt.type = "lowpass";
    filt.frequency.setValueAtTime(2400, t);
    filt.frequency.exponentialRampToValueAtTime(900, t + 0.9);

    for (let i = 0; i < 2; i++) {
      const o = ctx.createOscillator();
      o.type = "triangle";
      o.frequency.value = f;
      o.detune.value = i === 0 ? -4 : 5;
      o.connect(filt);
      o.start(t);
      o.stop(t + 1.3);
    }
    filt.connect(env);
    env.connect(master);
    env.connect(reverb);
  }

  // 框鼓：doum 是鼓面（100Hz 左右，短促），tek 是鼓边（高频噪声）
  function doum(t, gain) {
    const o = ctx.createOscillator();
    o.type = "sine";
    o.frequency.setValueAtTime(108, t);
    o.frequency.exponentialRampToValueAtTime(84, t + 0.09);

    const env = ctx.createGain();
    env.gain.setValueAtTime(0.0001, t);
    env.gain.linearRampToValueAtTime(gain, t + 0.006);
    env.gain.exponentialRampToValueAtTime(0.0001, t + 0.22);

    o.connect(env);
    env.connect(master);
    o.start(t);
    o.stop(t + 0.26);

    // 鼓皮的"啪"
    const len = Math.floor(ctx.sampleRate * 0.03);
    const buf = ctx.createBuffer(1, len, ctx.sampleRate);
    const d = buf.getChannelData(0);
    for (let i = 0; i < len; i++) d[i] = (Math.random() * 2 - 1) * (1 - i / len);
    const src = ctx.createBufferSource();
    src.buffer = buf;
    const f2 = ctx.createBiquadFilter();
    f2.type = "bandpass";
    f2.frequency.value = 700;
    f2.Q.value = 1;
    const g2 = ctx.createGain();
    g2.gain.value = gain * 0.5;
    src.connect(f2);
    f2.connect(g2);
    g2.connect(master);
    src.start(t);
  }

  function tek(t, gain) {
    const len = Math.floor(ctx.sampleRate * 0.05);
    const buf = ctx.createBuffer(1, len, ctx.sampleRate);
    const d = buf.getChannelData(0);
    for (let i = 0; i < len; i++) d[i] = (Math.random() * 2 - 1) * Math.pow(1 - i / len, 2);

    const src = ctx.createBufferSource();
    src.buffer = buf;

    const filt = ctx.createBiquadFilter();
    filt.type = "bandpass";
    filt.frequency.value = 2600;
    filt.Q.value = 1.4;

    const env = ctx.createGain();
    env.gain.value = gain;

    src.connect(filt);
    filt.connect(env);
    env.connect(master);
    env.connect(reverb);
    src.start(t);
  }

  function chirp(t) {
    const base = 2200 + Math.random() * 900;
    for (let i = 0; i < 2; i++) {
      const start = t + i * 0.08;
      const o = ctx.createOscillator();
      o.type = "sine";
      o.frequency.setValueAtTime(base, start);
      o.frequency.exponentialRampToValueAtTime(base * 1.3, start + 0.05);

      const env = ctx.createGain();
      env.gain.setValueAtTime(0.0001, start);
      env.gain.linearRampToValueAtTime(0.022, start + 0.008);
      env.gain.exponentialRampToValueAtTime(0.0001, start + 0.08);

      o.connect(env);
      env.connect(master);
      o.start(start);
      o.stop(start + 0.1);
    }
  }

  // ---------- 调度 ----------
  function scheduler() {
    if (!ctx) return;
    while (nextTime < ctx.currentTime + 0.9) {
      playStep(step, nextTime, mood);
      nextTime += 60 / mood.bpm / 4;
      step++;
    }
  }

  function playStep(s, t, m) {
    const stepDur = 60 / m.bpm / 4;
    const bar = s % 32;

    if (bar === 0) {
      for (let i = 0; i < m.chord.length; i++) {
        pad(m.root + m.chord[i], t, stepDur * 70, 0.026);
      }
    }

    for (let i = 0; i < m.phrase.length; i++) {
      const n = m.phrase[i];
      if (n.at !== bar) continue;
      const note = m.root + (n.oct || 0) * 12 + m.scale[n.deg % m.scale.length];
      ney(note, t, n.len * stepDur * 1.05, 0.13);
    }

    if (m.perc.doum.indexOf(bar) >= 0) doum(t, 0.13);
    if (m.perc.tek.indexOf(bar) >= 0) tek(t, 0.055);

    if (Math.random() < m.oudProb) {
      const n = m.root + m.scale[Math.floor(Math.random() * m.scale.length)] + 12;
      oud(n, t + 0.02, 0.04);
    }
    if (m.chirpProb && Math.random() < m.chirpProb) chirp(t);
  }

  // ---------- 对外 ----------
  return {
    init,
    resume() {
      if (ctx && ctx.state === "suspended") ctx.resume();
    },
    play(name) {
      if (!MOODS[name]) return;
      if (!ctx) {
        moodName = name;
        return;
      }
      if (name === moodName && started) return;

      moodName = name;
      mood = MOODS[name];
      const t = ctx.currentTime;
      master.gain.cancelScheduledValues(t);
      master.gain.setTargetAtTime(
        muted ? 0 : MASTER * volume * moodGain(),
        t,
        name === "lobby" ? 0.4 : 1.6
      );
      if (droneGain) droneGain.gain.setTargetAtTime(0.14 * volume * moodGain(), t, 1.2);
      setDroneTo(mood, false, 0.2);
      if (noiseGain) noiseGain.gain.setTargetAtTime(mood.noise * (muted ? 0 : 1), ctx.currentTime, 1.2);
      if (noiseFilter) noiseFilter.frequency.setTargetAtTime(mood.noise > 0.03 ? 640 : 420, ctx.currentTime, 1.5);
    },
    toggleMute() {
      muted = !muted;
      if (ctx) {
        const t = ctx.currentTime;
        master.gain.cancelScheduledValues(t);
        master.gain.setTargetAtTime(muted ? 0 : MASTER * volume * moodGain(), t, 0.2);
        if (noiseGain) noiseGain.gain.setTargetAtTime(muted ? 0 : mood.noise, t, 0.3);
      }
      return muted;
    },
    isMuted() {
      return muted;
    },
    current() {
      return moodName;
    },
    ready() {
      return !!ctx;
    },
    state() {
      return ctx ? ctx.state : "none";
    },
    setVolume(v) {
      volume = Math.max(0, Math.min(1, v));
      if (ctx) {
        master.gain.setTargetAtTime(muted ? 0 : MASTER * volume * moodGain(), ctx.currentTime, 0.1);
        if (droneGain) droneGain.gain.setTargetAtTime(0.14 * volume * moodGain(), ctx.currentTime, 0.3);
      }
    },
    getVolume() {
      return volume;
    },
    getContext() {
      return ctx;
    },
    masterGain() {
      return master ? master.gain.value : 0;
    },
    level() {
      if (!analyser) return 0;
      const buf = new Float32Array(analyser.fftSize);
      analyser.getFloatTimeDomainData(buf);
      let sum = 0;
      for (let i = 0; i < buf.length; i++) sum += buf[i] * buf[i];
      return Math.sqrt(sum / buf.length);
    },
  };
})();

// ============================================================
//  Sfx —— 很短的音效：点击 / 抓取 / 擦沙 / 解锁
// ============================================================
const Sfx = (() => {
  let ctx = null;
  let bus = null;
  let volume = 0.7;

  function ensure() {
    if (ctx) return;
    ctx = Music.getContext();
    if (!ctx) return;
    bus = ctx.createGain();
    bus.gain.value = volume;
    bus.connect(ctx.destination);
  }

  function tone(freq, start, dur, type, gain, slideTo) {
    const o = ctx.createOscillator();
    o.type = type || "sine";
    o.frequency.setValueAtTime(freq, start);
    if (slideTo) o.frequency.exponentialRampToValueAtTime(slideTo, start + dur);

    const g = ctx.createGain();
    g.gain.setValueAtTime(0.0001, start);
    g.gain.exponentialRampToValueAtTime(gain, start + 0.012);
    g.gain.exponentialRampToValueAtTime(0.0001, start + dur);

    o.connect(g);
    g.connect(bus);
    o.start(start);
    o.stop(start + dur + 0.05);
  }

  function noise(start, dur, gain, freq) {
    const len = Math.floor(ctx.sampleRate * dur);
    const buf = ctx.createBuffer(1, len, ctx.sampleRate);
    const d = buf.getChannelData(0);
    for (let i = 0; i < len; i++) d[i] = (Math.random() * 2 - 1) * (1 - i / len);

    const src = ctx.createBufferSource();
    src.buffer = buf;

    const filt = ctx.createBiquadFilter();
    filt.type = "bandpass";
    filt.frequency.value = freq || 900;
    filt.Q.value = 0.8;

    const g = ctx.createGain();
    g.gain.value = gain;

    src.connect(filt);
    filt.connect(g);
    g.connect(bus);
    src.start(start);
  }

  function play(name) {
    ensure();
    if (!ctx || !bus || volume <= 0.001) return;
    const t = ctx.currentTime + 0.01;

    if (name === "click") {
      tone(760, t, 0.07, "sine", 0.06);
    } else if (name === "catch") {
      tone(620, t, 0.16, "sine", 0.1, 980);
      tone(980, t + 0.07, 0.14, "sine", 0.05);
    } else if (name === "stroke") {
      noise(t, 0.22, 0.1, 700);
    } else if (name === "unlock") {
      tone(523.25, t, 0.7, "sine", 0.09);
      tone(783.99, t + 0.18, 0.9, "sine", 0.06);
    }
  }

  return {
    play,
    setVolume(v) {
      volume = Math.max(0, Math.min(1, v));
      if (bus && ctx) bus.gain.setTargetAtTime(volume, ctx.currentTime, 0.05);
    },
    getVolume() {
      return volume;
    },
  };
})();
