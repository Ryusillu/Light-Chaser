// ============================================================
//  Music —— 程序化背景音乐（Web Audio 实时合成，不需要任何音频文件）
//
//  这一版改成古埃及风格：Hijaz / 双和声调式、乌德琴拨弦、
//  奈伊笛、手鼓（doum / tek）。五段情绪对应五个板块：
//    main     主界面：慢速乌德 + 奈伊 + 稀疏手鼓
//    sand     流沙：更低更空，风声明显
//    kaleido  万花筒：快速的卡农琴分解和弦
//    catch    抓光点：林子里的鸟叫 + 落叶声
//    clover   四叶草彩蛋：明亮、上扬
// ============================================================
const Music = (() => {
  let ctx = null;
  let master = null;
  let reverb = null;
  let convolver = null;
  let noiseGain = null;
  let noiseFilter = null;
  let timer = null;

  let moodName = "main";
  let mood = null;
  let step = 0;
  let nextTime = 0;
  let muted = false;
  let started = false;
  let volume = 0.7; // 0~1，由设置面板控制

  const MASTER = 0.18;

  // 埃及调式：Hijaz（1 b2 3 4 5 b6 7）最像"中东 / 古埃及"味道
  const HIJAZ = [0, 1, 4, 5, 7, 8, 10];
  const DOUBLE_HARMONIC = [0, 1, 4, 5, 7, 8, 11];
  const NILE = [0, 2, 4, 5, 7, 9];

  const MOODS = {
    main: {
      bpm: 62, root: 50,
      scale: HIJAZ,
      pad: [-12, 0, 7],
      oudProb: 0.12, neyProb: 0.06, bellProb: 0.03,
      doum: [0, 8], tek: [4, 12],
      filter: 1400, noise: 0.008, chirpProb: 0,
    },
    sand: {
      bpm: 50, root: 45,
      scale: HIJAZ,
      pad: [-12, 0, 5],
      oudProb: 0.05, neyProb: 0.09, bellProb: 0.02,
      doum: [0, 10], tek: [],
      filter: 880, noise: 0.06, chirpProb: 0,
    },
    kaleido: {
      bpm: 84, root: 64,
      scale: DOUBLE_HARMONIC,
      pad: [-12, 0, 4, 7],
      oudProb: 0.32, neyProb: 0.02, bellProb: 0.07,
      doum: [0, 8], tek: [4, 6, 12, 14],
      filter: 2600, noise: 0.006, chirpProb: 0,
    },
    catch: {
      bpm: 96, root: 55,
      scale: NILE,
      pad: [-12, 0, 7],
      oudProb: 0.16, neyProb: 0.04, bellProb: 0.05,
      doum: [0, 8], tek: [4, 12],
      filter: 2000, noise: 0.022, chirpProb: 0.09,
    },
    clover: {
      bpm: 108, root: 60,
      scale: NILE,
      pad: [-12, 0, 4, 7],
      oudProb: 0.28, neyProb: 0.05, bellProb: 0.08,
      doum: [0, 8], tek: [4, 6, 12, 14],
      filter: 2900, noise: 0.006, chirpProb: 0,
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

  // 风声 / 树叶声：一段循环的低通白噪声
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
    noiseFilter.Q.value = 0.7;

    noiseGain = ctx.createGain();
    noiseGain.gain.value = 0;

    src.connect(noiseFilter);
    noiseFilter.connect(noiseGain);
    noiseGain.connect(master);
    src.start();
  }

  function init() {
    if (ctx) return;
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) return;

    ctx = new AC();

    master = ctx.createGain();
    master.gain.value = 0;
    master.connect(ctx.destination);

    convolver = ctx.createConvolver();
    convolver.buffer = makeImpulse(3.2, 2.6);
    reverb = ctx.createGain();
    reverb.gain.value = 0.5;
    reverb.connect(convolver);
    convolver.connect(master);

    makeNoise();

    mood = MOODS[moodName];
    nextTime = ctx.currentTime + 0.15;
    step = 0;
    timer = setInterval(scheduler, 120);
    started = true;

    master.gain.setTargetAtTime(muted ? 0 : MASTER * volume, ctx.currentTime, 2.2);
    noiseGain.gain.setTargetAtTime(mood.noise * (muted ? 0 : 1), ctx.currentTime, 2.0);
  }

  // ---------- 音色 ----------

  // 低音持续音（像弓弦 / 底鼓之前的铺底）
  function pad(note, t, dur, gain) {
    const f = mtof(note);
    const env = ctx.createGain();
    env.gain.setValueAtTime(0.0001, t);
    env.gain.linearRampToValueAtTime(gain, t + Math.min(1.8, dur * 0.3));
    env.gain.linearRampToValueAtTime(0.0001, t + dur);

    const filt = ctx.createBiquadFilter();
    filt.type = "lowpass";
    filt.frequency.value = mood.filter;
    filt.Q.value = 0.5;

    for (let i = 0; i < 3; i++) {
      const o = ctx.createOscillator();
      o.type = i === 2 ? "sine" : "triangle";
      o.frequency.value = f;
      o.detune.value = (i - 1) * 5;
      o.connect(filt);
      o.start(t);
      o.stop(t + dur + 0.1);
    }
    filt.connect(env);
    env.connect(master);
    env.connect(reverb);
  }

  // 乌德琴 / 卡农琴：短促的拨弦
  function oud(note, t, gain) {
    const f = mtof(note);
    const env = ctx.createGain();
    env.gain.setValueAtTime(0.0001, t);
    env.gain.linearRampToValueAtTime(gain, t + 0.008);
    env.gain.exponentialRampToValueAtTime(0.0001, t + 0.7);

    const filt = ctx.createBiquadFilter();
    filt.type = "lowpass";
    filt.frequency.setValueAtTime(3600, t);
    filt.frequency.exponentialRampToValueAtTime(900, t + 0.5);

    for (let i = 0; i < 2; i++) {
      const o = ctx.createOscillator();
      o.type = "triangle";
      o.frequency.value = f;
      o.detune.value = i === 0 ? -4 : 5;
      o.connect(filt);
      o.start(t);
      o.stop(t + 0.75);
    }
    filt.connect(env);
    env.connect(master);
    env.connect(reverb);
  }

  // 奈伊笛：带气声的长音
  function ney(note, t, dur, gain) {
    const f = mtof(note);
    const env = ctx.createGain();
    env.gain.setValueAtTime(0.0001, t);
    env.gain.linearRampToValueAtTime(gain, t + 0.35);
    env.gain.linearRampToValueAtTime(0.0001, t + dur);

    const o = ctx.createOscillator();
    o.type = "sine";
    o.frequency.setValueAtTime(f * 0.995, t);
    o.frequency.linearRampToValueAtTime(f, t + 0.4);

    // 轻微颤音
    const lfo = ctx.createOscillator();
    lfo.frequency.value = 4.6;
    const lfoGain = ctx.createGain();
    lfoGain.gain.value = f * 0.006;
    lfo.connect(lfoGain);
    lfoGain.connect(o.frequency);

    // 气声
    const breath = ctx.createGain();
    breath.gain.value = 0.012;

    o.connect(env);
    env.connect(master);
    env.connect(reverb);

    o.start(t); lfo.start(t);
    o.stop(t + dur + 0.05); lfo.stop(t + dur + 0.05);
  }

  function bell(note, t) {
    const f = mtof(note);
    const env = ctx.createGain();
    env.gain.setValueAtTime(0.0001, t);
    env.gain.linearRampToValueAtTime(0.07, t + 0.01);
    env.gain.exponentialRampToValueAtTime(0.0001, t + 2.2);

    const o = ctx.createOscillator();
    o.type = "sine";
    o.frequency.value = f;

    const o2 = ctx.createOscillator();
    o2.type = "sine";
    o2.frequency.value = f * 2.005;
    const h = ctx.createGain();
    h.gain.value = 0.2;

    o.connect(env);
    o2.connect(h);
    h.connect(env);
    env.connect(master);
    env.connect(reverb);

    o.start(t); o2.start(t);
    o.stop(t + 2.3); o2.stop(t + 2.3);
  }

  // 手鼓：doum 低沉，tek 清脆
  function doum(t) {
    const o = ctx.createOscillator();
    o.type = "sine";
    o.frequency.setValueAtTime(78, t);
    o.frequency.exponentialRampToValueAtTime(46, t + 0.28);

    const env = ctx.createGain();
    env.gain.setValueAtTime(0.0001, t);
    env.gain.linearRampToValueAtTime(0.22, t + 0.008);
    env.gain.exponentialRampToValueAtTime(0.0001, t + 0.34);

    o.connect(env);
    env.connect(master);
    o.start(t);
    o.stop(t + 0.4);
  }

  function tek(t) {
    const len = Math.floor(ctx.sampleRate * 0.06);
    const buf = ctx.createBuffer(1, len, ctx.sampleRate);
    const d = buf.getChannelData(0);
    for (let i = 0; i < len; i++) d[i] = (Math.random() * 2 - 1) * (1 - i / len);

    const src = ctx.createBufferSource();
    src.buffer = buf;

    const filt = ctx.createBiquadFilter();
    filt.type = "bandpass";
    filt.frequency.value = 1900;
    filt.Q.value = 1.2;

    const env = ctx.createGain();
    env.gain.value = 0.12;

    src.connect(filt);
    filt.connect(env);
    env.connect(master);
    src.start(t);
  }

  // 鸟叫：两三个快速的滑音
  function chirp(t) {
    const base = 2200 + Math.random() * 900;
    const notes = 2 + Math.floor(Math.random() * 2);
    for (let i = 0; i < notes; i++) {
      const start = t + i * 0.075;
      const o = ctx.createOscillator();
      o.type = "sine";
      o.frequency.setValueAtTime(base, start);
      o.frequency.exponentialRampToValueAtTime(base * 1.35, start + 0.05);

      const env = ctx.createGain();
      env.gain.setValueAtTime(0.0001, start);
      env.gain.linearRampToValueAtTime(0.035, start + 0.006);
      env.gain.exponentialRampToValueAtTime(0.0001, start + 0.07);

      o.connect(env);
      env.connect(master);
      o.start(start);
      o.stop(start + 0.09);
    }
  }

  // ---------- 调度 ----------
  function scheduler() {
    if (!ctx) return;
    const m = mood;
    const stepDur = 60 / m.bpm / 4;
    while (nextTime < ctx.currentTime + 0.6) {
      playStep(step, nextTime, m, stepDur);
      nextTime += stepDur;
      step++;
    }
  }

  function playStep(s, t, m, stepDur) {
    const bar = s % 16;

    if (bar === 0) {
      for (let i = 0; i < m.pad.length; i++) {
        pad(m.root + m.pad[i], t, stepDur * 26, 0.042);
      }
    }
    if (bar === 0 || bar === 10) {
      pad(m.root - 24, t, stepDur * 12, 0.045);
    }

    if (m.doum.indexOf(bar) >= 0) doum(t);
    if (m.tek.indexOf(bar) >= 0) tek(t);

    if (Math.random() < m.oudProb) {
      const n = m.root + m.scale[Math.floor(Math.random() * m.scale.length)] + (Math.random() < 0.4 ? 12 : 0);
      oud(n, t + 0.005, 0.055);
    }
    if (Math.random() < m.neyProb) {
      const n = m.root + m.scale[Math.floor(Math.random() * m.scale.length)] + 12;
      ney(n, t, stepDur * 10, 0.05);
    }
    if (Math.random() < m.bellProb) {
      const n = m.root + m.scale[Math.floor(Math.random() * m.scale.length)] + 12;
      bell(n, t + 0.01);
    }
    if (m.chirpProb && Math.random() < m.chirpProb) {
      chirp(t);
    }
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
      const now = ctx.currentTime;
      master.gain.cancelScheduledValues(now);
      master.gain.setTargetAtTime(0, now, 0.22);
      if (noiseGain) noiseGain.gain.setTargetAtTime(0, now, 0.2);

      setTimeout(() => {
        if (!ctx) return;
        mood = MOODS[moodName];
        const t = ctx.currentTime;
        master.gain.cancelScheduledValues(t);
        master.gain.setTargetAtTime(muted ? 0 : MASTER * volume, t, 0.5);
        if (noiseGain) noiseGain.gain.setTargetAtTime(mood.noise * (muted ? 0 : 1), t, 0.6);
        if (noiseFilter) noiseFilter.frequency.setTargetAtTime(mood.noise > 0.03 ? 620 : 420, t, 1.2);
      }, 450);
    },
    toggleMute() {
      muted = !muted;
      if (ctx) {
        const t = ctx.currentTime;
        master.gain.cancelScheduledValues(t);
        master.gain.setTargetAtTime(muted ? 0 : MASTER * volume, t, 0.15);
        if (noiseGain) noiseGain.gain.setTargetAtTime(muted ? 0 : mood.noise, t, 0.2);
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
      if (ctx && !muted) {
        master.gain.setTargetAtTime(MASTER * volume, ctx.currentTime, 0.08);
      }
    },
    getVolume() {
      return volume;
    },
    getContext() {
      return ctx;
    },
  };
})();

// ============================================================
//  Sfx —— 几个很短的音效：点击 / 抓取 / 擦沙 / 解锁
//  刻意做得很轻，不抢背景音乐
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
