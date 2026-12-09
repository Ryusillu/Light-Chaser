// ============================================================
//  Music —— 程序化背景音乐（Web Audio 实时合成，不需要任何音频文件）
//
//  五段情绪，对应五个板块：
//    main     主界面：暖色 pad + 稀疏铃音，慢
//    sand     流沙：低音持续 + 风噪，更空
//    kaleido  万花筒：高音区分解和弦，闪烁
//    catch    抓光点：轻快的拨弦
//    clover   四叶草彩蛋：明亮、上扬
//
//  浏览器要求先有用户手势才能出声，所以在「开启摄像头」时初始化。
//  想换成真实音乐：把 Music.play 换成 <audio> 的换源即可，接口不变。
// ============================================================
const Music = (() => {
  let ctx = null;
  let master = null;
  let reverb = null;
  let convolver = null;
  let noiseGain = null;
  let timer = null;

  let moodName = "main";
  let mood = null;
  let step = 0;
  let nextTime = 0;
  let muted = false;
  let started = false;
  let volume = 0.7;   // 0~1，由设置面板控制

  // bpm / root(midi) / scale(半音) / pad(相对 root 的和弦音) / 音色参数
  const MOODS = {
    main: {
      bpm: 56, root: 50,
      scale: [0, 3, 5, 7, 10],
      pad: [-12, 0, 7],
      bellProb: 0.07, pluckProb: 0,
      filter: 900, noise: 0.012,
    },
    sand: {
      bpm: 46, root: 45,
      scale: [0, 5, 7, 10, 12],
      pad: [-12, 0, 5],
      bellProb: 0.05, pluckProb: 0,
      filter: 620, noise: 0.05,
    },
    kaleido: {
      bpm: 84, root: 64,
      scale: [0, 2, 4, 7, 9],
      pad: [-12, 0, 4, 7],
      bellProb: 0.17, pluckProb: 0,
      filter: 2400, noise: 0.008,
    },
    catch: {
      bpm: 100, root: 55,
      scale: [0, 2, 4, 7, 9],
      pad: [-12, 0, 7],
      bellProb: 0.08, pluckProb: 0.24,
      filter: 1800, noise: 0.008,
    },
    clover: {
      bpm: 112, root: 60,
      scale: [0, 2, 4, 7, 9],
      pad: [-12, 0, 4, 7],
      bellProb: 0.18, pluckProb: 0.15,
      filter: 2900, noise: 0.006,
    },
  };

  const mtof = (n) => 440 * Math.pow(2, (n - 69) / 12);
  const MASTER = 0.18;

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

  // 一段很轻的风噪，给流沙用
  function makeNoise() {
    const rate = ctx.sampleRate;
    const len = rate * 4;
    const buf = ctx.createBuffer(1, len, rate);
    const data = buf.getChannelData(0);
    let last = 0;
    for (let i = 0; i < len; i++) {
      // 简单低通白噪声，听起来像风
      last = last * 0.97 + (Math.random() * 2 - 1) * 0.03;
      data[i] = last * 3;
    }
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.loop = true;

    const filt = ctx.createBiquadFilter();
    filt.type = "bandpass";
    filt.frequency.value = 420;
    filt.Q.value = 0.7;

    noiseGain = ctx.createGain();
    noiseGain.gain.value = 0;

    src.connect(filt);
    filt.connect(noiseGain);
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

  function bell(note, t) {
    const f = mtof(note);
    const env = ctx.createGain();
    env.gain.setValueAtTime(0.0001, t);
    env.gain.linearRampToValueAtTime(0.09, t + 0.01);
    env.gain.exponentialRampToValueAtTime(0.0001, t + 2.4);

    const o = ctx.createOscillator();
    o.type = "sine";
    o.frequency.value = f;

    const o2 = ctx.createOscillator();
    o2.type = "sine";
    o2.frequency.value = f * 2.005;
    const h = ctx.createGain();
    h.gain.value = 0.22;

    o.connect(env);
    o2.connect(h);
    h.connect(env);
    env.connect(master);
    env.connect(reverb);

    o.start(t); o2.start(t);
    o.stop(t + 2.5); o2.stop(t + 2.5);
  }

  function pluck(note, t) {
    const f = mtof(note);
    const env = ctx.createGain();
    env.gain.setValueAtTime(0.001, t);
    env.gain.linearRampToValueAtTime(0.085, t + 0.01);
    env.gain.exponentialRampToValueAtTime(0.0001, t + 0.55);

    const o = ctx.createOscillator();
    o.type = "triangle";
    o.frequency.value = f;

    const filt = ctx.createBiquadFilter();
    filt.type = "lowpass";
    filt.frequency.value = 2600;

    o.connect(filt);
    filt.connect(env);
    env.connect(master);
    env.connect(reverb);
    o.start(t);
    o.stop(t + 0.6);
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
        pad(m.root + m.pad[i], t, stepDur * 26, 0.045);
      }
    }
    if (bar === 0 || bar === 10) {
      pad(m.root - 24, t, stepDur * 12, 0.05);
    }
    if (Math.random() < m.bellProb) {
      const n = m.root + m.scale[Math.floor(Math.random() * m.scale.length)] + (Math.random() < 0.35 ? 12 : 0);
      bell(n, t + 0.01);
    }
    if (m.pluckProb && Math.random() < m.pluckProb) {
      const n = m.root + 12 + m.scale[Math.floor(Math.random() * m.scale.length)];
      pluck(n, t);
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