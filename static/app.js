/* AirSpell 空书英语 — 60fps Holographic AR Frontend */
(function () {
  "use strict";

  const THEMES = {
    cyan: { main: "#38e8ff", sec: "#60a5fa", core: "#eefcff", rgb: "56,232,255" },
    gold: { main: "#fbbf24", sec: "#fb923c", core: "#fffbeb", rgb: "251,191,36" },
    rose: { main: "#fb7185", sec: "#c084fc", core: "#fff1f2", rgb: "251,113,133" },
    emerald: { main: "#34d399", sec: "#22d3ee", core: "#ecfdf5", rgb: "52,211,153" },
  };

  const HAND_BONES = [
    [0, 1], [1, 2], [2, 3], [3, 4],
    [0, 5], [5, 6], [6, 7], [7, 8],
    [5, 9], [9, 10], [10, 11], [11, 12],
    [9, 13], [13, 14], [14, 15], [15, 16],
    [13, 17], [17, 18], [18, 19], [19, 20],
    [0, 17],
  ];

  const GESTURE_META = {
    NONE: { icon: "✋", name: "待机 · 把手放进镜头中央", sub: "拇指与食指捏合开始写，松开抬笔" },
    IDLE: { icon: "🖐", name: "待机中（未落笔）", sub: "捏合拇指和食指即可开始书写" },
    ARMING: { icon: "👌", name: "已捏合 · 准备落笔…", sub: "稳住一瞬间即刻出墨" },
    DRAW: { icon: "●", name: "正在书写！（已捏合落笔）", sub: "松开拇指食指即抬笔 · 画好后 👍 确认" },
    HOVER: { icon: "◎", name: "未落笔（移动瞄准中）", sub: "拇指+食指捏合开写 · 👍 立刻识别" },
    CONFIRM: { icon: "👍", name: "保持点赞 · 立即识别", sub: "能量环满格后提交当前字母" },
    CLEAR: { icon: "🖐", name: "保持张掌 · 清空画布", sub: "能量环满格后消散当前笔迹" },
    UNDO: { icon: "✊", name: "保持握拳 · 退格", sub: "删除上一个已拼字母" },
  };

  const LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ".split("");
  const MIN_SINGLE_STROKE_PX = 28;
  const MIN_TOTAL_INK_PX = 105;
  const AUTO_GRACE_MS = 550; // brief pause after lifting pen before countdown even begins

  const state = {
    mode: "challenge", // challenge | dictation | free | lab
    theme: "cyan",
    penMode: "pinch",
    autoCommitEnabled: true,
    autoCommitMs: 2200,
    showGrid: true,
    showSkeleton: true,
    showGhost: false,
    soundOn: true,

    packs: [],
    letterTips: {},
    packIdx: 0,
    wordIdx: 0,
    labLetterIdx: 0,
    typedLetters: [], // confirmed letters for current word / free spell
    combo: 0,
    progress: {
      xp: 0, streak: 0, best_streak: 0, words_completed: 0,
      letters_correct: 0, letters_total: 0, mastered_words: [],
      letter_stats: {}, recent_words: [],
    },

    cameras: [],
    camStatus: "idle",
    engineStatus: "loading",
    handReady: false,
    camDevice: "",
    camFps: 0,
    监控程序Running: false,

    // Real-time hand telemetry from /ws/live
    hand: {
      found: false, gesture: "NONE", tip: null, landmarks: null, pinch: 1.0, ts: 0,
    },

    // Strokes in canvas CSS pixel coordinates: Array<Array<{x, y, t}>>
    strokes: [],
    activeStroke: null,
    inputSource: null, // 'hand' | 'mouse' | null
    mouseDrawing: false,
    lastInkTs: 0,
    recognizing: false,
    celebrating: false,

    // Hand pen-down arming gate (prevents accidental ink before user intends to write)
    drawArmStartTs: 0,
    drawArmProgress: 0,
    isHandArmed: false,
    writingSessionActive: false,

    // Gesture hold progress (0..1)
    holdGesture: null,
    holdStartTs: 0,
    holdTriggered: false,

    // Last recognition candidates for swapping
    lastCandidates: [],
    lastResultCtx: null, // { expected, mode }

    // Visual FX
    particles: [],
    shockwaves: [],
    dissolveAge: 0,
    guideClock: 0,
    audioEl: null,
    ws: null,
    lastFrameTs: performance.now(),
  };

  // DOM refs
  const $ = (id) => document.getElementById(id);
  const camFeed = $("cam-feed");
  const camPlaceholder = $("cam-placeholder");
  const placeholderTitle = $("placeholder-title");
  const canvas = $("fx-canvas");
  const ctx = canvas.getContext("2d");
  const arScrim = $("ar-scrim");
  const arGrid = $("ar-grid");

  let viewW = 1280;
  let viewH = 720;
  let dpr = 1;
  let feedNaturalW = 1280;
  let feedNaturalH = 720;

  // -------------------------------------------------------------------------
  // Resize & object-fit: cover coordinate mapping (exact finger alignment!)
  // -------------------------------------------------------------------------
  function resizeCanvas() {
    const rect = canvas.parentElement.getBoundingClientRect();
    viewW = Math.max(320, rect.width);
    viewH = Math.max(240, rect.height);
    dpr = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = Math.round(viewW * dpr);
    canvas.height = Math.round(viewH * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  function videoToCanvas(nx, ny) {
    const srcW = camFeed.naturalWidth || feedNaturalW;
    const srcH = camFeed.naturalHeight || feedNaturalH;
    const srcRatio = srcW / Math.max(1, srcH);
    const dstRatio = viewW / Math.max(1, viewH);
    let drawW, drawH, offX, offY;
    if (srcRatio > dstRatio) {
      drawH = viewH;
      drawW = viewH * srcRatio;
      offX = (viewW - drawW) * 0.5;
      offY = 0;
    } else {
      drawW = viewW;
      drawH = viewW / srcRatio;
      offX = 0;
      offY = (viewH - drawH) * 0.5;
    }
    return { x: offX + nx * drawW, y: offY + ny * drawH };
  }

  function getWritingZone() {
    const size = Math.min(viewW * 0.34, viewH * 0.42, 326);
    const cx = viewW * 0.5;
    const cy = viewH * 0.56;
    return { x: cx - size * 0.5, y: cy - size * 0.5, size, cx, cy };
  }

  // -------------------------------------------------------------------------
  // TTS Speech (cached neural Edge-TTS with instant Web Speech API fallback)
  // -------------------------------------------------------------------------
  function speak(text, rate = "+0%") {
    if (!state.soundOn || !text) return;
    if (state.audioEl) {
      try { state.audioEl.pause(); } catch (_) {}
      state.audioEl = null;
    }
    const url = `/api/tts?text=${encodeURIComponent(text)}&rate=${encodeURIComponent(rate)}`;
    const audio = new Audio(url);
    audio.volume = 0.92;
    state.audioEl = audio;
    audio.play().catch(() => {
      // Fallback to browser SpeechSynthesis if offline
      try {
        if ("speechSynthesis" in window) {
          window.speechSynthesis.cancel();
          const u = new SpeechSynthesisUtterance(text);
          u.lang = "en-US";
          u.rate = rate.startsWith("-") ? 0.85 : 0.96;
          window.speechSynthesis.speak(u);
        }
      } catch (_) {}
    });
  }

  // -------------------------------------------------------------------------
  // Particles & FX helpers
  // -------------------------------------------------------------------------
  function spawnBurst(x, y, count = 18, color = null, speed = 190) {
    const th = THEMES[state.theme] || THEMES.cyan;
    const col = color || th.main;
    for (let i = 0; i < count; i++) {
      const ang = Math.random() * Math.PI * 2;
      const spd = (0.3 + Math.random() * 0.9) * speed;
      state.particles.push({
        x, y,
        vx: Math.cos(ang) * spd,
        vy: Math.sin(ang) * spd - 20,
        r: 1.6 + Math.random() * 3.0,
        life: 0,
        maxLife: 0.45 + Math.random() * 0.45,
        color: i % 4 === 0 ? "#ffffff" : col,
      });
    }
  }

  function spawnSpark(x, y, vx = 0, vy = 0) {
    const th = THEMES[state.theme] || THEMES.cyan;
    if (state.particles.length > 260) return;
    state.particles.push({
      x: x + (Math.random() - 0.5) * 4,
      y: y + (Math.random() - 0.5) * 4,
      vx: vx * 0.25 + (Math.random() - 0.5) * 75,
      vy: vy * 0.25 + (Math.random() - 0.5) * 75 - 15,
      r: 1.2 + Math.random() * 2.2,
      life: 0,
      maxLife: 0.25 + Math.random() * 0.28,
      color: Math.random() < 0.35 ? "#ffffff" : th.main,
    });
  }

  function dissolveStrokes() {
    const th = THEMES[state.theme] || THEMES.cyan;
    for (const s of state.strokes) {
      for (let i = 0; i < s.length; i += 2) {
        if (state.particles.length < 320) {
          const p = s[i];
          state.particles.push({
            x: p.x, y: p.y,
            vx: (Math.random() - 0.5) * 180,
            vy: -40 - Math.random() * 140,
            r: 2 + Math.random() * 2.5,
            life: 0,
            maxLife: 0.4 + Math.random() * 0.35,
            color: th.main,
          });
        }
      }
    }
    state.strokes = [];
    state.activeStroke = null;
    state.lastInkTs = 0;
  }

  function addShockwave(x, y, color) {
    state.shockwaves.push({ x, y, r: 16, maxR: Math.max(viewW, viewH) * 0.24, life: 0, maxLife: 0.55, color });
  }

  // -------------------------------------------------------------------------
  // Current Word / Target Helpers
  // -------------------------------------------------------------------------
  function currentPack() {
    return state.packs[state.packIdx] || { id: "starter", name: "日常高频", color: "#38bdf8", words: [] };
  }

  function currentWordEntry() {
    const words = currentPack().words || [];
    if (!words.length) return { word: "SUN", ipa: "/sʌn/", zh: "太阳", example: "The sun rises in the east.", example_zh: "太阳从东方升起。" };
    return words[state.wordIdx % words.length];
  }

  function currentTargetLetter() {
    if (state.mode === "lab") return LETTERS[state.labLetterIdx % 26];
    if (state.mode === "free") return "";
    const w = currentWordEntry().word;
    return w[state.typedLetters.length] || "";
  }

  function showToast(text, kind = "info", dur = 1600) {
    const el = $("feedback-pill");
    el.textContent = text;
    el.className = kind === "ok" ? "ok" : kind === "bad" ? "bad" : "";
    clearTimeout(showToast._t);
    showToast._t = setTimeout(() => el.classList.add("hidden"), dur);
  }

  // -------------------------------------------------------------------------
  // Render Word HUD & Progress Stats
  // -------------------------------------------------------------------------
  function renderHUD() {
    const xp = Number(state.progress.xp || 0);
    const lvl = Math.floor(xp / 120) + 1;
    $("lvl-badge").textContent = `LV.${lvl}`;
    $("xp-val").textContent = `${xp} XP`;
    $("combo-val").textContent = String(state.combo);

    document.querySelectorAll(".mode-tab").forEach((b) => {
      b.classList.toggle("active", b.dataset.mode === state.mode);
    });

    const ghostBtn = $("btn-ghost");
    ghostBtn.classList.toggle("active", state.showGhost);
    ghostBtn.classList.toggle("hidden", state.mode === "free");
    $("btn-skip").classList.toggle("hidden", state.mode === "free");
    $("az-strip").classList.toggle("hidden", state.mode !== "lab");
    $("free-card").classList.toggle("hidden", state.mode !== "free" || !state.typedLetters.length);

    const packChip = $("pack-chip");
    const ipaEl = $("word-ipa");
    const zhEl = $("word-zh");
    const exEl = $("word-example");
    const slotsEl = $("letter-slots");

    if (state.mode === "free") {
      packChip.textContent = "自由空书";
      ipaEl.textContent = "拼出任意英文单词";
      zhEl.textContent = state.typedLetters.length ? state.typedLetters.join("") : "在空中画第一个字母";
      exEl.textContent = "写完每个字母后停顿自动识别 · 完成后点击「发音」或查询词义";
      slotsEl.innerHTML = "";
      state.typedLetters.forEach((ch) => {
        const s = document.createElement("div");
        s.className = "slot done";
        s.textContent = ch;
        slotsEl.appendChild(s);
      });
      const caret = document.createElement("div");
      caret.className = "slot active hint";
      caret.textContent = "_";
      slotsEl.appendChild(caret);
      return;
    }

    if (state.mode === "lab") {
      const ch = currentTargetLetter();
      const st = (state.progress.letter_stats || {})[ch] || { ok: 0, total: 0 };
      const acc = st.total > 0 ? Math.round((st.ok / st.total) * 100) + "%" : "未练";
      packChip.textContent = "A–Z 特训";
      ipaEl.textContent = `准确率 ${acc} (${st.ok}/${st.total})`;
      zhEl.textContent = `字母 ${ch}`;
      exEl.textContent = state.letterTips[ch] || "";
      slotsEl.innerHTML = "";
      const s = document.createElement("div");
      s.className = "slot active";
      s.textContent = ch;
      slotsEl.appendChild(s);
      document.querySelectorAll(".az-key").forEach((k) => {
        k.classList.toggle("active", k.dataset.letter === ch);
      });
      return;
    }

    // challenge or dictation
    const pack = currentPack();
    const entry = currentWordEntry();
    packChip.textContent = `${pack.name} · ${(state.wordIdx % pack.words.length) + 1}/${pack.words.length}`;
    if (state.mode === "dictation") {
      ipaEl.textContent = "🎧 听音模式（已隐藏拼写）";
      zhEl.textContent = state.typedLetters.length === entry.word.length ? entry.zh : "听发音拼写单词";
      exEl.textContent = entry.example_zh || "";
    } else {
      ipaEl.textContent = entry.ipa;
      zhEl.textContent = entry.zh;
      exEl.textContent = `${entry.example}  ·  ${entry.example_zh}`;
    }

    slotsEl.innerHTML = "";
    for (let i = 0; i < entry.word.length; i++) {
      const slot = document.createElement("div");
      slot.className = "slot";
      if (i < state.typedLetters.length) {
        slot.classList.add("done");
        slot.textContent = state.typedLetters[i];
      } else if (i === state.typedLetters.length) {
        slot.classList.add("active");
        if (state.mode === "challenge" && state.showGhost) {
          slot.classList.add("hint");
          slot.textContent = entry.word[i];
        } else {
          slot.textContent = "?";
        }
      } else if (state.mode === "challenge" && state.showGhost) {
        slot.classList.add("hint");
        slot.textContent = entry.word[i];
      }
      slotsEl.appendChild(slot);
    }
  }

  function renderCandidates(topK, metaText = "") {
    const bar = $("candidate-bar");
    const list = $("candidate-list");
    if (!topK || !topK.length) {
      bar.classList.add("hidden");
      return;
    }
    bar.classList.remove("hidden");
    list.innerHTML = "";
    topK.slice(0, 3).forEach((item, idx) => {
      const btn = document.createElement("button");
      btn.className = "cand-pill" + (idx === 0 ? " top" : "");
      btn.innerHTML = `<span>${idx + 1}. ${item.letter}</span><span class="p">${Math.round(item.prob * 100)}%</span>`;
      btn.onclick = () => pickCandidate(item.letter);
      list.appendChild(btn);
    });
    $("cand-meta").textContent = metaText;
  }

  function pickCandidate(letter) {
    if (!letter || state.celebrating) return;
    if (state.mode === "free") {
      if (state.typedLetters.length > 0) {
        state.typedLetters[state.typedLetters.length - 1] = letter;
      } else {
        state.typedLetters.push(letter);
      }
      window.AirSFX.letterCommit();
      speak(letter);
      renderHUD();
      lookupFreeWord();
      return;
    }
    const target = currentTargetLetter();
    if (!target) return;
    if (letter === target) {
      handleCorrectLetter(target);
    } else {
      showToast(`已切换为 ${letter}，目标字母是 ${target}`, "bad", 1400);
    }
  }

  // -------------------------------------------------------------------------
  // Stroke Recording & Recognition Pipeline
  // -------------------------------------------------------------------------
  function startNewStroke(x, y, source) {
    state.inputSource = source;
    const pt = { x, y, t: performance.now() };
    state.activeStroke = [pt];
    state.strokes.push(state.activeStroke);
    state.lastInkTs = pt.t;
  }

  function appendPoint(x, y) {
    if (!state.activeStroke) return;
    const last = state.activeStroke[state.activeStroke.length - 1];
    const dist = Math.hypot(x - last.x, y - last.y);
    if (dist < 2.2) return;
    const now = performance.now();
    const dt = Math.max(8, now - last.t);
    const speed = dist / dt / 10;
    state.activeStroke.push({ x, y, t: now });
    state.lastInkTs = now;
    const vx = ((x - last.x) / dt) * 900;
    const vy = ((y - last.y) / dt) * 900;
    spawnSpark(x, y, vx, vy);
    window.AirSFX.updatePen(true, speed);
  }

  function strokeLength(s) {
    let total = 0;
    for (let i = 1; i < s.length; i++) {
      total += Math.hypot(s[i].x - s[i - 1].x, s[i].y - s[i - 1].y);
    }
    return total;
  }

  function totalInkLength() {
    let total = 0;
    for (const s of state.strokes) total += strokeLength(s);
    return total;
  }

  function isInsideArmZone(x, y) {
    const z = getWritingZone();
    const pad = z.size * 0.45;
    return x >= z.x - pad && x <= z.x + z.size + pad && y >= z.y - pad && y <= z.y + z.size + pad;
  }

  function endActiveStroke() {
    if (state.activeStroke) {
      const len = strokeLength(state.activeStroke);
      // Drop accidental micro-flicks / dots so they never trigger premature recognition.
      if (len < MIN_SINGLE_STROKE_PX) {
        const idx = state.strokes.indexOf(state.activeStroke);
        if (idx >= 0) state.strokes.splice(idx, 1);
      }
      state.activeStroke = null;
      state.lastInkTs = performance.now();
    }
    state.isHandArmed = false;
    state.drawArmStartTs = 0;
    state.drawArmProgress = 0;
    window.AirSFX.stopPen();
  }

  async function commitStrokes() {
    if (state.recognizing || state.celebrating) return;
    if (!state.strokes.length) return;
    endActiveStroke();

    const payloadStrokes = state.strokes
      .filter((s) => strokeLength(s) >= MIN_SINGLE_STROKE_PX * 0.85)
      .map((s) => s.map((p) => [p.x, p.y]))
      .filter((s) => s.length >= 2);
    if (!payloadStrokes.length || totalInkLength() < MIN_TOTAL_INK_PX * 0.65) {
      showToast("笔迹太短，请画大一点再识别", "info", 1300);
      dissolveStrokes();
      return;
    }

    const expected = currentTargetLetter();
    state.recognizing = true;
    try {
      const res = await fetch("/api/recognize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ strokes: payloadStrokes, target: expected || null, use_ocr: true }),
      });
      const data = await res.json();
      if (!data.ok) {
        if (data.reason === "too_small") {
          showToast("画得再大一点更准哦", "info", 1200);
        } else if (data.reason === "loading") {
          showToast("AI 识别模型正在预热，请等 2 秒再试", "info", 1800);
        }
        dissolveStrokes();
        return;
      }

      state.lastCandidates = data.top_k || [];
      renderCandidates(data.top_k, `${data.engine.toUpperCase()} · ${data.latency_ms}ms`);

      const pred = data.letter;
      const confPct = Math.round((data.confidence || 0) * 100);
      const zone = getWritingZone();

      if (state.mode === "free") {
        state.typedLetters.push(pred);
        spawnBurst(zone.cx, zone.cy, 22);
        addShockwave(zone.cx, zone.cy, (THEMES[state.theme] || THEMES.cyan).main);
        window.AirSFX.letterCommit();
        showToast(`识别：${pred} (${confPct}%)`, "ok", 1300);
        speak(pred);
        dissolveStrokes();
        renderHUD();
        lookupFreeWord();
        return;
      }

      if (pred === expected) {
        $("coach-tip").classList.add("hidden");
        handleCorrectLetter(expected, confPct);
      } else {
        state.combo = 0;
        window.AirSFX.letterWrong();
        const tip = data.coaching_tip || state.letterTips[expected] || "";
        const coach = $("coach-tip");
        if (tip) {
          coach.textContent = `教练提示：${tip}`;
          coach.classList.remove("hidden");
        }
        showToast(`识别到 ${pred} (${confPct}%) · 当前需要 ${expected}`, "bad", 2000);
        const activeSlot = document.querySelector(".slot.active");
        if (activeSlot) {
          activeSlot.classList.remove("shake");
          void activeSlot.offsetWidth;
          activeSlot.classList.add("shake");
        }
        spawnBurst(zone.cx, zone.cy, 16, "#fb7185", 160);
        dissolveStrokes();
        saveProgress({ letter_target: expected, letter_ok: false, streak: 0 });
        renderHUD();
      }
    } catch (err) {
      showToast("识别服务暂时不可用", "bad", 1600);
      dissolveStrokes();
    } finally {
      state.recognizing = false;
    }
  }

  function handleCorrectLetter(letter, confPct = 99) {
    const zone = getWritingZone();
    state.combo += 1;
    spawnBurst(zone.cx, zone.cy, 30, "#34d399", 240);
    addShockwave(zone.cx, zone.cy, "#34d399");
    window.AirSFX.letterOk(state.combo);
    dissolveStrokes();

    if (state.mode === "lab") {
      showToast(`漂亮！${letter} 书写准确 (${confPct}%)`, "ok", 1500);
      speak(letter);
      saveProgress({ xp_delta: 10, letter_target: letter, letter_ok: true, streak: state.combo });
      setTimeout(() => {
        state.labLetterIdx = (state.labLetterIdx + 1) % 26;
        renderHUD();
      }, 650);
      return;
    }

    state.typedLetters.push(letter);
    showToast(`✓ ${letter} (${confPct}%)`, "ok", 1000);
    saveProgress({ xp_delta: 8, letter_target: letter, letter_ok: true, streak: state.combo });
    renderHUD();

    const entry = currentWordEntry();
    if (state.typedLetters.length >= entry.word.length) {
      celebrateWord(entry);
    } else {
      speak(letter);
    }
  }

  function celebrateWord(entry) {
    state.celebrating = true;
    const zone = getWritingZone();
    for (let i = 0; i < 4; i++) {
      setTimeout(() => {
        const rx = viewW * (0.3 + Math.random() * 0.4);
        const ry = viewH * (0.3 + Math.random() * 0.35);
        const cols = ["#38e8ff", "#34d399", "#fbbf24", "#fb7185"];
        spawnBurst(rx, ry, 28, cols[i % cols.length], 290);
      }, i * 110);
    }
    addShockwave(zone.cx, zone.cy, "#34d399");
    window.AirSFX.wordComplete();

    const bonus = 25 + entry.word.length * 4;
    saveProgress({ xp_delta: bonus, word_completed: entry.word, streak: state.combo });

    $("cel-word").textContent = entry.word;
    $("cel-ipa").textContent = entry.ipa;
    $("cel-zh").textContent = entry.zh;
    $("cel-ex").textContent = `${entry.example} — ${entry.example_zh}`;
    document.querySelector(".cel-badge").textContent = `+${bonus} XP · 完美拼写`;
    $("celebrate-overlay").classList.remove("hidden");
    speak(`${entry.word}. ${entry.example}`, "+0%");

    setTimeout(() => {
      $("celebrate-overlay").classList.add("hidden");
      state.celebrating = false;
      nextWord();
    }, 2400);
  }

  function nextWord() {
    state.typedLetters = [];
    state.strokes = [];
    state.activeStroke = null;
    state.lastCandidates = [];
    $("candidate-bar").classList.add("hidden");
    $("coach-tip").classList.add("hidden");
    if (state.mode === "lab") {
      state.labLetterIdx = (state.labLetterIdx + 1) % 26;
    } else if (state.mode !== "free") {
      const words = currentPack().words || [];
      if (words.length) state.wordIdx = (state.wordIdx + 1) % words.length;
    }
    renderHUD();
    if (state.mode === "dictation") {
      setTimeout(() => speak(currentWordEntry().word, "-10%"), 220);
    }
  }

  function undoAction() {
    if (state.strokes.length) {
      state.strokes.pop();
      state.activeStroke = null;
      window.AirSFX.undo();
      return;
    }
    if (state.typedLetters.length) {
      state.typedLetters.pop();
      window.AirSFX.undo();
      renderHUD();
      if (state.mode === "free") lookupFreeWord();
    }
  }

  async function lookupFreeWord() {
    const word = state.typedLetters.join("");
    if (!word) {
      $("free-card").classList.add("hidden");
      return;
    }
    $("free-card").classList.remove("hidden");
    $("free-word-text").textContent = word;
    try {
      const res = await fetch(`/api/lookup?word=${encodeURIComponent(word)}`);
      const data = await res.json();
      if (data.found && data.entry) {
        $("free-word-ipa").textContent = data.entry.ipa;
        $("free-word-zh").textContent = data.entry.zh;
        $("free-word-ex").textContent = `${data.entry.example} · ${data.entry.example_zh}`;
      } else {
        $("free-word-ipa").textContent = "自定义拼写";
        $("free-word-zh").textContent = "继续拼写或点击「发音」试听";
        $("free-word-ex").textContent = "";
      }
    } catch (_) {}
  }

  async function saveProgress(patch) {
    try {
      const res = await fetch("/api/progress", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(patch),
      });
      const data = await res.json();
      if (data.ok && data.progress) {
        state.progress = data.progress;
        renderHUD();
      }
    } catch (_) {}
  }

  // -------------------------------------------------------------------------
  // Hand Gesture Processing (connected to /ws/live telemetry)
  // -------------------------------------------------------------------------
  function syncQuickControls() {
    const penBtn = $("btn-quick-pen");
    if (penBtn) {
      penBtn.textContent = state.penMode === "pinch" ? "👌 捏合写字" : "☝ 食指写字";
      penBtn.classList.toggle("active", true);
    }
    const autoBtn = $("btn-quick-auto");
    if (autoBtn) {
      autoBtn.textContent = state.autoCommitEnabled
        ? `自动识别 ${(state.autoCommitMs / 1000).toFixed(1)}s`
        : "仅手动 (👍/空格)";
      autoBtn.classList.toggle("active", state.autoCommitEnabled);
    }
    const drawLegend = document.querySelector('.gesture-legend span[data-g="DRAW"]');
    const hoverLegend = document.querySelector('.gesture-legend span[data-g="HOVER"]');
    if (drawLegend) drawLegend.innerHTML = state.penMode === "pinch" ? "<b>👌</b> 捏合落笔" : "<b>☝</b> 稳住落笔";
    if (hoverLegend) hoverLegend.innerHTML = state.penMode === "pinch" ? "<b>◎</b> 松开抬笔" : "<b>✌</b> 抬笔";
  }

  function processHandGesture() {
    const h = state.hand;
    const now = performance.now();
    const fresh = h.found && (now - h.ts) < 550;
    const g = fresh ? h.gesture : "NONE";

    // Determine high-level visual state label
    let displayState = g;
    if (g === "DRAW" && !state.isHandArmed && state.drawArmStartTs > 0) {
      displayState = "ARMING";
    } else if (g === "DRAW" && !state.isHandArmed) {
      displayState = "IDLE";
    }

    // Update Gesture HUD
    const meta = GESTURE_META[displayState] || GESTURE_META.IDLE;
    $("gesture-icon").textContent = meta.icon;
    $("gesture-name").textContent = state.mouseDrawing ? "正在书写！（鼠标）" : meta.name;
    $("gesture-sub").textContent = !state.handReady && state.engineStatus === "loading"
      ? "正在预热 AI 手势与识别模型…（可先用鼠标画）"
      : state.camStatus === "streaming"
        ? (fresh ? meta.sub : "把一只手放到镜头中央")
        : "当前未开启镜头，使用鼠标直接绘制";
    document.querySelectorAll(".gesture-legend span").forEach((el) => {
      el.classList.toggle("active", el.dataset.g === g);
    });

    if (state.mouseDrawing || state.celebrating) return;

    if (fresh && h.tip && g === "DRAW") {
      const p = videoToCanvas(h.tip[0], h.tip[1]);
      // Start-gate: require fingertip inside generous central box & brief hold before ink drops!
      if (!state.isHandArmed) {
        if (!isInsideArmZone(p.x, p.y) && !state.strokes.length) {
          state.drawArmStartTs = 0;
          state.drawArmProgress = 0;
          return;
        }
        // Pinch mode itself is a deliberate physical trigger -> snappy 90ms debounce!
        // Index mode uses a longer 300ms arming hold so raising your hand never draws prematurely.
        const needMs = state.penMode === "pinch"
          ? 90
          : (state.strokes.length > 0 ? 110 : 300);
        if (state.drawArmStartTs === 0) {
          state.drawArmStartTs = now;
        }
        state.drawArmProgress = Math.min(1, (now - state.drawArmStartTs) / needMs);
        if ((now - state.drawArmStartTs) >= needMs) {
          state.isHandArmed = true;
          state.drawArmProgress = 1;
          window.AirSFX.penArmed();
          startNewStroke(p.x, p.y, "hand");
        }
      } else {
        if (!state.activeStroke || state.inputSource !== "hand") {
          startNewStroke(p.x, p.y, "hand");
        } else {
          appendPoint(p.x, p.y);
        }
      }
      state.holdGesture = null;
      state.holdTriggered = false;
      return;
    }

    // Leaving DRAW gesture cancels any pending arming and ends active stroke cleanly.
    state.drawArmStartTs = 0;
    state.drawArmProgress = 0;
    if (state.activeStroke && state.inputSource === "hand") {
      endActiveStroke();
    } else if (state.isHandArmed) {
      state.isHandArmed = false;
    }

    // Hold gestures: CONFIRM (0.38s), CLEAR (0.55s), UNDO (0.72s)
    const holdDurs = { CONFIRM: 380, CLEAR: 550, UNDO: 720 };
    if (g in holdDurs && (g === "UNDO" ? (state.strokes.length || state.typedLetters.length) : state.strokes.length)) {
      if (state.holdGesture !== g) {
        state.holdGesture = g;
        state.holdStartTs = now;
        state.holdTriggered = false;
      } else if (!state.holdTriggered && (now - state.holdStartTs) >= holdDurs[g]) {
        state.holdTriggered = true;
        window.AirSFX.gestureTick();
        if (g === "CONFIRM") commitStrokes();
        else if (g === "CLEAR") { window.AirSFX.clear(); dissolveStrokes(); showToast("已清空画布", "info", 900); }
        else if (g === "UNDO") { undoAction(); showToast("已退格", "info", 900); }
      }
    } else {
      state.holdGesture = null;
      state.holdTriggered = false;
    }
  }

  // -------------------------------------------------------------------------
  // 60fps Canvas Render Loop
  // -------------------------------------------------------------------------
  function drawCornerBrackets(zone, active) {
    const { x, y, size } = zone;
    const len = 28;
    const th = THEMES[state.theme] || THEMES.cyan;
    ctx.save();
    ctx.strokeStyle = active ? th.main : `rgba(${th.rgb}, 0.42)`;
    ctx.lineWidth = active ? 2.8 : 2;
    ctx.shadowBlur = active ? 16 : 6;
    ctx.shadowColor = th.main;
    const corners = [
      [[x, y + len], [x, y], [x + len, y]],
      [[x + size - len, y], [x + size, y], [x + size, y + len]],
      [[x, y + size - len], [x, y + size], [x + len, y + size]],
      [[x + size - len, y + size], [x + size, y + size], [x + size, y + size - len]],
    ];
    for (const c of corners) {
      ctx.beginPath();
      ctx.moveTo(c[0][0], c[0][1]);
      ctx.lineTo(c[1][0], c[1][1]);
      ctx.lineTo(c[2][0], c[2][1]);
      ctx.stroke();
    }
    ctx.restore();
  }

  function drawGhostGuide(zone, letter, dt) {
    const strokes = window.LETTER_GUIDES && window.LETTER_GUIDES[letter];
    if (!strokes) return;
    state.guideClock = (state.guideClock + dt * 0.55) % strokes.length;
    const th = THEMES[state.theme] || THEMES.cyan;
    const pad = zone.size * 0.14;
    const box = zone.size - pad * 2;
    const mapPt = (p) => ({ x: zone.x + pad + p[0] * box, y: zone.y + pad + p[1] * box });

    ctx.save();
    ctx.lineCap = "round";
    ctx.lineJoin = "round";

    strokes.forEach((stroke, sIdx) => {
      if (stroke.length < 2) return;
      ctx.beginPath();
      const p0 = mapPt(stroke[0]);
      ctx.moveTo(p0.x, p0.y);
      for (let i = 1; i < stroke.length; i++) {
        const pi = mapPt(stroke[i]);
        ctx.lineTo(pi.x, pi.y);
      }
      ctx.setLineDash([8, 10]);
      ctx.strokeStyle = `rgba(${th.rgb}, 0.34)`;
      ctx.lineWidth = 6;
      ctx.stroke();
      ctx.setLineDash([]);

      // Start order badge (1, 2, 3...)
      ctx.beginPath();
      ctx.arc(p0.x, p0.y, 11, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(6, 12, 24, 0.85)";
      ctx.fill();
      ctx.strokeStyle = th.main;
      ctx.lineWidth = 1.6;
      ctx.stroke();
      ctx.fillStyle = th.main;
      ctx.font = "700 11px Segoe UI, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(String(sIdx + 1), p0.x, p0.y + 0.5);

      // Animated guiding orb tracing active stroke
      if (Math.floor(state.guideClock) === sIdx) {
        const t = state.guideClock - sIdx;
        const segFloat = t * (stroke.length - 1);
        const i0 = Math.min(stroke.length - 2, Math.floor(segFloat));
        const frac = segFloat - i0;
        const a = mapPt(stroke[i0]);
        const b = mapPt(stroke[i0 + 1]);
        const ox = a.x + (b.x - a.x) * frac;
        const oy = a.y + (b.y - a.y) * frac;
        ctx.beginPath();
        ctx.arc(ox, oy, 7, 0, Math.PI * 2);
        ctx.fillStyle = "#ffffff";
        ctx.shadowBlur = 18;
        ctx.shadowColor = th.main;
        ctx.fill();
        ctx.shadowBlur = 0;
      }
    });
    ctx.restore();
  }

  function drawStrokes() {
    if (!state.strokes.length) return;
    const th = THEMES[state.theme] || THEMES.cyan;
    ctx.save();
    ctx.lineCap = "round";
    ctx.lineJoin = "round";

    for (const s of state.strokes) {
      if (s.length < 2) continue;
      const trace = () => {
        ctx.beginPath();
        ctx.moveTo(s[0].x, s[0].y);
        for (let i = 1; i < s.length - 1; i++) {
          const mx = (s[i].x + s[i + 1].x) * 0.5;
          const my = (s[i].y + s[i + 1].y) * 0.5;
          ctx.quadraticCurveTo(s[i].x, s[i].y, mx, my);
        }
        const last = s[s.length - 1];
        ctx.lineTo(last.x, last.y);
      };

      // Pass 1: wide outer plasma bloom
      trace();
      ctx.strokeStyle = `rgba(${th.rgb}, 0.28)`;
      ctx.lineWidth = 22;
      ctx.shadowBlur = 28;
      ctx.shadowColor = th.main;
      ctx.stroke();

      // Pass 2: vibrant neon body
      trace();
      ctx.strokeStyle = th.main;
      ctx.lineWidth = 9.5;
      ctx.shadowBlur = 14;
      ctx.stroke();

      // Pass 3: crisp hot white energy core
      trace();
      ctx.strokeStyle = th.core;
      ctx.lineWidth = 3.2;
      ctx.shadowBlur = 0;
      ctx.stroke();
    }
    ctx.restore();
  }

  function drawHandSkeleton() {
    if (!state.showSkeleton || !state.hand.found || !state.hand.landmarks) return;
    if ((performance.now() - state.hand.ts) > 450) return;
    const th = THEMES[state.theme] || THEMES.cyan;
    const g = state.hand.gesture;
    const col = g === "DRAW" ? th.main
      : g === "CONFIRM" ? "#34d399"
      : g === "CLEAR" ? "#fb7185"
      : g === "UNDO" ? "#fbbf24"
      : `rgba(${th.rgb}, 0.55)`;

    const pts = state.hand.landmarks.map((p) => videoToCanvas(p[0], p[1]));
    ctx.save();
    ctx.strokeStyle = col;
    ctx.globalAlpha = g === "DRAW" ? 0.65 : 0.42;
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (const [a, b] of HAND_BONES) {
      ctx.moveTo(pts[a].x, pts[a].y);
      ctx.lineTo(pts[b].x, pts[b].y);
    }
    ctx.stroke();

    ctx.globalAlpha = 0.85;
    for (let i = 0; i < pts.length; i++) {
      const isTip = (i === 4 || i === 8 || i === 12 || i === 16 || i === 20);
      ctx.beginPath();
      ctx.arc(pts[i].x, pts[i].y, isTip ? 4.2 : 2.6, 0, Math.PI * 2);
      ctx.fillStyle = i === 8 ? "#ffffff" : col;
      ctx.fill();
    }
    ctx.restore();

    // Pinch distance visual tether between thumb tip (4) and index tip (8)
    if (state.penMode === "pinch" && pts.length > 8) {
      const thm = pts[4];
      const idx = pts[8];
      const pinchVal = Number(state.hand.pinch || 1.0);
      const isClose = pinchVal < 0.56;
      const isDrawingNow = g === "DRAW" && state.isHandArmed;
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(thm.x, thm.y);
      ctx.lineTo(idx.x, idx.y);
      if (isDrawingNow) {
        ctx.strokeStyle = "#34d399";
        ctx.lineWidth = 3.2;
        ctx.shadowBlur = 14;
        ctx.shadowColor = "#34d399";
      } else {
        ctx.setLineDash([5, 5]);
        ctx.strokeStyle = isClose ? "#fbbf24" : `rgba(${th.rgb}, 0.6)`;
        ctx.lineWidth = isClose ? 2.4 : 1.6;
      }
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.restore();
    }

    // Dynamic fingertip reticle (+ arming charge ring before pen touches down!)
    if (state.hand.tip) {
      const t = videoToCanvas(state.hand.tip[0], state.hand.tip[1]);
      ctx.save();
      if (g === "DRAW" && state.isHandArmed) {
        ctx.beginPath();
        ctx.arc(t.x, t.y, 11, 0, Math.PI * 2);
        ctx.fillStyle = "#ffffff";
        ctx.shadowBlur = 24;
        ctx.shadowColor = "#34d399";
        ctx.fill();
        ctx.beginPath();
        ctx.arc(t.x, t.y, 18, 0, Math.PI * 2);
        ctx.strokeStyle = "#34d399";
        ctx.lineWidth = 2.4;
        ctx.stroke();
      } else if (g === "DRAW" && state.drawArmProgress > 0) {
        // Charging ring clearly indicates "about to put pen down!"
        ctx.beginPath();
        ctx.arc(t.x, t.y, 19, 0, Math.PI * 2);
        ctx.strokeStyle = "rgba(255,255,255,0.22)";
        ctx.lineWidth = 3.5;
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(t.x, t.y, 19, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * state.drawArmProgress);
        ctx.strokeStyle = "#fbbf24";
        ctx.lineWidth = 4;
        ctx.shadowBlur = 16;
        ctx.shadowColor = "#fbbf24";
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(t.x, t.y, 5, 0, Math.PI * 2);
        ctx.fillStyle = "#fbbf24";
        ctx.fill();
      } else {
        ctx.beginPath();
        ctx.arc(t.x, t.y, 13, 0, Math.PI * 2);
        ctx.strokeStyle = col;
        ctx.lineWidth = 2.2;
        ctx.stroke();
      }
      ctx.restore();
    }
  }

  function drawZoneStatusPill(zone, text, color) {
    ctx.save();
    ctx.font = "700 12px Segoe UI, Microsoft YaHei UI, sans-serif";
    const tw = ctx.measureText(text).width;
    const pw = tw + 26;
    const ph = 26;
    const px = zone.cx - pw * 0.5;
    const py = zone.y - ph - 10;
    ctx.fillStyle = "rgba(6, 12, 24, 0.80)";
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.roundRect(px, py, pw, ph, 999);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(px + 11, py + ph * 0.5, 4, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#f1f5f9";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(text, px + 20, py + ph * 0.5 + 0.5);
    ctx.restore();
  }

  function drawProgressRing(zone, progress, color, label) {
    ctx.save();
    const cx = zone.cx;
    const cy = zone.y + zone.size + 26;
    const r = 16;
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.strokeStyle = "rgba(255,255,255,0.16)";
    ctx.lineWidth = 3.5;
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(cx, cy, r, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * Math.min(1, progress));
    ctx.strokeStyle = color;
    ctx.lineWidth = 3.5;
    ctx.shadowBlur = 12;
    ctx.shadowColor = color;
    ctx.stroke();
    ctx.shadowBlur = 0;
    ctx.fillStyle = "#f8fafc";
    ctx.font = "700 11px Segoe UI, Microsoft YaHei UI, sans-serif";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(label, cx + 26, cy);
    ctx.restore();
  }

  function tick(now) {
    const dt = Math.min(0.05, Math.max(0.001, (now - state.lastFrameTs) / 1000));
    state.lastFrameTs = now;

    processHandGesture();

    // Auto-recognize timer ONLY when enabled, pen lifted, enough ink drawn, and after grace delay!
    let autoProg = 0;
    let remainSec = 0;
    const inkLen = totalInkLength();
    const hasValidInk = state.strokes.length > 0 && inkLen >= MIN_TOTAL_INK_PX;
    if (state.autoCommitEnabled && hasValidInk && !state.activeStroke && !state.mouseDrawing && !state.recognizing && !state.celebrating && !state.holdGesture) {
      const elapsed = now - state.lastInkTs;
      if (elapsed > AUTO_GRACE_MS) {
        const span = Math.max(400, state.autoCommitMs - AUTO_GRACE_MS);
        autoProg = (elapsed - AUTO_GRACE_MS) / span;
        remainSec = Math.max(0, (state.autoCommitMs - elapsed) / 1000);
        if (elapsed >= state.autoCommitMs) {
          commitStrokes();
        }
      }
    }

    ctx.clearRect(0, 0, viewW, viewH);

    const zone = getWritingZone();
    const isWriting = Boolean(state.activeStroke || state.mouseDrawing);
    drawCornerBrackets(zone, isWriting);

    // Crystal-clear floating status pill right above the writing frame
    const th = THEMES[state.theme] || THEMES.cyan;
    if (state.recognizing) {
      drawZoneStatusPill(zone, "识别中…", "#a78bfa");
    } else if (isWriting) {
      drawZoneStatusPill(zone, state.penMode === "pinch" ? "正在书写 · 松开拇指食指抬笔" : "正在书写 · 比耶 ✌ 抬笔", "#34d399");
    } else if (state.drawArmStartTs > 0 && !state.isHandArmed) {
      drawZoneStatusPill(zone, state.penMode === "pinch" ? "已捏合 · 准备落笔…" : "稳住手势 · 准备落笔…", "#fbbf24");
    } else if (hasValidInk && !state.autoCommitEnabled) {
      drawZoneStatusPill(zone, "已抬笔 · 👍 点赞 / 空格 识别", th.main);
    } else if (hasValidInk) {
      drawZoneStatusPill(zone, "已抬笔 · 继续捏合添笔，👍 立刻识别", th.main);
    } else if (state.strokes.length > 0) {
      drawZoneStatusPill(zone, "继续画大一点再识别", "#fbbf24");
    } else if (state.hand.found && (now - state.hand.ts) < 550) {
      drawZoneStatusPill(zone, state.penMode === "pinch" ? "待机 · 拇指和食指捏合开始写" : "待机 · ☝ 食指放进框内保持 0.3s 开写", "rgba(148,163,184,0.85)");
    }

    const targetCh = currentTargetLetter();
    if (targetCh && (state.showGhost || state.mode === "lab")) {
      drawGhostGuide(zone, targetCh, dt);
    }

    drawHandSkeleton();
    drawStrokes();

    // Shockwaves
    for (let i = state.shockwaves.length - 1; i >= 0; i--) {
      const w = state.shockwaves[i];
      w.life += dt;
      if (w.life >= w.maxLife) {
        state.shockwaves.splice(i, 1);
        continue;
      }
      const p = w.life / w.maxLife;
      ctx.save();
      ctx.beginPath();
      ctx.arc(w.x, w.y, 18 + (w.maxR - 18) * (1 - Math.pow(1 - p, 3)), 0, Math.PI * 2);
      ctx.strokeStyle = w.color;
      ctx.globalAlpha = (1 - p) * 0.6;
      ctx.lineWidth = 4 * (1 - p) + 1;
      ctx.stroke();
      ctx.restore();
    }

    // Particles
    for (let i = state.particles.length - 1; i >= 0; i--) {
      const pt = state.particles[i];
      pt.life += dt;
      if (pt.life >= pt.maxLife) {
        state.particles.splice(i, 1);
        continue;
      }
      pt.x += pt.vx * dt;
      pt.y += pt.vy * dt;
      pt.vy += 120 * dt;
      const alpha = 1 - pt.life / pt.maxLife;
      ctx.save();
      ctx.globalAlpha = alpha;
      ctx.fillStyle = pt.color;
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, pt.r * (0.4 + 0.6 * alpha), 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }

    // Radial hold / auto-commit ring
    if (state.holdGesture && !state.holdTriggered) {
      const durMap = { CONFIRM: 380, CLEAR: 550, UNDO: 720 };
      const colMap = { CONFIRM: "#34d399", CLEAR: "#fb7185", UNDO: "#fbbf24" };
      const lblMap = { CONFIRM: "松开取消 · 确认识别", CLEAR: "保持张掌 · 清空", UNDO: "保持握拳 · 退格" };
      const prog = (now - state.holdStartTs) / durMap[state.holdGesture];
      drawProgressRing(zone, prog, colMap[state.holdGesture], lblMap[state.holdGesture]);
    } else if (autoProg > 0.03 && autoProg < 1.0) {
      drawProgressRing(zone, autoProg, th.main, `写好了？${remainSec.toFixed(1)}s 后识别（继续画取消）`);
    }

    requestAnimationFrame(tick);
  }

  // -------------------------------------------------------------------------
  // Mouse / Touch Drawing Fallback
  // -------------------------------------------------------------------------
  canvas.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 || state.celebrating) return;
    canvas.setPointerCapture(e.pointerId);
    const r = canvas.getBoundingClientRect();
    state.mouseDrawing = true;
    startNewStroke(e.clientX - r.left, e.clientY - r.top, "mouse");
  });

  canvas.addEventListener("pointermove", (e) => {
    if (!state.mouseDrawing) return;
    const r = canvas.getBoundingClientRect();
    appendPoint(e.clientX - r.left, e.clientY - r.top);
  });

  function stopMouseDraw() {
    if (!state.mouseDrawing) return;
    state.mouseDrawing = false;
    endActiveStroke();
  }
  canvas.addEventListener("pointerup", stopMouseDraw);
  canvas.addEventListener("pointercancel", stopMouseDraw);

  // -------------------------------------------------------------------------
  // Camera UI & Live WebSocket Connection
  // -------------------------------------------------------------------------
  function startCameraFeed() {
    camFeed.onload = () => {
      feedNaturalW = camFeed.naturalWidth || 1280;
      feedNaturalH = camFeed.naturalHeight || 720;
    };
    camFeed.src = `/api/frame.mjpeg?t=${Date.now()}`;
  }

  function updateCameraBadges() {
    const handLabel = $("hand-cam-label");
    const handFps = $("hand-cam-fps");
    const btn = $("btn-cam-modal");
    if (state.camStatus === "streaming") {
      btn.classList.add("live");
      handLabel.textContent = state.camDevice || "内置摄像头";
      handFps.textContent = `${Math.round(state.camFps)} fps`;
      camFeed.classList.add("live");
      camPlaceholder.classList.add("hidden");
    } else {
      btn.classList.remove("live");
      handLabel.textContent = state.camDevice ? `${state.camDevice} (${state.camStatus})` : "鼠标模式";
      handFps.textContent = "--";
      camFeed.classList.remove("live");
      camPlaceholder.classList.remove("hidden");
      placeholderTitle.textContent = state.camStatus === "stopped"
        ? "摄像头已暂停 · 鼠标直接书写"
        : "正在连接内置摄像头…";
    }

    const shield = $("monitor-cam-badge");
    const protectedCam = state.cameras.find((c) => c.is_monitor_camera);
    if (protectedCam && protectedCam.monitor_active) {
      shield.classList.remove("hidden");
      $("monitor-cam-label").textContent = `监控已保护 · ${protectedCam.name}`;
    } else {
      shield.classList.add("hidden");
    }
  }

  function connectWS() {
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    const ws = new WebSocket(`${proto}//${location.host}/ws/live`);
    state.ws = ws;
    ws.onmessage = (evt) => {
      try {
        const msg = JSON.parse(evt.data);
        state.hand.found = !!msg.found;
        state.hand.gesture = msg.gesture || "NONE";
        state.hand.tip = msg.tip || null;
        state.hand.landmarks = msg.landmarks || null;
        state.hand.pinch = Number(msg.pinch ?? 1.0);
        state.hand.ts = performance.now();
        state.camFps = Number(msg.cam_fps || 0);
        state.camStatus = msg.cam_status || "idle";
        state.camDevice = msg.device || "";
        if (msg.engine_status) state.engineStatus = msg.engine_status;
        if (typeof msg.hand_ready === "boolean") state.handReady = msg.hand_ready;
        updateCameraBadges();
      } catch (_) {}
    };
    ws.onclose = () => {
      setTimeout(connectWS, 1200);
    };
  }

  function renderCameraCards(cameras) {
    const list = $("camera-list");
    list.innerHTML = "";
    if (!cameras.length) {
      list.innerHTML = `<div class="cam-card"><div class="cam-card-sub">未检测到可用摄像头，可直接用鼠标书写。</div></div>`;
      return;
    }
    cameras.forEach((cam) => {
      const card = document.createElement("div");
      const isCurrent = state.camDevice === cam.name && state.camStatus !== "stopped";
      card.className = "cam-card" + (isCurrent ? " active" : "") + (cam.monitor_active ? " protected" : "");
      const roleTxt = cam.is_builtin ? "推荐 · 笔记本内置手势镜头"
        : cam.monitor_active ? "🛡 外接监控正在使用（受保护）"
        : cam.is_monitor_camera ? "外接监控摄像头（当前空闲）"
        : "外接摄像头";
      card.innerHTML = `
        <div>
          <div class="cam-card-title">${cam.name}</div>
          <div class="cam-card-sub">${roleTxt}</div>
        </div>
        <button class="mini-btn ${isCurrent ? "active" : ""}">${isCurrent ? "使用中" : cam.monitor_active ? "受保护" : "切换"}</button>
      `;
      card.querySelector("button").onclick = async () => {
        if (isCurrent) return;
        const r = await fetch("/api/camera/select", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ device: cam.name, allow_monitor_override: false }),
        });
        const j = await r.json();
        if (!j.ok) {
          showToast(j.detail || "该摄像头正在被占用", "bad", 2600);
          return;
        }
        startCameraFeed();
        showToast(`已切换到 ${cam.name}`, "ok", 1400);
        setTimeout(renderCameraModal, 350);
      };
      list.appendChild(card);
    });
  }

  async function renderCameraModal() {
    // Render cached list instantaneously so modal is never blank on open.
    if (state.cameras && state.cameras.length) {
      renderCameraCards(state.cameras);
    }
    try {
      const res = await fetch("/api/cameras");
      const data = await res.json();
      state.cameras = data.cameras || [];
      state.监控程序Running = !!data.monitor_running;
      updateCameraBadges();
      renderCameraCards(state.cameras);
    } catch (_) {}
  }

  function renderPackModal() {
    const grid = $("pack-grid");
    grid.innerHTML = "";
    const mastered = new Set(state.progress.mastered_words || []);
    state.packs.forEach((p, idx) => {
      const done = (p.words || []).filter((w) => mastered.has(w.word)).length;
      const card = document.createElement("button");
      card.className = "pack-card" + (idx === state.packIdx ? " active" : "");
      card.innerHTML = `
        <div class="pack-card-top">
          <span class="pack-chip" style="border-color:${p.color};color:${p.color}">${p.badge}</span>
          <span style="font-size:12px;color:var(--muted)">${done}/${p.words.length}</span>
        </div>
        <div class="pack-card-name">${p.name}</div>
        <div class="pack-card-count">已掌握 ${done} 个核心词</div>
      `;
      card.onclick = () => {
        state.packIdx = idx;
        state.wordIdx = 0;
        state.typedLetters = [];
        if (state.mode === "lab" || state.mode === "free") state.mode = "challenge";
        $("modal-packs").classList.add("hidden");
        renderHUD();
        speak(currentWordEntry().word);
      };
      grid.appendChild(card);
    });
  }

  function renderHeatmapModal() {
    const p = state.progress;
    const total = Number(p.letters_total || 0);
    const ok = Number(p.letters_correct || 0);
    $("sum-words").textContent = String(p.words_completed || 0);
    $("sum-acc").textContent = total > 0 ? `${Math.round((ok / total) * 100)}%` : "--";
    $("sum-streak").textContent = String(p.best_streak || 0);
    $("sum-xp").textContent = String(p.xp || 0);

    const hm = $("az-heatmap");
    hm.innerHTML = "";
    const ls = p.letter_stats || {};
    LETTERS.forEach((ch, idx) => {
      const st = ls[ch] || { ok: 0, total: 0 };
      const cell = document.createElement("button");
      cell.className = "hm-cell";
      if (st.total > 0) {
        const rate = st.ok / st.total;
        const hue = Math.round(rate * 145);
        cell.style.background = `hsla(${hue}, 78%, 45%, 0.28)`;
        cell.style.borderColor = `hsla(${hue}, 82%, 58%, 0.55)`;
      }
      cell.innerHTML = `<span>${ch}</span><small>${st.total ? Math.round((st.ok / st.total) * 100) + "%" : "—"}</small>`;
      cell.onclick = () => {
        state.mode = "lab";
        state.labLetterIdx = idx;
        state.showGhost = true;
        $("modal-heatmap").classList.add("hidden");
        renderHUD();
      };
      hm.appendChild(cell);
    });

    const rw = $("recent-words");
    rw.innerHTML = "";
    const list = p.recent_words || [];
    if (!list.length) {
      rw.innerHTML = `<span style="font-size:12px;color:var(--muted)">还没拼完单词，快在空中画第一个吧！</span>`;
    } else {
      list.forEach((w) => {
        const s = document.createElement("span");
        s.className = "recent-chip";
        s.textContent = w;
        rw.appendChild(s);
      });
    }
  }

  function applyTheme(theme) {
    state.theme = THEMES[theme] ? theme : "cyan";
    document.body.dataset.theme = state.theme;
    document.querySelectorAll(".theme-dot").forEach((d) => {
      d.classList.toggle("active", d.dataset.pickTheme === state.theme);
    });
  }

  async function saveSettings(patch) {
    try {
      await fetch("/api/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(patch),
      });
    } catch (_) {}
  }

  // -------------------------------------------------------------------------
  // Wire UI Events & Keyboard Shortcuts
  // -------------------------------------------------------------------------
  function wireEvents() {
    document.querySelectorAll(".mode-tab").forEach((btn) => {
      btn.onclick = () => {
        state.mode = btn.dataset.mode;
        state.typedLetters = [];
        state.strokes = [];
        state.activeStroke = null;
        state.lastCandidates = [];
        $("candidate-bar").classList.add("hidden");
        $("coach-tip").classList.add("hidden");
        if (state.mode === "lab") state.showGhost = true;
        renderHUD();
        if (state.mode === "dictation") speak(currentWordEntry().word, "-10%");
      };
    });

    $("btn-speak").onclick = () => {
      if (state.mode === "lab") speak(currentTargetLetter());
      else if (state.mode === "free") speak(state.typedLetters.join("") || "AirSpell");
      else speak(currentWordEntry().word);
    };
    $("btn-ghost").onclick = () => {
      state.showGhost = !state.showGhost;
      renderHUD();
    };
    $("btn-skip").onclick = nextWord;
    $("btn-recognize").onclick = commitStrokes;
    $("btn-undo").onclick = undoAction;
    $("btn-clear").onclick = () => { window.AirSFX.clear(); dissolveStrokes(); };
    $("btn-free-speak").onclick = () => speak(state.typedLetters.join(""));
    $("btn-free-clear").onclick = () => { state.typedLetters = []; dissolveStrokes(); renderHUD(); };

    $("btn-sound").onclick = () => {
      state.soundOn = !state.soundOn;
      window.AirSFX.setEnabled(state.soundOn);
      $("btn-sound").textContent = state.soundOn ? "🔊" : "🔇";
    };

    $("btn-cam-modal").onclick = () => {
      renderCameraModal();
      $("modal-cameras").classList.remove("hidden");
    };
    $("btn-refresh-cams").onclick = renderCameraModal;
    $("btn-stop-cam").onclick = async () => {
      await fetch("/api/camera/stop", { method: "POST" });
      state.camStatus = "stopped";
      updateCameraBadges();
      renderCameraModal();
    };

    $("btn-packs").onclick = () => {
      renderPackModal();
      $("modal-packs").classList.remove("hidden");
    };
    $("btn-heatmap").onclick = () => {
      renderHeatmapModal();
      $("modal-heatmap").classList.remove("hidden");
    };
    $("btn-settings").onclick = () => $("modal-settings").classList.remove("hidden");

    document.querySelectorAll(".modal-close").forEach((b) => {
      b.onclick = () => $(b.dataset.close).classList.add("hidden");
    });
    document.querySelectorAll(".modal-backdrop").forEach((bd) => {
      bd.onclick = (e) => { if (e.target === bd) bd.classList.add("hidden"); };
    });

    document.querySelectorAll("[data-pen]").forEach((b) => {
      b.onclick = () => {
        state.penMode = b.dataset.pen;
        document.querySelectorAll("[data-pen]").forEach((x) => x.classList.toggle("active", x === b));
        syncQuickControls();
        saveSettings({ pen_mode: state.penMode });
        if (state.ws && state.ws.readyState === 1) {
          state.ws.send(JSON.stringify({ type: "pen_mode", mode: state.penMode }));
        }
        showToast(state.penMode === "pinch" ? "已切换为 👌 捏合写字" : "已切换为 ☝ 食指写字", "info", 1200);
      };
    });

    const quickPen = $("btn-quick-pen");
    if (quickPen) {
      quickPen.onclick = () => {
        state.penMode = state.penMode === "index" ? "pinch" : "index";
        document.querySelectorAll("[data-pen]").forEach((x) => x.classList.toggle("active", x.dataset.pen === state.penMode));
        syncQuickControls();
        saveSettings({ pen_mode: state.penMode });
        if (state.ws && state.ws.readyState === 1) {
          state.ws.send(JSON.stringify({ type: "pen_mode", mode: state.penMode }));
        }
        showToast(state.penMode === "pinch" ? "已切换：👌 拇指+食指捏合开写" : "已切换：☝ 食指保持 0.3s 开写", "info", 1400);
      };
    }

    const quickAuto = $("btn-quick-auto");
    if (quickAuto) {
      quickAuto.onclick = () => {
        state.autoCommitEnabled = !state.autoCommitEnabled;
        syncQuickControls();
        saveSettings({ auto_commit_enabled: state.autoCommitEnabled });
        showToast(
          state.autoCommitEnabled ? `已开启自动识别（抬笔 ${(state.autoCommitMs / 1000).toFixed(1)}s）` : "已切为仅手动：写完 👍 点赞或按空格识别",
          "info",
          1600
        );
      };
    }

    document.querySelectorAll("[data-pick-theme]").forEach((b) => {
      b.onclick = () => {
        applyTheme(b.dataset.pickTheme);
        saveSettings({ theme: state.theme });
      };
    });

    $("range-commit").oninput = (e) => {
      state.autoCommitMs = Number(e.target.value);
      $("range-commit-val").textContent = `${(state.autoCommitMs / 1000).toFixed(2)}s`;
      syncQuickControls();
      saveSettings({ auto_commit_ms: state.autoCommitMs });
    };

    $("range-scrim").oninput = (e) => {
      const pct = Number(e.target.value);
      $("range-scrim-val").textContent = `${pct}%`;
      arScrim.style.background = `radial-gradient(circle at 50% 52%, rgba(5,9,18,${pct * 0.003}) 0%, rgba(5,9,18,${Math.min(0.85, pct * 0.015)}) 100%), rgba(6,10,20,${pct / 100})`;
    };

    $("toggle-grid").onclick = (e) => {
      state.showGrid = !state.showGrid;
      e.currentTarget.classList.toggle("active", state.showGrid);
      arGrid.classList.toggle("hidden", !state.showGrid);
    };
    $("toggle-skel").onclick = (e) => {
      state.showSkeleton = !state.showSkeleton;
      e.currentTarget.classList.toggle("active", state.showSkeleton);
    };

    $("btn-reset-progress").onclick = async () => {
      if (!confirm("确定清空所有学习统计与熟练度记录吗？")) return;
      const res = await fetch("/api/progress/reset", { method: "POST" });
      const data = await res.json();
      if (data.ok) {
        state.progress = data.progress;
        state.combo = 0;
        renderHUD();
        showToast("已重置学习进度", "info", 1200);
      }
    };

    window.addEventListener("keydown", (e) => {
      if (e.target.tagName === "INPUT") return;
      if (e.code === "Space" || e.code === "Enter") { e.preventDefault(); commitStrokes(); }
      else if (e.key === "c" || e.key === "C") { window.AirSFX.clear(); dissolveStrokes(); }
      else if (e.key === "Backspace") { e.preventDefault(); undoAction(); }
      else if (e.key === "s" || e.key === "S") { $("btn-speak").click(); }
      else if (e.key === "h" || e.key === "H") { $("btn-ghost").click(); }
      else if (e.key === "Tab") { e.preventDefault(); nextWord(); }
      else if (e.key === "m" || e.key === "M") { $("btn-sound").click(); }
      else if (e.key === "1" || e.key === "2" || e.key === "3") {
        const idx = Number(e.key) - 1;
        if (state.lastCandidates[idx]) pickCandidate(state.lastCandidates[idx].letter);
      }
    });

    // Build A-Z strip once
    const strip = $("az-strip");
    LETTERS.forEach((ch, idx) => {
      const b = document.createElement("button");
      b.className = "az-key";
      b.dataset.letter = ch;
      b.textContent = ch;
      b.onclick = () => { state.labLetterIdx = idx; renderHUD(); speak(ch); };
      strip.appendChild(b);
    });

    window.addEventListener("resize", resizeCanvas);
  }

  // -------------------------------------------------------------------------
  // Bootstrap
  // -------------------------------------------------------------------------
  async function init() {
    resizeCanvas();
    wireEvents();
    try {
      const res = await fetch("/api/bootstrap");
      const data = await res.json();
      state.packs = data.packs || [];
      state.letterTips = data.letter_tips || {};
      state.cameras = data.cameras || [];
      state.监控程序Running = !!data.monitor_running;
      state.progress = data.progress || state.progress;
      state.camStatus = (data.camera_status && data.camera_status.status) || "idle";
      state.camDevice = (data.camera_status && data.camera_status.device) || "";

      const s = data.settings || {};
      state.penMode = s.pen_mode || "pinch";
      state.autoCommitEnabled = s.auto_commit_enabled !== false;
      state.autoCommitMs = Number(s.auto_commit_ms || 2200);
      applyTheme(s.theme || "cyan");
      document.querySelectorAll("[data-pen]").forEach((x) => x.classList.toggle("active", x.dataset.pen === state.penMode));
      $("range-commit").value = String(state.autoCommitMs);
      $("range-commit-val").textContent = `${(state.autoCommitMs / 1000).toFixed(2)}s`;
      syncQuickControls();

      if (data.model_val_top1 != null) {
        $("engine-info").textContent = `PyTorch AirLetterCNN · 验证准确率 ${(data.model_val_top1 * 100).toFixed(1)}%`;
      }
    } catch (err) {
      showToast("无法连接本地服务", "bad", 2500);
    }

    renderHUD();
    updateCameraBadges();
    startCameraFeed();
    connectWS();
    requestAnimationFrame(tick);
  }

  init();
})();
