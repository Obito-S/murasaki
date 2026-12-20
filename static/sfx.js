/* Web Audio futuristic SFX synthesizer for AirSpell (zero external audio files). */
(function () {
  class AirSFX {
    constructor() {
      this.ctx = null;
      this.enabled = true;
      this.penGain = null;
      this.penOsc = null;
      this.penActive = false;
    }

    ensure() {
      if (!this.enabled) return null;
      if (!this.ctx) {
        const AC = window.AudioContext || window.webkitAudioContext;
        if (!AC) return null;
        this.ctx = new AC();
      }
      if (this.ctx.state === "suspended") {
        this.ctx.resume().catch(() => {});
      }
      return this.ctx;
    }

    setEnabled(flag) {
      this.enabled = !!flag;
      if (!this.enabled) this.stopPen();
    }

    updatePen(active, speed = 0) {
      if (!active || !this.enabled) {
        this.stopPen();
        return;
      }
      const ctx = this.ensure();
      if (!ctx) return;
      if (!this.penOsc) {
        const osc = ctx.createOscillator();
        const filter = ctx.createBiquadFilter();
        const gain = ctx.createGain();
        osc.type = "sine";
        osc.frequency.value = 190;
        filter.type = "lowpass";
        filter.frequency.value = 600;
        gain.gain.value = 0.0001;
        osc.connect(filter);
        filter.connect(gain);
        gain.connect(ctx.destination);
        osc.start();
        this.penOsc = osc;
        this.penGain = gain;
      }
      const clamped = Math.min(1.0, Math.max(0.0, speed * 8));
      const t = ctx.currentTime;
      this.penOsc.frequency.setTargetAtTime(175 + clamped * 165, t, 0.04);
      this.penGain.gain.setTargetAtTime(0.012 + clamped * 0.022, t, 0.04);
      this.penActive = true;
    }

    stopPen() {
      if (this.penGain && this.ctx) {
        const t = this.ctx.currentTime;
        this.penGain.gain.setTargetAtTime(0.0001, t, 0.05);
      }
      this.penActive = false;
    }

    _tone(freq, dur, type = "sine", vol = 0.09, delay = 0, slideTo = null) {
      const ctx = this.ensure();
      if (!ctx) return;
      const t0 = ctx.currentTime + delay;
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = type;
      osc.frequency.setValueAtTime(freq, t0);
      if (slideTo !== null) {
        osc.frequency.exponentialRampToValueAtTime(Math.max(40, slideTo), t0 + dur);
      }
      gain.gain.setValueAtTime(0.0001, t0);
      gain.gain.linearRampToValueAtTime(vol, t0 + 0.012);
      gain.gain.exponentialRampToValueAtTime(0.0001, t0 + dur);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(t0);
      osc.stop(t0 + dur + 0.03);
    }

    letterOk(combo = 1) {
      const pitch = Math.min(1.45, 1 + (combo - 1) * 0.05);
      this._tone(523.25 * pitch, 0.16, "triangle", 0.09, 0);
      this._tone(659.25 * pitch, 0.22, "sine", 0.08, 0.06);
      this._tone(783.99 * pitch, 0.28, "sine", 0.06, 0.11);
    }

    letterCommit() {
      this._tone(440, 0.10, "sine", 0.06, 0, 587.33);
      this._tone(660, 0.14, "triangle", 0.04, 0.04);
    }

    letterWrong() {
      this._tone(215, 0.16, "sawtooth", 0.04, 0, 155);
      this._tone(175, 0.20, "triangle", 0.05, 0.08, 128);
    }

    wordComplete() {
      const notes = [523.25, 659.25, 783.99, 1046.5];
      notes.forEach((f, idx) => {
        this._tone(f, 0.42, "triangle", 0.085, idx * 0.075);
        this._tone(f * 2, 0.24, "sine", 0.03, idx * 0.075 + 0.02);
      });
    }

    clear() {
      this._tone(420, 0.18, "sine", 0.05, 0, 140);
      this._tone(620, 0.14, "triangle", 0.025, 0.03, 180);
    }

    undo() {
      this._tone(320, 0.11, "triangle", 0.055, 0, 220);
    }

    gestureTick() {
      this._tone(900, 0.06, "sine", 0.03, 0, 1200);
    }

    penArmed() {
      this._tone(680, 0.075, "sine", 0.055, 0, 960);
    }
  }

  window.AirSFX = new AirSFX();
})();
