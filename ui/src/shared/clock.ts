// One animation clock for the whole app. Virtual time (vt, ms) advances with
// requestAnimationFrame, scaled by `speed`, and stops while paused. Every particle
// and node flash is scheduled in vt, so pause and speed apply to everything at once.
import { useSyncExternalStore } from "react";

type Listener = () => void;

class AnimClock {
  vt = 0;
  speed = 1;
  paused = false;
  private last = 0;
  private raf = 0;
  private listeners = new Set<Listener>();
  private settingsListeners = new Set<Listener>();

  subscribe = (l: Listener): (() => void) => {
    this.listeners.add(l);
    this.ensureLoop();
    return () => {
      this.listeners.delete(l);
    };
  };

  get = (): number => this.vt;

  private ensureLoop(): void {
    if (this.raf) return;
    this.last = performance.now();
    const loop = (t: number) => {
      // Cap dt so a backgrounded tab doesn't jump the world forward on return.
      const dt = Math.min(100, t - this.last);
      this.last = t;
      if (!this.paused) this.vt += dt * this.speed;
      this.listeners.forEach((l) => l());
      this.raf = requestAnimationFrame(loop);
    };
    this.raf = requestAnimationFrame(loop);
  }

  setSpeed(s: number): void {
    this.speed = s;
    this.settingsListeners.forEach((l) => l());
  }

  setPaused(p: boolean): void {
    this.paused = p;
    this.settingsListeners.forEach((l) => l());
  }

  subscribeSettings = (l: Listener): (() => void) => {
    this.settingsListeners.add(l);
    return () => {
      this.settingsListeners.delete(l);
    };
  };

  settingsKey = (): string => `${this.speed}|${this.paused}`;
}

export const clock = new AnimClock();

/** Re-renders every frame. Use only in leaf components that animate. */
export function useClock(): number {
  return useSyncExternalStore(clock.subscribe, clock.get);
}

export function useClockSettings(): { speed: number; paused: boolean } {
  useSyncExternalStore(clock.subscribeSettings, clock.settingsKey);
  return { speed: clock.speed, paused: clock.paused };
}

/**
 * Real milliseconds → on-screen travel time. Log scale, so a 2 ms hop and a 2.5 s
 * model call are both visible and still visibly ordered. The real number is always
 * on the label; this only paces the animation.
 */
export function travelMs(realMs: number): number {
  return 380 + 300 * Math.log10(1 + Math.max(0, realMs));
}
