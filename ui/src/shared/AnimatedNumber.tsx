// A number that counts smoothly to each new value.
import { useEffect, useRef } from "react";
import { animate } from "framer-motion";

export function AnimatedNumber({ value, format }: { value: number | null; format: (v: number) => string }) {
  const ref = useRef<HTMLSpanElement>(null);
  const prev = useRef<number | null>(null);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    if (value == null || !Number.isFinite(value)) {
      el.textContent = "–";
      prev.current = null;
      return;
    }
    const from = prev.current ?? value;
    prev.current = value;
    const controls = animate(from, value, {
      duration: 0.6,
      ease: "easeOut",
      onUpdate: (v) => {
        el.textContent = format(v);
      },
    });
    return () => controls.stop();
  }, [value, format]);

  return <span ref={ref} className="num">{value == null ? "–" : format(value)}</span>;
}
