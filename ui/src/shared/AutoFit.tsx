// Re-fit the graph whenever the canvas changes size, until the user pans or zooms.
import { useEffect, useRef } from "react";
import { useOnViewportChange, useReactFlow, useStore } from "@xyflow/react";

const FIT_DELAY_MS = 120;

export function AutoFit({ padding = 0.06 }: { padding?: number }) {
  const rf = useReactFlow();
  const width = useStore((s) => s.width);
  const height = useStore((s) => s.height);
  const userMoved = useRef(false);
  const fitting = useRef(false);

  useOnViewportChange({
    onStart: () => {
      if (!fitting.current) userMoved.current = true;
    },
  });

  useEffect(() => {
    if (userMoved.current || !width || !height) return;
    const t = window.setTimeout(() => {
      fitting.current = true;
      void rf.fitView({ padding, duration: 350 }).finally(() => {
        window.setTimeout(() => (fitting.current = false), 400);
      });
    }, FIT_DELAY_MS);
    return () => window.clearTimeout(t);
  }, [width, height, padding, rf]);

  return null;
}
