import { motion } from "motion/react";
import { AnimatedNumber } from "../shared/AnimatedNumber";
import { fmtMs, fmtPct, fmtUsd } from "../shared/stats";
import type { Tier } from "../shared/types";
import { usePipeline } from "./liveStore";

const int = (v: number) => Math.round(v).toLocaleString("en-US");
const rate = (v: number) => `${v.toFixed(2)}/s`;
const pct = (v: number) => fmtPct(v, 1);
const TIERS: Tier[] = ["T0", "T1", "T2", "T3"];

function Kpi({ label, children, hint }: { label: string; children: React.ReactNode; hint?: string }) {
  return (
    <div className="kpi" title={hint}>
      <div className="kpi-label">{label}</div>
      <div className="kpi-value">{children}</div>
    </div>
  );
}

export function KpiBar() {
  const s = usePipeline();
  const done = s.finished || 1;
  const tierTotal = TIERS.reduce((a, t) => a + s.finalTier[t], 0);

  return (
    <div className="kpibar">
      <Kpi label="Requests">
        <AnimatedNumber value={s.requests} format={int} />
      </Kpi>
      <Kpi label="In flight">
        <AnimatedNumber value={s.inFlight()} format={int} />
      </Kpi>
      <Kpi label="Throughput" hint="finished requests per second, last 30 s">
        <AnimatedNumber value={s.throughput()} format={rate} />
      </Kpi>
      <Kpi label="E2E p50">
        <AnimatedNumber value={s.e2e.pct(50)} format={fmtMs} />
      </Kpi>
      <Kpi label="E2E p95">
        <AnimatedNumber value={s.e2e.pct(95)} format={fmtMs} />
      </Kpi>
      <Kpi label="Avg $ / req" hint="every paid call, including attempts that escalated">
        <AnimatedNumber value={s.finished ? s.finishedUsd / s.finished : null} format={fmtUsd} />
      </Kpi>
      <Kpi label="Total $">
        <AnimatedNumber value={s.totalUsd} format={fmtUsd} />
      </Kpi>
      <Kpi label="Escalated">
        <AnimatedNumber value={s.finished ? s.escalated / done : null} format={pct} />
      </Kpi>
      <Kpi label="Abstained">
        <AnimatedNumber value={s.finished ? s.abstained / done : null} format={pct} />
      </Kpi>
      <div className="kpi kpi-mix" title="final tier of finished requests">
        <div className="kpi-label">Final tier mix</div>
        <div className="mixbar">
          {TIERS.map((t) => {
            const share = tierTotal ? s.finalTier[t] / tierTotal : 0;
            return (
              <motion.div
                key={t}
                className="mix-seg"
                style={{ background: `var(--tier-${t})` }}
                animate={{ flexGrow: share || 0.0001 }}
                transition={{ type: "spring", stiffness: 120, damping: 20 }}
                title={`${t}: ${fmtPct(share, 1)}`}
              >
                {share >= 0.08 && <span>{t}</span>}
              </motion.div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
