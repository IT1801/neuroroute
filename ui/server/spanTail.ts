// Tails the real pipeline's span JSONL (config live.spans_path) and emits events.
// Each line is a Span (has span_id), a Trace (has tier_path) or a request start
// ({"type": "request", ...}). Unknown lines are skipped and counted.
import fs from "node:fs";
import type { PipelineEvent } from "./simulator";

export class SpanTail {
  private offset = 0;
  private partial = "";
  private timer: NodeJS.Timeout | null = null;
  skipped = 0;

  constructor(
    private file: string,
    private pollMs: number,
    private emit: (e: PipelineEvent) => void,
  ) {}

  start(): void {
    if (this.timer) return;
    // Only new lines: replaying history instantly would flood the animation.
    this.offset = fs.existsSync(this.file) ? fs.statSync(this.file).size : 0;
    this.timer = setInterval(() => this.poll(), this.pollMs);
  }

  stop(): void {
    if (this.timer) clearInterval(this.timer);
    this.timer = null;
  }

  private poll(): void {
    let size: number;
    try {
      size = fs.statSync(this.file).size;
    } catch {
      return; // not written yet
    }
    if (size < this.offset) {
      // Truncated or rotated: start over.
      this.offset = 0;
      this.partial = "";
    }
    if (size === this.offset) return;

    const fd = fs.openSync(this.file, "r");
    try {
      const buf = Buffer.alloc(size - this.offset);
      fs.readSync(fd, buf, 0, buf.length, this.offset);
      this.offset = size;
      const lines = (this.partial + buf.toString("utf8")).split("\n");
      this.partial = lines.pop() ?? "";
      for (const line of lines) this.handle(line);
    } finally {
      fs.closeSync(fd);
    }
  }

  private handle(line: string): void {
    if (!line.trim()) return;
    let obj: any;
    try {
      obj = JSON.parse(line);
    } catch {
      this.skipped++;
      return;
    }
    if (obj.type === "request" && obj.request_id) {
      this.emit({ type: "request", data: obj });
    } else if (typeof obj.span_id === "string") {
      this.emit({ type: "span", data: { meta: {}, ...obj } });
    } else if (Array.isArray(obj.tier_path)) {
      this.emit({ type: "trace", data: obj });
    } else {
      this.skipped++;
    }
  }
}
