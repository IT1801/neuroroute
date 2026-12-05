import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import fs from "node:fs";
import { fileURLToPath } from "node:url";
import { parse } from "yaml";

// Development only (`make ui`). All data comes from the NeuroRoute API (`make serve`):
// the query box (/v1) and the pipeline/training streams (/api), D-028. In production the
// API serves the built UI itself.
const repoRoot = fileURLToPath(new URL("..", import.meta.url));
const apiUrl: string = parse(fs.readFileSync(`${repoRoot}config/base/dag_ui.yaml`, "utf8")).query.api_url;

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5199,
    proxy: { "/v1": apiUrl, "/api": apiUrl },
  },
});
