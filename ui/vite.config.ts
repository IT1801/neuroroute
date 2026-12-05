import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { fileURLToPath } from "node:url";
import { neurorouteData } from "./server/plugin";
import { loadConfig } from "./server/config";

const repoRoot = fileURLToPath(new URL("..", import.meta.url));

export default defineConfig({
  plugins: [react(), neurorouteData({ repoRoot })],
  server: {
    port: 5199,
    // Query box -> NeuroRoute API (config/base/dag_ui.yaml `query.api_url`, `make serve`).
    proxy: { "/v1": loadConfig(repoRoot).query.api_url },
  },
});
