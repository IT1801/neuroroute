import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { fileURLToPath } from "node:url";
import { neurorouteData } from "./server/plugin";

const repoRoot = fileURLToPath(new URL("..", import.meta.url));

export default defineConfig({
  plugins: [react(), neurorouteData({ repoRoot })],
  server: { port: 5199 },
});
