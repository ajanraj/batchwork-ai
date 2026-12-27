import { defineConfig } from "blume";
import { script } from "blume/analytics";
import { filesystem } from "blume/sources";

import { docsSidebar } from "./lib/navigation";

export default defineConfig({
  analytics: [
    script({
      attributes: {
        "data-website-id": "f1772f22-87d7-429a-99b7-4b7e119c7918",
      },
      src: "https://umami.ajanraj.com/script.js",
      strategy: "defer",
    }),
    // Keep the theme in sync before Cloudflare Rocket Loader runs deferred scripts.
    script({
      attributes: { "data-cfasync": "false" },
      content:
        '(()=>{const s=localStorage.getItem("blume-theme");const sys=matchMedia("(prefers-color-scheme: dark)").matches?"dark":"light";document.documentElement.dataset.theme=s??sys;})();',
    }),
  ],
  content: {
    sources: [filesystem({ prefix: "docs", root: "docs" })],
  },
  description:
    "Run batch jobs on OpenAI, Azure OpenAI, Anthropic, Google Gemini, Groq, Mistral, Together AI, and xAI with one async Python API and CLI.",
  deployment: { site: "https://batchwork.ajanraj.com" },
  github: {
    branch: "main",
    dir: "docs/docs",
    owner: "ajanraj",
    repo: "batchwork-ai",
  },
  logo: { href: "/", image: "/logo.svg", text: "Batchwork" },
  navigation: {
    sidebar: docsSidebar,
    tabs: [{ label: "Docs", path: "/docs" }],
  },
  redirects: [
    { from: "/docs/guides/client", status: 301, to: "/docs/guides/jobs" },
  ],
  theme: { accent: "orange" },
  title: "Batchwork",
});
