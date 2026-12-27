interface ProviderSummary {
  icon: string;
  inputs: string[];
  name: string;
  outputs: string[];
  route: string;
}

export const providers: ProviderSummary[] = [
  {
    icon: "/logos/openai.svg",
    inputs: ["Images", "PDFs with Responses", "Audio"],
    name: "OpenAI",
    outputs: ["Text", "Embeddings", "Image generation", "Image edits", "Moderation"],
    route: "/docs/providers/openai",
  },
  {
    icon: "/logos/azure.svg",
    inputs: ["Images", "PDFs with Responses", "Audio"],
    name: "Azure OpenAI",
    outputs: ["Text"],
    route: "/docs/providers/azure",
  },
  {
    icon: "/logos/anthropic.svg",
    inputs: ["Images", "PDFs"],
    name: "Anthropic",
    outputs: ["Text"],
    route: "/docs/providers/anthropic",
  },
  {
    icon: "/logos/gemini.svg",
    inputs: ["Images", "Audio", "Files API URLs", "YouTube URLs"],
    name: "Google Gemini",
    outputs: ["Text", "Embeddings", "Image generation"],
    route: "/docs/providers/google",
  },
  {
    icon: "/logos/groq.svg",
    inputs: ["Images"],
    name: "Groq",
    outputs: ["Text", "Transcription", "Translation"],
    route: "/docs/providers/groq",
  },
  {
    icon: "/logos/mistral.svg",
    inputs: ["Images", "PDFs"],
    name: "Mistral",
    outputs: ["Text", "Embeddings", "Moderation", "Transcription"],
    route: "/docs/providers/mistral",
  },
  {
    icon: "/logos/together.svg",
    inputs: ["Images", "PDFs", "Text files", "Audio"],
    name: "Together AI",
    outputs: ["Text", "Transcription", "Translation"],
    route: "/docs/providers/together",
  },
  {
    icon: "/logos/xai.svg",
    inputs: ["Images", "File URLs", "Provider file IDs"],
    name: "xAI",
    outputs: ["Text", "Image generation", "Image edits", "Video"],
    route: "/docs/providers/xai",
  },
];
