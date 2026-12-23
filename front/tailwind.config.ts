import type { Config } from "tailwindcss";

const config: Config = {
  content: [
    "./src/pages/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/components/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/app/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {
      colors: {
        background: "#020605",
        surface: "#06110E",
        surfaceElevated: "#0A1B17",
        surfaceBorder: "#133B30",
        neon: "#2BFFB2",
        neonSoft: "#8CFFD6",
        neonDim: "#17946A",
        neonMuted: "#589985",
        amberHud: "#FFB84D",
        crimsonHud: "#FF4A6E",
        cyberCyan: "#36E9FF",
      },
      fontFamily: {
        mono: [
          "JetBrains Mono",
          "Fira Code",
          "SF Mono",
          "Menlo",
          "Monaco",
          "Consolas",
          "Liberation Mono",
          "monospace",
        ],
      },
      boxShadow: {
        panel: "0 8px 24px rgba(0, 0, 0, 0.45)",
      },
    },
  },
  plugins: [],
};
export default config;
