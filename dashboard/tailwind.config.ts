import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        brand: { 50: "#eff6fc", 100: "#dceafb", 500: "#257de0", 600: "#1b64be", 700: "#1757ac", 900: "#0f3a75" },
        accent: { 500: "#f47230" },
        ink: { 900: "#191919", 600: "#666666", 300: "#d4d4d4", 100: "#efefef" },
      },
    },
  },
  plugins: [],
};
export default config;
