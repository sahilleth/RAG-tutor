import type { Config } from "tailwindcss";

const config: Config = {
  content: [
    "./app/**/*.{js,ts,jsx,tsx,mdx}",
    "./components/**/*.{js,ts,jsx,tsx,mdx}",
    "./lib/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {
      colors: {
        ink: "#0a0a0a",
        paper: "#fff3bf",
        chalk: "#fffef5",
        graphite: "#4a4a4a",
        tomato: "#0a0a0a",
        aqua: "#ffe566",
        lemon: "#ffc400",
        moss: "#0a0a0a",
      },
      boxShadow: {
        crisp: "8px 8px 0 #0a0a0a",
        "crisp-sm": "4px 4px 0 #0a0a0a",
        "crisp-md": "5px 5px 0 #0a0a0a",
        "crisp-xs": "3px 3px 0 #0a0a0a",
      },
    },
  },
  plugins: [],
};

export default config;
