/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        nexus: {
          bg: "#0b0f19",
          panel: "#131a2b",
          border: "#232b3d",
          accent: "#6366f1",
          accent2: "#22d3ee",
        },
      },
    },
  },
  plugins: [],
}
