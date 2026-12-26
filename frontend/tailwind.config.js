/** @type {import('tailwindcss').Config} */
export default {
  darkMode: 'class',
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      fontFamily: {
        sans: ['Inter', 'system-ui', '-apple-system', 'Segoe UI', 'Roboto', 'sans-serif'],
      },
      colors: {
        accent: {
          DEFAULT: '#4F46E5',
          hover: '#4338CA',
          subtle: '#EEF2FF',
        },
        surface: {
          light: '#FFFFFF',
          dark: '#111827',
        },
        canvas: {
          light: '#F8FAFC',
          dark: '#0B1120',
        },
      },
    },
  },
  plugins: [],
};
