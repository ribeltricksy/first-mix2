# First Mix

A free DJ web app: two decks, a mixer, a song library, a beginner tutorial and an on-device vocal splitter.

- `index.html` – the whole app
- `stems.js` – splits a song into vocals and instrumental, on the device (see `LICENSES.md`)
- `models/`, `ort/` – the splitter's AI model and runtime, downloaded once and kept offline
- `sw.js` – keeps the app working offline
- `manifest.webmanifest`, `icon-*.png` – Home Screen app settings and icons

Netlify publishes every new commit to `main`.
