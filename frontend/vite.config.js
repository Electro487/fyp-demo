import { defineConfig } from 'vite';
import { fileURLToPath } from 'node:url';

// Two pages: index.html = scroll intro with the 3D building,
// live.html = the live seat map (the page that used to be index.html).
export default defineConfig({
  build: {
    rollupOptions: {
      input: {
        intro: fileURLToPath(new URL('./index.html', import.meta.url)),
        live: fileURLToPath(new URL('./live.html', import.meta.url)),
      },
    },
  },
});
