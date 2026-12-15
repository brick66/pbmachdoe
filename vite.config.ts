import { defineConfig, type Plugin } from 'vite';
import react from '@vitejs/plugin-react';
import { VitePWA } from 'vite-plugin-pwa';

function bleDebugLoggerPlugin(): Plugin {
  return {
    name: 'ble-debug-logger',
    configureServer(server) {
      server.middlewares.use('/__ble-log', (req, res) => {
        const httpReq = req as unknown as {
          method?: string;
          on: (event: string, cb: (chunk?: unknown) => void) => void;
        };
        if (httpReq.method !== 'POST') {
          res.statusCode = 405;
          res.end('Method Not Allowed');
          return;
        }
        let body = '';
        httpReq.on('data', (chunk) => {
          body += String(chunk ?? '');
        });
        httpReq.on('end', () => {
          const line = `[${new Date().toISOString()}] ${body.trim()}\n`;
          const fsMod = 'node:fs';
          void import(/* @vite-ignore */ fsMod)
            .then((fs: { appendFileSync: (p: string, d: string, e: string) => void }) => {
              fs.appendFileSync('ble-debug.log', line, 'utf8');
            })
            .catch(() => undefined);
          res.statusCode = 204;
          res.end();
        });
      });
    },
  };
}

export default defineConfig({
  server: {
    allowedHosts: true,
  },
  plugins: [
    bleDebugLoggerPlugin(),
    react(),
    VitePWA({
      registerType: 'autoUpdate',
      includeAssets: ['icon.svg'],
      manifest: {
        name: 'Spinshot Adaptive Lab',
        short_name: 'Spinshot Lab',
        description:
          'Adaptive pickleball ball-machine DOE, BLE telemetry, and trajectory physics lab.',
        theme_color: '#0b1320',
        background_color: '#0b1320',
        display: 'standalone',
        orientation: 'any',
        start_url: '/',
        icons: [
          {
            src: 'icon.svg',
            sizes: 'any',
            type: 'image/svg+xml',
            purpose: 'any maskable',
          },
        ],
      },
      workbox: {
        globPatterns: ['**/*.{js,css,html,svg,png,ico,woff2}'],
      },
    }),
  ],
});
