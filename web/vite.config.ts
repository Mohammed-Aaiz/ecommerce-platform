import { defineConfig, loadEnv } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig(({ mode }) => {
  if (mode === 'mobile') {
    const { VITE_API_ORIGIN: apiOrigin } = loadEnv(mode, process.cwd())
    const url = URL.canParse(apiOrigin ?? '') ? new URL(apiOrigin) : null
    if (!url || url.protocol !== 'https:' || url.username || url.password ||
        apiOrigin.replace(/\/$/, '') !== url.origin) {
      throw new Error('Set VITE_API_ORIGIN to the HTTPS origin of the VirtualWear API.')
    }
  }
  return {
    plugins: [react()],
    build: { outDir: mode === 'mobile' ? 'dist-mobile' : 'dist' },
    server: {
      host: '127.0.0.1',
      proxy: {
        '/api': 'http://127.0.0.1:8530',
        '/garments': 'http://127.0.0.1:8530',
      },
    },
  }
})
