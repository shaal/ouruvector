/**
 * OuroVector server entry point.
 *
 * Starts a Hono HTTP server with all routes mounted, backed by:
 *  - Local embeddings  (@xenova/transformers)
 *  - HNSW vector DB    (@ruvector/core)
 *  - GNN reranking     (@ruvector/gnn)
 *  - SONA self-learning(@ruvector/sona)
 *  - Ouro reasoning    (external Python service)
 *  - RuvLLM fallback   (@ruvector/ruvllm)
 */

import { serve } from '@hono/node-server';
import { Hono } from 'hono';
import { cors } from 'hono/cors';
import { logger } from 'hono/logger';
import { DEFAULT_SETTINGS, type AppSettings } from '@ouruvector/shared';

import { config } from './config.js';
import { Embedder } from './embeddings/embedder.js';
import { MemoryStore } from './memory/ruvector-store.js';
import { OuroClient } from './reasoning/ouro-client.js';
import { FallbackReasoner } from './reasoning/fallback.js';
import { ReasoningEngine } from './reasoning/engine.js';
import { createAskRoutes } from './routes/ask.js';
import { createDocumentRoutes } from './routes/documents.js';
import { createSettingsRoutes } from './routes/settings.js';
import { createStatsRoutes } from './routes/stats.js';

/* ------------------------------------------------------------------ */
/* Application-level settings (mutable at runtime)                     */
/* ------------------------------------------------------------------ */

let appSettings: AppSettings = { ...DEFAULT_SETTINGS };
const getSettings = (): AppSettings => appSettings;
const setSettings = (s: AppSettings): void => {
  appSettings = s;
};

/* ------------------------------------------------------------------ */
/* Bootstrap                                                           */
/* ------------------------------------------------------------------ */

async function main(): Promise<void> {
  console.log('[OuroVector] Starting server...');

  /* ---- Core services ---- */
  const embedder = Embedder.getInstance();
  const memory = new MemoryStore();
  await memory.init();

  const ouroClient = new OuroClient(config.ouroServiceUrl);
  const fallback = new FallbackReasoner();
  const engine = new ReasoningEngine(ouroClient, fallback);

  /* ---- Hono app ---- */
  const app = new Hono();

  /* Middleware */
  app.use('*', cors());
  app.use('*', logger());

  /* Health check */
  app.get('/health', (c) =>
    c.json({ status: 'ok', uptime: process.uptime() }),
  );

  /* Mount routes */
  app.route(
    '/api/ask',
    createAskRoutes({ memory, embedder, engine, getSettings }),
  );
  app.route(
    '/api/documents',
    createDocumentRoutes({ memory, embedder }),
  );
  app.route(
    '/api/settings',
    createSettingsRoutes({ getSettings, setSettings }),
  );
  app.route(
    '/api/stats',
    createStatsRoutes({ memory, getSettings }),
  );

  /* ---- Start server ---- */
  const port = config.port;
  serve({ fetch: app.fetch, port }, () => {
    console.log(`[OuroVector] Server listening on http://localhost:${port}`);
  });
}

/* ---- Run ---- */
main().catch((err) => {
  console.error('[OuroVector] Fatal error during startup:', err);
  process.exit(1);
});
