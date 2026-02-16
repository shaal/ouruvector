/**
 * /api/stats routes — system statistics, performance history, graph edges, export.
 */

import { Hono } from 'hono';
import type {
  AppSettings,
  CognitiveContainerExport,
  SystemStats,
} from '@ouruvector/shared';
import type { MemoryStore } from '../memory/ruvector-store.js';

const SERVER_START = Date.now();

export function createStatsRoutes(deps: {
  memory: MemoryStore;
  getSettings: () => AppSettings;
}): Hono {
  const app = new Hono();
  const { memory, getSettings } = deps;

  /* GET /api/stats */
  app.get('/', async (c) => {
    const raw = await memory.getStats();
    const interactions = memory.getAllInteractions();
    const perfHistory = await memory.getPerformanceHistory();

    const avgLatencyMs =
      perfHistory.length > 0
        ? perfHistory.reduce((sum, p) => sum + p.latencyMs, 0) / perfHistory.length
        : 0;
    const avgLoopsUsed =
      interactions.length > 0
        ? interactions.reduce((sum, i) => sum + i.loopsUsed, 0) / interactions.length
        : 0;
    const avgConfidence =
      interactions.length > 0
        ? interactions.reduce((sum, i) => sum + i.confidence, 0) / interactions.length
        : 0;

    const stats: SystemStats = {
      totalDocuments: raw.totalDocuments,
      totalInteractions: raw.totalInteractions,
      avgLatencyMs: Math.round(avgLatencyMs),
      avgLoopsUsed: Math.round(avgLoopsUsed * 100) / 100,
      avgConfidence: Math.round(avgConfidence * 1000) / 1000,
      gnnPatternsLearned: raw.gnnPatternsLearned,
      memoryNodes: raw.memoryNodes,
      uptime: Date.now() - SERVER_START,
    };

    return c.json(stats);
  });

  /* GET /api/stats/performance */
  app.get('/performance', async (c) => {
    const history = await memory.getPerformanceHistory();
    return c.json(history);
  });

  /* GET /api/stats/edges */
  app.get('/edges', async (c) => {
    const edges = await memory.getEdges();
    return c.json(edges);
  });

  /* POST /api/export — cognitive container export (.rvf) */
  app.post('/export', async (c) => {
    const docs = memory.getAllDocuments();
    const interactions = memory.getAllInteractions();
    const edges = await memory.getEdges();
    const settings = getSettings();

    const payload: CognitiveContainerExport = {
      version: '1.0.0',
      exportedAt: Date.now(),
      documents: docs,
      interactions,
      edges,
      settings,
    };

    c.header('Content-Type', 'application/json');
    c.header(
      'Content-Disposition',
      `attachment; filename="ouruvector-export-${Date.now()}.rvf"`,
    );

    return c.json(payload);
  });

  return app;
}
