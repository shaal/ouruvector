/**
 * /api/settings routes — read and update application settings.
 */

import { Hono } from 'hono';
import { z } from 'zod';
import { DEFAULT_SETTINGS, type AppSettings } from '@ouruvector/shared';

const settingsSchema = z.object({
  modelSize: z.enum(['1.4B', '2.6B']).optional(),
  maxLoops: z.number().int().min(1).max(64).optional(),
  temperature: z.number().min(0).max(2).optional(),
  autoFeedback: z.boolean().optional(),
  useOuro: z.boolean().optional(),
  embeddingModel: z.string().min(1).optional(),
  retrievalK: z.number().int().min(1).max(100).optional(),
  gnnRerank: z.boolean().optional(),
});

export function createSettingsRoutes(deps: {
  getSettings: () => AppSettings;
  setSettings: (s: AppSettings) => void;
}): Hono {
  const app = new Hono();
  const { getSettings, setSettings } = deps;

  /* GET /api/settings */
  app.get('/', (c) => {
    return c.json(getSettings());
  });

  /* PUT /api/settings */
  app.put('/', async (c) => {
    let body: unknown;
    try {
      body = await c.req.json();
    } catch {
      return c.json({ error: 'Invalid JSON body' }, 400);
    }

    const parsed = settingsSchema.safeParse(body);
    if (!parsed.success) {
      return c.json(
        {
          error: 'Validation failed',
          details: parsed.error.issues.map((i) => ({
            path: i.path.join('.'),
            message: i.message,
          })),
        },
        400,
      );
    }

    const current = getSettings();
    const updated: AppSettings = {
      ...current,
      ...parsed.data,
    };

    setSettings(updated);
    return c.json(updated);
  });

  /* POST /api/settings/reset */
  app.post('/reset', (c) => {
    setSettings({ ...DEFAULT_SETTINGS });
    return c.json(DEFAULT_SETTINGS);
  });

  return app;
}
