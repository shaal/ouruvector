/**
 * /api/ask routes — question answering with hybrid search + reasoning.
 */

import { Hono } from 'hono';
import { streamSSE } from 'hono/streaming';
import type { AskRequest, AskResponse } from '@ouruvector/shared';
import type { MemoryStore } from '../memory/ruvector-store.js';
import type { Embedder } from '../embeddings/embedder.js';
import type { ReasoningEngine } from '../reasoning/engine.js';
import type { AppSettings } from '@ouruvector/shared';

export function createAskRoutes(deps: {
  memory: MemoryStore;
  embedder: Embedder;
  engine: ReasoningEngine;
  getSettings: () => AppSettings;
}): Hono {
  const app = new Hono();
  const { memory, embedder, engine, getSettings } = deps;

  /* ---------------------------------------------------------------- */
  /* POST /api/ask                                                     */
  /* ---------------------------------------------------------------- */
  app.post('/', async (c) => {
    const startMs = Date.now();
    let body: AskRequest;

    try {
      body = await c.req.json<AskRequest>();
    } catch {
      return c.json({ error: 'Invalid JSON body' }, 400);
    }

    if (!body.question || typeof body.question !== 'string') {
      return c.json({ error: 'Missing or invalid "question" field' }, 400);
    }

    const settings = getSettings();

    try {
      /* 1. Embed the question */
      const queryEmbedding = await embedder.embed(body.question);

      /* 2. Hybrid search */
      const retrieved = await memory.hybridSearch(queryEmbedding, {
        k: settings.retrievalK,
        rerank: settings.gnnRerank,
      });

      /* 3. Build context from retrieved documents */
      const context = retrieved
        .map((r, i) => `[${i + 1}] ${r.content}`)
        .join('\n\n');

      /* 4. Reason */
      const result = await engine.reason(context, body.question, {
        maxLoops: body.maxLoops ?? settings.maxLoops,
        temperature: body.temperature ?? settings.temperature,
        useOuro: body.useOuro ?? settings.useOuro,
      });

      /* 5. Store interaction for self-improvement */
      await memory.storeInteraction({
        query: body.question,
        queryEmbedding,
        retrieved,
        answer: result.answer,
        loopsUsed: result.loopsUsed,
        confidence: result.confidence,
      });

      const latencyMs = Date.now() - startMs;

      const response: AskResponse = {
        answer: result.answer,
        metadata: {
          loopsUsed: result.loopsUsed,
          latencyMs,
          confidence: result.confidence,
          model: result.model,
          retrievedDocuments: retrieved.length,
          gnnReranked: settings.gnnRerank,
          exitReason: result.exitReason as AskResponse['metadata']['exitReason'],
        },
      };

      return c.json(response);
    } catch (err) {
      console.error('[/api/ask] Error:', err);
      return c.json(
        { error: err instanceof Error ? err.message : 'Internal server error' },
        500,
      );
    }
  });

  /* ---------------------------------------------------------------- */
  /* POST /api/ask/stream — SSE streaming                              */
  /* ---------------------------------------------------------------- */
  app.post('/stream', async (c) => {
    let body: AskRequest;
    try {
      body = await c.req.json<AskRequest>();
    } catch {
      return c.json({ error: 'Invalid JSON body' }, 400);
    }

    if (!body.question || typeof body.question !== 'string') {
      return c.json({ error: 'Missing or invalid "question" field' }, 400);
    }

    const settings = getSettings();

    return streamSSE(c, async (stream) => {
      const startMs = Date.now();

      try {
        /* 1. Embed */
        await stream.writeSSE({
          data: JSON.stringify({ type: 'status', message: 'Embedding question...' }),
        });
        const queryEmbedding = await embedder.embed(body.question);

        /* 2. Search */
        await stream.writeSSE({
          data: JSON.stringify({ type: 'status', message: 'Searching memory...' }),
        });
        const retrieved = await memory.hybridSearch(queryEmbedding, {
          k: settings.retrievalK,
          rerank: settings.gnnRerank,
        });

        await stream.writeSSE({
          data: JSON.stringify({ type: 'retrieval', count: retrieved.length }),
        });

        /* 3. Context */
        const context = retrieved
          .map((r, i) => `[${i + 1}] ${r.content}`)
          .join('\n\n');

        /* 4. Reason */
        await stream.writeSSE({
          data: JSON.stringify({ type: 'status', message: 'Reasoning...' }),
        });
        const result = await engine.reason(context, body.question, {
          maxLoops: body.maxLoops ?? settings.maxLoops,
          temperature: body.temperature ?? settings.temperature,
          useOuro: body.useOuro ?? settings.useOuro,
        });

        /* 5. Store interaction */
        await memory.storeInteraction({
          query: body.question,
          queryEmbedding,
          retrieved,
          answer: result.answer,
          loopsUsed: result.loopsUsed,
          confidence: result.confidence,
        });

        const latencyMs = Date.now() - startMs;

        /* 6. Stream the answer word-by-word for a fluid UX */
        const words = result.answer.split(/(\s+)/);
        for (const word of words) {
          await stream.writeSSE({
            data: JSON.stringify({ type: 'token', token: word }),
          });
        }

        /* 7. Send final metadata */
        await stream.writeSSE({
          data: JSON.stringify({
            type: 'metadata',
            loopsUsed: result.loopsUsed,
            latencyMs,
            confidence: result.confidence,
            model: result.model,
            retrievedDocuments: retrieved.length,
            gnnReranked: settings.gnnRerank,
            exitReason: result.exitReason,
          }),
        });

        await stream.writeSSE({ data: '[DONE]' });
      } catch (err) {
        console.error('[/api/ask/stream] Error:', err);
        await stream.writeSSE({
          data: JSON.stringify({
            type: 'error',
            message: err instanceof Error ? err.message : 'Internal server error',
          }),
        });
      }
    });
  });

  return app;
}
