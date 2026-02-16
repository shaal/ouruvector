/**
 * /api/documents routes — document ingestion, listing, deletion.
 */

import { Hono } from 'hono';
import type { DocumentInput, IngestResult, StoredDocument } from '@ouruvector/shared';
import type { MemoryStore } from '../memory/ruvector-store.js';
import type { Embedder } from '../embeddings/embedder.js';

/** Split text into paragraphs, filtering out blanks. */
function chunkByParagraph(text: string): string[] {
  return text
    .split(/\n\s*\n/)
    .map((p) => p.trim())
    .filter((p) => p.length > 0);
}

export function createDocumentRoutes(deps: {
  memory: MemoryStore;
  embedder: Embedder;
}): Hono {
  const app = new Hono();
  const { memory, embedder } = deps;

  /* ---------------------------------------------------------------- */
  /* POST /api/documents — ingest documents                            */
  /* ---------------------------------------------------------------- */
  app.post('/', async (c) => {
    let body: DocumentInput | DocumentInput[];

    try {
      body = await c.req.json();
    } catch {
      return c.json({ error: 'Invalid JSON body' }, 400);
    }

    const inputs: DocumentInput[] = Array.isArray(body) ? body : [body];

    if (inputs.length === 0) {
      return c.json({ error: 'No documents provided' }, 400);
    }

    const result: IngestResult = {
      documentsAdded: 0,
      chunksCreated: 0,
      errors: [],
    };

    for (const input of inputs) {
      if (!input.content || typeof input.content !== 'string') {
        result.errors.push('Skipped document with missing or invalid content');
        continue;
      }

      try {
        /* Chunk the document by paragraph */
        const chunks = chunkByParagraph(input.content);

        if (chunks.length === 0) {
          result.errors.push(
            `Document "${input.title ?? '(untitled)'}" produced no chunks`,
          );
          continue;
        }

        /* Embed all chunks */
        const embeddings = await embedder.embedBatch(chunks);

        /* Store each chunk as a separate document */
        for (let i = 0; i < chunks.length; i++) {
          await memory.storeDocument({
            content: chunks[i]!,
            embedding: embeddings[i]!,
            title: input.title
              ? chunks.length > 1
                ? `${input.title} [chunk ${i + 1}/${chunks.length}]`
                : input.title
              : undefined,
            source: input.source,
            metadata: input.metadata,
          });
          result.chunksCreated++;
        }

        result.documentsAdded++;
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        result.errors.push(
          `Failed to ingest "${input.title ?? '(untitled)'}": ${msg}`,
        );
      }
    }

    const status = result.errors.length > 0 && result.documentsAdded === 0 ? 400 : 200;
    return c.json(result, status);
  });

  /* ---------------------------------------------------------------- */
  /* GET /api/documents — list all documents                           */
  /* ---------------------------------------------------------------- */
  app.get('/', (c) => {
    const docs: StoredDocument[] = memory.getAllDocuments();

    /* Strip embeddings from the response to save bandwidth */
    const stripped = docs.map(({ embedding: _embedding, ...rest }) => rest);

    return c.json(stripped);
  });

  /* ---------------------------------------------------------------- */
  /* DELETE /api/documents/:id — delete a single document              */
  /* ---------------------------------------------------------------- */
  app.delete('/:id', async (c) => {
    const id = c.req.param('id');
    const deleted = await memory.deleteDocument(id);

    if (!deleted) {
      return c.json({ error: 'Document not found' }, 404);
    }

    return c.json({ deleted: true, id });
  });

  return app;
}
