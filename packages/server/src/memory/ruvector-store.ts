/**
 * MemoryStore — the core persistence + retrieval layer for OuroVector.
 *
 * Integrates:
 *  - @ruvector/core   VectorDb   (HNSW vector storage)
 *  - @ruvector/gnn    differentiableSearch  (GNN-based reranking)
 *  - @ruvector/sona   SonaEngine (self-learning trajectory tracking)
 *
 * Documents & interactions are kept in-memory maps and also persisted to the
 * configured data directory as JSON files so they survive restarts.
 */

import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import ruvectorCore from '@ruvector/core';
const { VectorDb } = ruvectorCore as { VectorDb: typeof import('@ruvector/core').VectorDb };
import ruvectorGnn from '@ruvector/gnn';
const { RuvectorLayer, differentiableSearch } = ruvectorGnn as typeof import('@ruvector/gnn');
import ruvectorSona from '@ruvector/sona';
const { SonaEngine } = ruvectorSona as { SonaEngine: typeof import('@ruvector/sona').SonaEngine };
import { nanoid } from 'nanoid';
import type {
  GraphEdge,
  PerformanceDataPoint,
  RetrievalResult,
  StoredDocument,
  StoredInteraction,
} from '@ouruvector/shared';
import { config } from '../config.js';

/* ------------------------------------------------------------------ */
/* Persistence helpers                                                 */
/* ------------------------------------------------------------------ */

function ensureDir(dir: string): void {
  if (!existsSync(dir)) {
    mkdirSync(dir, { recursive: true });
  }
}

function loadJson<T>(path: string, fallback: T): T {
  try {
    if (existsSync(path)) {
      return JSON.parse(readFileSync(path, 'utf-8')) as T;
    }
  } catch {
    /* corrupt file — start fresh */
  }
  return fallback;
}

function saveJson(path: string, data: unknown): void {
  try {
    writeFileSync(path, JSON.stringify(data, null, 2), 'utf-8');
  } catch (err) {
    console.error(`[MemoryStore] Failed to persist ${path}:`, err);
  }
}

/* ------------------------------------------------------------------ */
/* Constants                                                           */
/* ------------------------------------------------------------------ */

const DIMENSIONS = 384;

/* ------------------------------------------------------------------ */
/* MemoryStore                                                         */
/* ------------------------------------------------------------------ */

export class MemoryStore {
  /* --- backing stores --- */
  private vectorDb!: VectorDb;
  private gnnLayer!: RuvectorLayer;
  private sona!: SonaEngine;

  /* --- in-memory maps --- */
  private documents = new Map<string, StoredDocument>();
  private interactions = new Map<string, StoredInteraction>();
  private edges: GraphEdge[] = [];
  private performanceHistory: PerformanceDataPoint[] = [];

  /* --- file paths --- */
  private docsPath!: string;
  private interactionsPath!: string;
  private edgesPath!: string;
  private perfPath!: string;
  private dataDir!: string;

  private initialised = false;

  /* ================================================================ */
  /* Initialisation                                                    */
  /* ================================================================ */

  async init(): Promise<void> {
    if (this.initialised) return;

    this.dataDir = config.dataDir;
    ensureDir(this.dataDir);

    /* persistence paths */
    this.docsPath = join(this.dataDir, 'documents.json');
    this.interactionsPath = join(this.dataDir, 'interactions.json');
    this.edgesPath = join(this.dataDir, 'edges.json');
    this.perfPath = join(this.dataDir, 'performance.json');

    /* ----- ruvector core (HNSW) ----- */
    this.vectorDb = new VectorDb({
      dimensions: DIMENSIONS,
      storagePath: join(this.dataDir, 'hnsw'),
      distanceMetric: 'Cosine',
    });

    /* ----- ruvector gnn ----- */
    this.gnnLayer = new RuvectorLayer(DIMENSIONS, DIMENSIONS, 4, 0.1);

    /* ----- ruvector sona ----- */
    this.sona = new SonaEngine(DIMENSIONS);

    /* ----- rehydrate persisted data ----- */
    const savedDocs = loadJson<StoredDocument[]>(this.docsPath, []);
    for (const doc of savedDocs) {
      this.documents.set(doc.id, doc);
    }

    const savedInteractions = loadJson<StoredInteraction[]>(this.interactionsPath, []);
    for (const inter of savedInteractions) {
      this.interactions.set(inter.id, inter);
    }

    this.edges = loadJson<GraphEdge[]>(this.edgesPath, []);
    this.performanceHistory = loadJson<PerformanceDataPoint[]>(this.perfPath, []);

    /* Re-insert document embeddings into the HNSW index so searches work
       after a restart. */
    for (const doc of this.documents.values()) {
      if (doc.embedding) {
        try {
          await this.vectorDb.insert({ id: doc.id, vector: new Float32Array(doc.embedding) });
        } catch {
          /* duplicate id — already present */
        }
      }
    }

    this.initialised = true;
    console.log(
      `[MemoryStore] Initialised — ${this.documents.size} docs, ${this.interactions.size} interactions`,
    );
  }

  /* ================================================================ */
  /* Document storage                                                  */
  /* ================================================================ */

  async storeDocument(doc: {
    content: string;
    embedding: number[];
    title?: string;
    source?: string;
    metadata?: Record<string, string | number | boolean>;
  }): Promise<string> {
    const id = nanoid();

    const stored: StoredDocument = {
      id,
      content: doc.content,
      title: doc.title,
      source: doc.source,
      metadata: doc.metadata,
      embedding: doc.embedding,
      createdAt: Date.now(),
    };

    /* HNSW insert — native binding requires Float32Array */
    await this.vectorDb.insert({ id, vector: new Float32Array(doc.embedding) });

    /* In-memory + persist */
    this.documents.set(id, stored);
    this.persistDocuments();

    return id;
  }

  getDocument(id: string): StoredDocument | undefined {
    return this.documents.get(id);
  }

  getAllDocuments(): StoredDocument[] {
    return Array.from(this.documents.values());
  }

  async deleteDocument(id: string): Promise<boolean> {
    const existed = this.documents.delete(id);
    if (existed) {
      this.persistDocuments();
    }
    return existed;
  }

  /* ================================================================ */
  /* Hybrid search: HNSW -> GNN rerank                                 */
  /* ================================================================ */

  async hybridSearch(
    queryEmbedding: number[],
    options: { k: number; rerank: boolean },
  ): Promise<RetrievalResult[]> {
    const searchK = options.rerank ? options.k * 3 : options.k;

    /* 1. HNSW vector search */
    const hnswResults = await this.vectorDb.search({
      vector: new Float32Array(queryEmbedding),
      k: Math.min(searchK, Math.max(this.documents.size, 1)),
      efSearch: 128,
    });

    /* Build initial results with document content */
    let results: RetrievalResult[] = [];
    for (const r of hnswResults) {
      const doc = this.documents.get(r.id);
      if (!doc) continue;
      results.push({
        id: r.id,
        content: doc.content,
        score: r.score,
        metadata: doc.metadata,
      });
    }

    /* 2. GNN reranking */
    if (options.rerank && results.length > 1) {
      try {
        const candidateEmbeddings = results.map((r) => {
          const doc = this.documents.get(r.id);
          return doc?.embedding ?? new Array<number>(DIMENSIONS).fill(0);
        });

        const gnnResult = differentiableSearch(
          queryEmbedding,
          candidateEmbeddings,
          Math.min(options.k, results.length),
          0.1,
        );

        /* gnnResult is { indices: number[], weights: number[] } */
        for (let i = 0; i < gnnResult.indices.length; i++) {
          const idx = gnnResult.indices[i]!;
          const weight = gnnResult.weights[i] ?? 0;
          if (idx < results.length) {
            results[idx]!.gnnScore = weight;
            /* Blend: 60 % HNSW + 40 % GNN */
            results[idx]!.score = results[idx]!.score * 0.6 + weight * 0.4;
          }
        }
      } catch (err) {
        console.warn('[MemoryStore] GNN reranking failed, using HNSW scores:', err);
      }
    }

    /* Sort descending by final score and trim */
    results.sort((a, b) => b.score - a.score);
    results = results.slice(0, options.k);

    /* 3. SONA trajectory tracking */
    try {
      const tid = this.sona.beginTrajectory(queryEmbedding);
      for (const r of results) {
        const doc = this.documents.get(r.id);
        const embedding = doc?.embedding ?? new Array(DIMENSIONS).fill(0);
        this.sona.addTrajectoryStep(
          tid,
          embedding, /* activations */
          queryEmbedding, /* weights */
          r.score, /* reward */
        );
      }
      this.sona.endTrajectory(tid, results.length > 0 ? results[0]!.score : 0);
    } catch (err) {
      console.warn('[MemoryStore] SONA trajectory tracking failed:', err);
    }

    return results;
  }

  /* ================================================================ */
  /* Interaction storage (self-improvement)                            */
  /* ================================================================ */

  async storeInteraction(interaction: {
    query: string;
    queryEmbedding: number[];
    retrieved: RetrievalResult[];
    answer: string;
    loopsUsed: number;
    confidence: number;
  }): Promise<string> {
    const id = nanoid();

    const stored: StoredInteraction = {
      id,
      query: interaction.query,
      queryEmbedding: interaction.queryEmbedding,
      retrieved: interaction.retrieved,
      answer: interaction.answer,
      loopsUsed: interaction.loopsUsed,
      confidence: interaction.confidence,
      timestamp: Date.now(),
    };

    this.interactions.set(id, stored);
    this.persistInteractions();

    /* Store query embedding in HNSW so future similar queries benefit */
    try {
      await this.vectorDb.insert({ id: `interaction:${id}`, vector: new Float32Array(interaction.queryEmbedding) });
    } catch {
      /* non-critical */
    }

    /* ---- Build graph edges ---- */
    for (const doc of interaction.retrieved) {
      this.edges.push({
        source: id,
        target: doc.id,
        relation: 'USED_IN_QUERY',
        weight: doc.score,
        metadata: { confidence: interaction.confidence },
      });
    }

    this.edges.push({
      source: id,
      target: `answer:${id}`,
      relation: 'LED_TO_ANSWER',
      weight: interaction.confidence,
      metadata: { loopsUsed: interaction.loopsUsed },
    });

    this.persistEdges();

    /* ---- Performance history ---- */
    const gnnImprovement =
      interaction.retrieved.length > 0
        ? interaction.retrieved.reduce(
            (sum, r) => sum + (r.gnnScore !== undefined ? Math.abs(r.gnnScore - r.score) : 0),
            0,
          ) / interaction.retrieved.length
        : 0;

    this.performanceHistory.push({
      timestamp: Date.now(),
      latencyMs: 0, // filled by caller if desired
      loopsUsed: interaction.loopsUsed,
      confidence: interaction.confidence,
      gnnImprovement,
    });

    this.persistPerformance();

    return id;
  }

  /* ================================================================ */
  /* Stats                                                             */
  /* ================================================================ */

  async getStats(): Promise<{
    totalDocuments: number;
    totalInteractions: number;
    gnnPatternsLearned: number;
    memoryNodes: number;
  }> {
    return {
      totalDocuments: this.documents.size,
      totalInteractions: this.interactions.size,
      gnnPatternsLearned: this.edges.filter((e) => e.relation === 'USED_IN_QUERY').length,
      memoryNodes: this.documents.size + this.interactions.size,
    };
  }

  async getEdges(): Promise<GraphEdge[]> {
    return this.edges;
  }

  async getPerformanceHistory(): Promise<PerformanceDataPoint[]> {
    return this.performanceHistory;
  }

  /* ================================================================ */
  /* Export helpers                                                     */
  /* ================================================================ */

  getAllInteractions(): StoredInteraction[] {
    return Array.from(this.interactions.values());
  }

  /* ================================================================ */
  /* Persistence (private)                                             */
  /* ================================================================ */

  private persistDocuments(): void {
    saveJson(this.docsPath, Array.from(this.documents.values()));
  }

  private persistInteractions(): void {
    saveJson(this.interactionsPath, Array.from(this.interactions.values()));
  }

  private persistEdges(): void {
    saveJson(this.edgesPath, this.edges);
  }

  private persistPerformance(): void {
    saveJson(this.perfPath, this.performanceHistory);
  }
}
