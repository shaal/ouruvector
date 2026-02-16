/**
 * Local embedding service using @xenova/transformers.
 *
 * Provides a lazily-initialised singleton so the heavy ONNX model is only
 * loaded once across the lifetime of the process.
 */

import { config } from '../config.js';

/* ------------------------------------------------------------------ */
/* Types re-declared locally so we do not depend on @xenova/transformers
   exporting stable type declarations (the package ships JS-only).     */
/* ------------------------------------------------------------------ */

// eslint-disable-next-line @typescript-eslint/no-explicit-any
type Pipeline = any;

const EMBEDDING_DIMENSIONS = 384;

export class Embedder {
  /* ---- singleton ---- */
  private static instance: Embedder | null = null;
  static getInstance(): Embedder {
    if (!Embedder.instance) {
      Embedder.instance = new Embedder();
    }
    return Embedder.instance;
  }

  private pipeline: Pipeline | null = null;
  private loadingPromise: Promise<Pipeline> | null = null;
  private readonly model: string;

  private constructor() {
    this.model = config.embeddingModel;
  }

  /* ---- lazy model loading ---- */

  private async loadPipeline(): Promise<Pipeline> {
    if (this.pipeline) return this.pipeline;

    // Prevent multiple concurrent loads
    if (this.loadingPromise) return this.loadingPromise;

    this.loadingPromise = (async () => {
      try {
        const { pipeline } = await import('@xenova/transformers');
        const pipe = await pipeline('feature-extraction', this.model, {
          quantized: true,
        });
        this.pipeline = pipe;
        return pipe;
      } catch (err) {
        this.loadingPromise = null;
        throw new Error(
          `Failed to load embedding model "${this.model}": ${err instanceof Error ? err.message : String(err)}`,
        );
      }
    })();

    return this.loadingPromise;
  }

  /* ---- public API ---- */

  get dimensions(): number {
    return EMBEDDING_DIMENSIONS;
  }

  /**
   * Embed a single text string and return a 384-dimensional vector.
   */
  async embed(text: string): Promise<number[]> {
    const pipe = await this.loadPipeline();
    const output = await pipe(text, { pooling: 'mean', normalize: true });
    return Array.from(output.data as Float32Array).slice(0, EMBEDDING_DIMENSIONS);
  }

  /**
   * Embed an array of texts. Processes sequentially to keep memory predictable.
   */
  async embedBatch(texts: string[]): Promise<number[][]> {
    const results: number[][] = [];
    for (const text of texts) {
      results.push(await this.embed(text));
    }
    return results;
  }
}
