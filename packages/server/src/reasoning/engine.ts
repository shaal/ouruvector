/**
 * ReasoningEngine — orchestrates the Ouro Python service and the
 * local RuvLLM fallback into a single reasoning interface.
 */

import type { OuroClient } from './ouro-client.js';
import type { FallbackReasoner } from './fallback.js';

export interface ReasoningResult {
  answer: string;
  loopsUsed: number;
  confidence: number;
  model: string;
  exitReason?: string;
}

export interface ReasoningOptions {
  maxLoops?: number;
  temperature?: number;
  useOuro?: boolean;
}

export class ReasoningEngine {
  constructor(
    private readonly ouroClient: OuroClient,
    private readonly fallback: FallbackReasoner,
  ) {}

  /**
   * Run a reasoning pass.
   *
   * 1. If `useOuro` is true and the Ouro service is available, delegate there.
   * 2. Otherwise fall back to RuvLLM.
   */
  async reason(
    context: string,
    question: string,
    options: ReasoningOptions = {},
  ): Promise<ReasoningResult> {
    const { maxLoops = 8, temperature = 0.0, useOuro = true } = options;

    /* ---- Attempt Ouro service ---- */
    if (useOuro) {
      try {
        const available = await this.ouroClient.isAvailable();
        if (available) {
          const res = await this.ouroClient.reason({
            context,
            question,
            max_loops: maxLoops,
            temperature,
          });

          return {
            answer: res.answer,
            loopsUsed: res.loops_used,
            confidence: res.confidence,
            model: 'ouro',
            exitReason: res.exit_reason,
          };
        }
      } catch (err) {
        console.warn(
          '[ReasoningEngine] Ouro service failed, falling back:',
          err instanceof Error ? err.message : err,
        );
      }
    }

    /* ---- Fallback ---- */
    const fb = await this.fallback.reason(context, question);

    return {
      answer: fb.answer,
      loopsUsed: 1,
      confidence: fb.confidence,
      model: fb.model,
      exitReason: 'fallback',
    };
  }
}
