/**
 * Fallback reasoning using @ruvector/ruvllm when the Ouro Python
 * service is unreachable.
 *
 * RuvLLM in demo/local mode returns informational messages, which is
 * perfectly acceptable as a fallback.
 */

import { RuvLLM } from '@ruvector/ruvllm';

export class FallbackReasoner {
  private llm: RuvLLM;

  constructor() {
    this.llm = new RuvLLM({
      learningEnabled: true,
    });
  }

  /**
   * Generate a reasoning response using local RuvLLM.
   */
  async reason(
    context: string,
    question: string,
  ): Promise<{ answer: string; confidence: number; model: string }> {
    try {
      const prompt = context
        ? `Given the following context:\n\n${context}\n\nAnswer the question: ${question}`
        : question;

      const result = this.llm.query(prompt, {
        temperature: 0.0,
        maxTokens: 512,
      });

      const answer = result.text ?? String(result);

      return {
        answer,
        confidence: 0.5, // conservative confidence for fallback
        model: 'ruvllm-local',
      };
    } catch (err) {
      console.error('[FallbackReasoner] RuvLLM error:', err);
      return {
        answer:
          'I was unable to process this question at the moment. The primary reasoning service is unavailable and the local fallback encountered an error.',
        confidence: 0.1,
        model: 'ruvllm-local-error',
      };
    }
  }
}
