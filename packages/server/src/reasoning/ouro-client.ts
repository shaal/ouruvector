/**
 * HTTP client for the Ouro Python reasoning service.
 */

import type { OuroReasonRequest, OuroReasonResponse } from '@ouruvector/shared';

const REQUEST_TIMEOUT_MS = 60_000;

export class OuroClient {
  constructor(private readonly baseUrl: string) {}

  /**
   * Returns true if the Ouro service is reachable and healthy.
   */
  async isAvailable(): Promise<boolean> {
    try {
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), 5_000);

      const res = await fetch(`${this.baseUrl}/health`, {
        method: 'GET',
        signal: controller.signal,
      });

      clearTimeout(timer);
      return res.ok;
    } catch {
      return false;
    }
  }

  /**
   * Sends a reasoning request to the Ouro service.
   *
   * @throws Error on network / timeout / non-2xx responses.
   */
  async reason(req: OuroReasonRequest): Promise<OuroReasonResponse> {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);

    try {
      const res = await fetch(`${this.baseUrl}/reason`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(req),
        signal: controller.signal,
      });

      clearTimeout(timer);

      if (!res.ok) {
        const body = await res.text().catch(() => '');
        throw new Error(`Ouro service returned ${res.status}: ${body}`);
      }

      return (await res.json()) as OuroReasonResponse;
    } catch (err) {
      clearTimeout(timer);

      if (err instanceof DOMException && err.name === 'AbortError') {
        throw new Error(`Ouro service request timed out after ${REQUEST_TIMEOUT_MS}ms`);
      }
      throw err;
    }
  }
}
