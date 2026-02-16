/**
 * Server configuration — reads from environment variables with sensible defaults.
 */

import { resolve } from 'node:path';

export interface ServerConfig {
  port: number;
  ouroServiceUrl: string;
  dataDir: string;
  embeddingModel: string;
}

function loadConfig(): ServerConfig {
  const port = parseInt(process.env['PORT'] ?? '3001', 10);
  const ouroServiceUrl = process.env['OURO_SERVICE_URL'] ?? 'http://localhost:8000';
  const dataDir = resolve(process.env['DATA_DIR'] ?? './data');
  const embeddingModel = process.env['EMBEDDING_MODEL'] ?? 'Xenova/bge-small-en-v1.5';

  return { port, ouroServiceUrl, dataDir, embeddingModel };
}

export const config: ServerConfig = loadConfig();
