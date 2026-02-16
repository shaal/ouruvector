/** Shared types for OuroVector */

// ── Chat & Messaging ──

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant' | 'system';
  content: string;
  timestamp: number;
  metadata?: MessageMetadata;
}

export interface MessageMetadata {
  loopsUsed?: number;
  latencyMs?: number;
  confidence?: number;
  retrievedCount?: number;
  model?: string;
  gnnReranked?: boolean;
}

export interface ChatSession {
  id: string;
  title: string;
  messages: ChatMessage[];
  createdAt: number;
  updatedAt: number;
}

// ── Ask / Reasoning ──

export interface AskRequest {
  question: string;
  sessionId?: string;
  maxLoops?: number;
  temperature?: number;
  useOuro?: boolean;
}

export interface AskResponse {
  answer: string;
  metadata: ReasoningMetadata;
}

export interface ReasoningMetadata {
  loopsUsed: number;
  latencyMs: number;
  confidence: number;
  model: string;
  retrievedDocuments: number;
  gnnReranked: boolean;
  exitReason?: 'gate' | 'max_loops' | 'convergence';
}

export interface OuroReasonRequest {
  context: string;
  question: string;
  max_loops?: number;
  temperature?: number;
}

export interface OuroReasonResponse {
  answer: string;
  loops_used: number;
  exit_reason: string;
  confidence: number;
  trace?: LoopTrace[];
}

export interface LoopTrace {
  loop: number;
  entropy: number;
  gate_value: number;
}

// ── Documents & Ingestion ──

export interface DocumentInput {
  content: string;
  title?: string;
  source?: string;
  metadata?: Record<string, string | number | boolean>;
}

export interface StoredDocument {
  id: string;
  content: string;
  title?: string;
  source?: string;
  metadata?: Record<string, string | number | boolean>;
  embedding?: number[];
  createdAt: number;
}

export interface IngestResult {
  documentsAdded: number;
  chunksCreated: number;
  errors: string[];
}

// ── Retrieval ──

export interface RetrievalResult {
  id: string;
  content: string;
  score: number;
  metadata?: Record<string, string | number | boolean>;
  gnnScore?: number;
}

export interface HybridSearchOptions {
  k: number;
  rerank: boolean;
  includeFeedbackEdges: boolean;
  cypher?: string;
}

// ── Interactions (Self-Improvement) ──

export interface StoredInteraction {
  id: string;
  query: string;
  queryEmbedding: number[];
  retrieved: RetrievalResult[];
  answer: string;
  loopsUsed: number;
  confidence: number;
  timestamp: number;
  feedbackScore?: number;
}

// ── Settings ──

export interface AppSettings {
  modelSize: '1.4B' | '2.6B';
  maxLoops: number;
  temperature: number;
  autoFeedback: boolean;
  useOuro: boolean;
  embeddingModel: string;
  retrievalK: number;
  gnnRerank: boolean;
}

export const DEFAULT_SETTINGS: AppSettings = {
  modelSize: '2.6B',
  maxLoops: 8,
  temperature: 0.0,
  autoFeedback: true,
  useOuro: true,
  embeddingModel: 'bge-small-en-v1.5',
  retrievalK: 12,
  gnnRerank: true,
};

// ── Stats / Dashboard ──

export interface SystemStats {
  totalDocuments: number;
  totalInteractions: number;
  avgLatencyMs: number;
  avgLoopsUsed: number;
  avgConfidence: number;
  gnnPatternsLearned: number;
  memoryNodes: number;
  uptime: number;
}

export interface PerformanceDataPoint {
  timestamp: number;
  latencyMs: number;
  loopsUsed: number;
  confidence: number;
  gnnImprovement: number;
}

// ── Graph Edges ──

export interface GraphEdge {
  source: string;
  target: string;
  relation: 'RELATED_TO' | 'USED_IN_QUERY' | 'CITES' | 'SIMILAR_TO' | 'LED_TO_ANSWER';
  weight: number;
  metadata?: Record<string, unknown>;
}

// ── Export ──

export interface CognitiveContainerExport {
  version: string;
  exportedAt: number;
  documents: StoredDocument[];
  interactions: StoredInteraction[];
  edges: GraphEdge[];
  settings: AppSettings;
}
