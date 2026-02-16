import { create } from 'zustand';
import type {
  AppSettings,
  ChatMessage,
  ChatSession,
  SystemStats,
  StoredDocument,
  PerformanceDataPoint,
  GraphEdge,
} from '@ouruvector/shared';
import { DEFAULT_SETTINGS } from '@ouruvector/shared';

export type View = 'chat' | 'documents' | 'dashboard' | 'settings';

function generateId(): string {
  return crypto.randomUUID?.() ?? Math.random().toString(36).slice(2, 11);
}

interface AppState {
  /* Navigation */
  currentView: View;
  sidebarOpen: boolean;

  /* Chat */
  sessions: ChatSession[];
  activeSessionId: string | null;

  /* Settings */
  settings: AppSettings;

  /* Stats */
  stats: SystemStats | null;
  performanceData: PerformanceDataPoint[];
  edges: GraphEdge[];

  /* Documents */
  documents: StoredDocument[];

  /* Loading flags */
  isStreaming: boolean;

  /* Actions: navigation */
  setView: (view: View) => void;
  setSidebarOpen: (open: boolean) => void;
  toggleSidebar: () => void;

  /* Actions: sessions */
  createSession: () => string;
  setActiveSession: (id: string) => void;
  deleteSession: (id: string) => void;
  updateSessionTitle: (id: string, title: string) => void;

  /* Actions: messages */
  addMessage: (sessionId: string, message: ChatMessage) => void;
  updateLastAssistantMessage: (sessionId: string, content: string, metadata?: ChatMessage['metadata']) => void;

  /* Actions: streaming */
  setIsStreaming: (streaming: boolean) => void;

  /* Actions: settings */
  updateSettings: (settings: Partial<AppSettings>) => void;
  setSettings: (settings: AppSettings) => void;

  /* Actions: data fetching */
  setStats: (stats: SystemStats) => void;
  setPerformanceData: (data: PerformanceDataPoint[]) => void;
  setEdges: (edges: GraphEdge[]) => void;
  setDocuments: (docs: StoredDocument[]) => void;

  /* Actions: API helpers */
  fetchSettings: () => Promise<void>;
  fetchStats: () => Promise<void>;
  fetchPerformanceData: () => Promise<void>;
  fetchEdges: () => Promise<void>;
  fetchDocuments: () => Promise<void>;
  saveSettings: () => Promise<void>;
}

export const useAppStore = create<AppState>((set, get) => ({
  /* Initial state */
  currentView: 'chat',
  sidebarOpen: true,
  sessions: [],
  activeSessionId: null,
  settings: { ...DEFAULT_SETTINGS },
  stats: null,
  performanceData: [],
  edges: [],
  documents: [],
  isStreaming: false,

  /* Navigation */
  setView: (view) => set({ currentView: view }),
  setSidebarOpen: (open) => set({ sidebarOpen: open }),
  toggleSidebar: () => set((s) => ({ sidebarOpen: !s.sidebarOpen })),

  /* Sessions */
  createSession: () => {
    const id = generateId();
    const session: ChatSession = {
      id,
      title: 'New Chat',
      messages: [],
      createdAt: Date.now(),
      updatedAt: Date.now(),
    };
    set((s) => ({
      sessions: [session, ...s.sessions],
      activeSessionId: id,
      currentView: 'chat',
    }));
    return id;
  },

  setActiveSession: (id) => set({ activeSessionId: id, currentView: 'chat' }),

  deleteSession: (id) =>
    set((s) => {
      const sessions = s.sessions.filter((sess) => sess.id !== id);
      const activeSessionId =
        s.activeSessionId === id
          ? sessions[0]?.id ?? null
          : s.activeSessionId;
      return { sessions, activeSessionId };
    }),

  updateSessionTitle: (id, title) =>
    set((s) => ({
      sessions: s.sessions.map((sess) =>
        sess.id === id ? { ...sess, title, updatedAt: Date.now() } : sess,
      ),
    })),

  /* Messages */
  addMessage: (sessionId, message) =>
    set((s) => ({
      sessions: s.sessions.map((sess) =>
        sess.id === sessionId
          ? {
              ...sess,
              messages: [...sess.messages, message],
              updatedAt: Date.now(),
              title:
                sess.messages.length === 0 && message.role === 'user'
                  ? message.content.slice(0, 50) + (message.content.length > 50 ? '...' : '')
                  : sess.title,
            }
          : sess,
      ),
    })),

  updateLastAssistantMessage: (sessionId, content, metadata) =>
    set((s) => ({
      sessions: s.sessions.map((sess) => {
        if (sess.id !== sessionId) return sess;
        const messages = [...sess.messages];
        const lastIdx = messages.length - 1;
        if (lastIdx >= 0 && messages[lastIdx].role === 'assistant') {
          messages[lastIdx] = {
            ...messages[lastIdx],
            content,
            ...(metadata ? { metadata } : {}),
          };
        }
        return { ...sess, messages, updatedAt: Date.now() };
      }),
    })),

  /* Streaming */
  setIsStreaming: (streaming) => set({ isStreaming: streaming }),

  /* Settings */
  updateSettings: (partial) =>
    set((s) => ({ settings: { ...s.settings, ...partial } })),
  setSettings: (settings) => set({ settings }),

  /* Data setters */
  setStats: (stats) => set({ stats }),
  setPerformanceData: (performanceData) => set({ performanceData }),
  setEdges: (edges) => set({ edges }),
  setDocuments: (documents) => set({ documents }),

  /* API helpers */
  fetchSettings: async () => {
    try {
      const res = await fetch('/api/settings');
      if (res.ok) {
        const settings: AppSettings = await res.json();
        set({ settings });
      }
    } catch {
      /* Settings unavailable -- keep defaults */
    }
  },

  fetchStats: async () => {
    try {
      const res = await fetch('/api/stats');
      if (res.ok) {
        const stats: SystemStats = await res.json();
        set({ stats });
      }
    } catch {
      /* Stats unavailable */
    }
  },

  fetchPerformanceData: async () => {
    try {
      const res = await fetch('/api/stats/performance');
      if (res.ok) {
        const data: PerformanceDataPoint[] = await res.json();
        set({ performanceData: data });
      }
    } catch {
      /* Performance data unavailable */
    }
  },

  fetchEdges: async () => {
    try {
      const res = await fetch('/api/stats/edges');
      if (res.ok) {
        const edges: GraphEdge[] = await res.json();
        set({ edges });
      }
    } catch {
      /* Edges unavailable */
    }
  },

  fetchDocuments: async () => {
    try {
      const res = await fetch('/api/documents');
      if (res.ok) {
        const docs: StoredDocument[] = await res.json();
        set({ documents: docs });
      }
    } catch {
      /* Documents unavailable */
    }
  },

  saveSettings: async () => {
    const { settings } = get();
    try {
      await fetch('/api/settings', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(settings),
      });
    } catch {
      /* Save failed silently -- toast could be added */
    }
  },
}));
