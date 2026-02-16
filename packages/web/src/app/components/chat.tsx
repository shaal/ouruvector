'use client';

import { useState, useRef, useEffect, useCallback } from 'react';
import { Send, Zap, Clock, BarChart3, Cpu, RotateCcw, Brain } from 'lucide-react';
import ReactMarkdown from 'react-markdown';
import type { ChatMessage } from '@ouruvector/shared';
import { useAppStore } from '../store';

function generateId(): string {
  return crypto.randomUUID?.() ?? Math.random().toString(36).slice(2, 11);
}

function formatTime(ts: number): string {
  return new Date(ts).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
}

function LoadingDots() {
  return (
    <span className="inline-flex items-center gap-1">
      <span className="loading-dot inline-block h-2 w-2 rounded-full bg-accent-purple" />
      <span className="loading-dot inline-block h-2 w-2 rounded-full bg-accent-purple" />
      <span className="loading-dot inline-block h-2 w-2 rounded-full bg-accent-purple" />
    </span>
  );
}

interface MessageBubbleProps {
  message: ChatMessage;
}

function MessageBubble({ message }: MessageBubbleProps) {
  const isUser = message.role === 'user';
  const meta = message.metadata;

  return (
    <div
      className={`animate-fade-in flex w-full ${isUser ? 'justify-end' : 'justify-start'}`}
    >
      <div
        className={`
          max-w-[85%] rounded-2xl px-4 py-3 sm:max-w-[75%] lg:max-w-[65%]
          ${
            isUser
              ? 'rounded-br-md bg-accent-purple text-white'
              : 'rounded-bl-md border border-border-default bg-bg-tertiary text-text-primary'
          }
        `}
      >
        {/* Role label */}
        <div className="mb-1 flex items-center gap-2">
          {!isUser && <Brain className="h-3.5 w-3.5 text-accent-purple-light" />}
          <span
            className={`text-xs font-semibold ${
              isUser ? 'text-white/70' : 'text-accent-purple-light'
            }`}
          >
            {isUser ? 'You' : 'OuroVector'}
          </span>
          <span
            className={`ml-auto text-[10px] ${
              isUser ? 'text-white/50' : 'text-text-tertiary'
            }`}
          >
            {formatTime(message.timestamp)}
          </span>
        </div>

        {/* Content */}
        {message.content ? (
          isUser ? (
            <p className="whitespace-pre-wrap text-sm leading-relaxed">{message.content}</p>
          ) : (
            <div className="prose-assistant text-sm">
              <ReactMarkdown>{message.content}</ReactMarkdown>
            </div>
          )
        ) : (
          !isUser && (
            <div className="py-1">
              <LoadingDots />
            </div>
          )
        )}

        {/* Metadata chips */}
        {!isUser && meta && (meta.loopsUsed || meta.latencyMs || meta.confidence) && (
          <div className="mt-2 flex flex-wrap gap-1.5 border-t border-border-subtle pt-2">
            {meta.loopsUsed != null && (
              <span className="inline-flex items-center gap-1 rounded-full bg-bg-primary/60 px-2 py-0.5 text-[10px] font-medium text-text-secondary">
                <RotateCcw className="h-2.5 w-2.5" />
                {meta.loopsUsed} loops
              </span>
            )}
            {meta.latencyMs != null && (
              <span className="inline-flex items-center gap-1 rounded-full bg-bg-primary/60 px-2 py-0.5 text-[10px] font-medium text-text-secondary">
                <Clock className="h-2.5 w-2.5" />
                {meta.latencyMs}ms
              </span>
            )}
            {meta.confidence != null && (
              <span className="inline-flex items-center gap-1 rounded-full bg-bg-primary/60 px-2 py-0.5 text-[10px] font-medium text-text-secondary">
                <BarChart3 className="h-2.5 w-2.5" />
                {(meta.confidence * 100).toFixed(0)}%
              </span>
            )}
            {meta.model && (
              <span className="inline-flex items-center gap-1 rounded-full bg-bg-primary/60 px-2 py-0.5 text-[10px] font-medium text-text-secondary">
                <Cpu className="h-2.5 w-2.5" />
                {meta.model}
              </span>
            )}
            {meta.gnnReranked && (
              <span className="inline-flex items-center gap-1 rounded-full bg-accent-green/15 px-2 py-0.5 text-[10px] font-medium text-accent-green">
                <Zap className="h-2.5 w-2.5" />
                GNN
              </span>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

export default function Chat() {
  const sessions = useAppStore((s) => s.sessions);
  const activeSessionId = useAppStore((s) => s.activeSessionId);
  const createSession = useAppStore((s) => s.createSession);
  const addMessage = useAppStore((s) => s.addMessage);
  const updateLastAssistantMessage = useAppStore((s) => s.updateLastAssistantMessage);
  const isStreaming = useAppStore((s) => s.isStreaming);
  const setIsStreaming = useAppStore((s) => s.setIsStreaming);
  const settings = useAppStore((s) => s.settings);

  const [input, setInput] = useState('');
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);

  const activeSession = sessions.find((s) => s.id === activeSessionId) ?? null;

  const scrollToBottom = useCallback(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, []);

  useEffect(() => {
    scrollToBottom();
  }, [activeSession?.messages.length, scrollToBottom]);

  /* Also scroll during streaming updates */
  useEffect(() => {
    if (isStreaming) {
      scrollToBottom();
    }
  });

  const handleSend = useCallback(async () => {
    const text = input.trim();
    if (!text || isStreaming) return;

    let sessionId = activeSessionId;
    if (!sessionId) {
      sessionId = createSession();
    }

    const userMsg: ChatMessage = {
      id: generateId(),
      role: 'user',
      content: text,
      timestamp: Date.now(),
    };
    addMessage(sessionId, userMsg);
    setInput('');

    /* Create placeholder assistant message */
    const assistantMsg: ChatMessage = {
      id: generateId(),
      role: 'assistant',
      content: '',
      timestamp: Date.now(),
    };
    addMessage(sessionId, assistantMsg);
    setIsStreaming(true);

    try {
      const res = await fetch('/api/ask/stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          question: text,
          sessionId,
          maxLoops: settings.maxLoops,
          temperature: settings.temperature,
          useOuro: settings.useOuro,
        }),
      });

      if (!res.ok) {
        /* Fallback to non-streaming */
        const fallbackRes = await fetch('/api/ask', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            question: text,
            sessionId,
            maxLoops: settings.maxLoops,
            temperature: settings.temperature,
            useOuro: settings.useOuro,
          }),
        });

        if (fallbackRes.ok) {
          const data = await fallbackRes.json();
          updateLastAssistantMessage(sessionId, data.answer, {
            loopsUsed: data.metadata?.loopsUsed,
            latencyMs: data.metadata?.latencyMs,
            confidence: data.metadata?.confidence,
            model: data.metadata?.model,
            gnnReranked: data.metadata?.gnnReranked,
            retrievedCount: data.metadata?.retrievedDocuments,
          });
        } else {
          updateLastAssistantMessage(
            sessionId,
            'Sorry, something went wrong. Please try again.',
          );
        }
        setIsStreaming(false);
        return;
      }

      const reader = res.body?.getReader();
      const decoder = new TextDecoder();
      let accumulated = '';
      let finalMeta: ChatMessage['metadata'] | undefined;

      if (reader) {
        let buffer = '';
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;

          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split('\n');
          buffer = lines.pop() ?? '';

          for (const line of lines) {
            if (line.startsWith('data: ')) {
              const payload = line.slice(6).trim();
              if (payload === '[DONE]') continue;

              try {
                const parsed = JSON.parse(payload);
                if (parsed.type === 'token' && parsed.token) {
                  accumulated += parsed.token;
                  updateLastAssistantMessage(sessionId!, accumulated);
                } else if (parsed.type === 'metadata') {
                  finalMeta = {
                    loopsUsed: parsed.loopsUsed,
                    latencyMs: parsed.latencyMs,
                    confidence: parsed.confidence,
                    model: parsed.model,
                    gnnReranked: parsed.gnnReranked,
                    retrievedCount: parsed.retrievedDocuments,
                  };
                } else if (parsed.type === 'error') {
                  accumulated += `\n\n_Error: ${parsed.message}_`;
                  updateLastAssistantMessage(sessionId!, accumulated);
                }
              } catch {
                /* Non-JSON SSE line -- ignore */
              }
            }
          }
        }
      }

      if (finalMeta) {
        updateLastAssistantMessage(sessionId!, accumulated, finalMeta);
      }
    } catch {
      updateLastAssistantMessage(
        activeSessionId ?? sessionId!,
        'Could not connect to the server. Make sure the backend is running on port 3001.',
      );
    } finally {
      setIsStreaming(false);
    }
  }, [
    input,
    isStreaming,
    activeSessionId,
    createSession,
    addMessage,
    updateLastAssistantMessage,
    setIsStreaming,
    settings,
  ]);

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  /* Auto-resize textarea */
  const handleInputChange = (e: React.ChangeEvent<HTMLTextAreaElement>) => {
    setInput(e.target.value);
    const el = e.target;
    el.style.height = 'auto';
    el.style.height = Math.min(el.scrollHeight, 200) + 'px';
  };

  return (
    <div className="flex h-full flex-col">
      {/* Messages area */}
      <div className="flex-1 overflow-y-auto px-4 py-6">
        {!activeSession || activeSession.messages.length === 0 ? (
          <div className="flex h-full flex-col items-center justify-center text-center">
            <div className="mb-6 flex h-16 w-16 items-center justify-center rounded-2xl bg-accent-purple/15">
              <Brain className="h-8 w-8 text-accent-purple" />
            </div>
            <h2 className="brand-gradient mb-2 text-2xl font-bold">OuroVector</h2>
            <p className="max-w-md text-sm text-text-secondary">
              Self-improving reasoning engine. Ask a question and watch as recursive
              loops, vector retrieval, and graph neural networks collaborate to find the
              best answer.
            </p>
            <div className="mt-8 grid grid-cols-1 gap-3 sm:grid-cols-2">
              {[
                'Explain how GNN reranking improves retrieval',
                'What is recursive reasoning in Ouro?',
                'How does the confidence gate work?',
                'Describe the self-improvement cycle',
              ].map((prompt) => (
                <button
                  key={prompt}
                  onClick={() => {
                    setInput(prompt);
                    inputRef.current?.focus();
                  }}
                  className="rounded-xl border border-border-default bg-bg-tertiary px-4 py-3 text-left text-sm text-text-secondary transition-all hover:border-accent-purple/30 hover:bg-bg-hover hover:text-text-primary"
                >
                  {prompt}
                </button>
              ))}
            </div>
          </div>
        ) : (
          <div className="mx-auto max-w-3xl space-y-4">
            {activeSession.messages.map((msg) => (
              <MessageBubble key={msg.id} message={msg} />
            ))}
            <div ref={messagesEndRef} />
          </div>
        )}
      </div>

      {/* Input area */}
      <div className="border-t border-border-default bg-bg-secondary px-4 py-4">
        <div className="mx-auto flex max-w-3xl items-end gap-3">
          <div className="relative flex-1">
            <textarea
              ref={inputRef}
              value={input}
              onChange={handleInputChange}
              onKeyDown={handleKeyDown}
              placeholder="Ask OuroVector a question..."
              rows={1}
              disabled={isStreaming}
              className="w-full resize-none rounded-xl border border-border-default bg-bg-tertiary px-4 py-3 pr-12 text-sm text-text-primary placeholder-text-tertiary outline-none transition-colors focus:border-accent-purple/50 focus:ring-1 focus:ring-accent-purple/30 disabled:opacity-60"
            />
          </div>
          <button
            onClick={handleSend}
            disabled={isStreaming || !input.trim()}
            className="flex h-11 w-11 shrink-0 items-center justify-center rounded-xl bg-accent-purple text-white transition-all hover:bg-accent-purple-dim disabled:opacity-40 disabled:hover:bg-accent-purple"
            aria-label="Send message"
          >
            {isStreaming ? (
              <LoadingDots />
            ) : (
              <Send className="h-4 w-4" />
            )}
          </button>
        </div>
        <p className="mx-auto mt-2 max-w-3xl text-center text-[10px] text-text-tertiary">
          OuroVector uses recursive reasoning with {settings.maxLoops} max loops
          {settings.useOuro ? ' via Ouro engine' : ''}
        </p>
      </div>
    </div>
  );
}
