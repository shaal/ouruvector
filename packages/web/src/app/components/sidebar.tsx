'use client';

import { useCallback } from 'react';
import {
  Brain,
  MessageSquare,
  FileText,
  BarChart3,
  Settings,
  Plus,
  Trash2,
  ChevronLeft,
  ChevronRight,
} from 'lucide-react';
import { useAppStore, type View } from '../store';

const NAV_ITEMS: { view: View; label: string; icon: typeof MessageSquare }[] = [
  { view: 'chat', label: 'Chat', icon: MessageSquare },
  { view: 'documents', label: 'Documents', icon: FileText },
  { view: 'dashboard', label: 'Dashboard', icon: BarChart3 },
  { view: 'settings', label: 'Settings', icon: Settings },
];

export default function Sidebar() {
  const currentView = useAppStore((s) => s.currentView);
  const sidebarOpen = useAppStore((s) => s.sidebarOpen);
  const sessions = useAppStore((s) => s.sessions);
  const activeSessionId = useAppStore((s) => s.activeSessionId);
  const setView = useAppStore((s) => s.setView);
  const toggleSidebar = useAppStore((s) => s.toggleSidebar);
  const createSession = useAppStore((s) => s.createSession);
  const setActiveSession = useAppStore((s) => s.setActiveSession);
  const deleteSession = useAppStore((s) => s.deleteSession);

  const handleNewChat = useCallback(() => {
    createSession();
  }, [createSession]);

  const handleDeleteSession = useCallback(
    (e: React.MouseEvent, id: string) => {
      e.stopPropagation();
      deleteSession(id);
    },
    [deleteSession],
  );

  return (
    <>
      {/* Mobile overlay */}
      {sidebarOpen && (
        <div
          className="fixed inset-0 z-20 bg-black/50 lg:hidden"
          onClick={toggleSidebar}
        />
      )}

      <aside
        className={`
          fixed left-0 top-0 z-30 flex h-screen flex-col
          border-r border-border-default bg-bg-secondary
          transition-all duration-300 ease-in-out
          lg:relative lg:z-auto
          ${sidebarOpen ? 'w-64' : 'w-16'}
        `}
      >
        {/* Header */}
        <div className="flex items-center gap-3 border-b border-border-default px-4 py-4">
          <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-accent-purple/20">
            <Brain className="h-5 w-5 text-accent-purple" />
          </div>
          {sidebarOpen && (
            <h1 className="brand-gradient truncate text-lg font-bold tracking-tight">
              OuroVector
            </h1>
          )}
          <button
            onClick={toggleSidebar}
            className="ml-auto flex h-7 w-7 shrink-0 items-center justify-center rounded-md text-text-tertiary transition-colors hover:bg-bg-hover hover:text-text-primary"
            aria-label={sidebarOpen ? 'Collapse sidebar' : 'Expand sidebar'}
          >
            {sidebarOpen ? (
              <ChevronLeft className="h-4 w-4" />
            ) : (
              <ChevronRight className="h-4 w-4" />
            )}
          </button>
        </div>

        {/* New Chat button */}
        <div className="px-3 py-3">
          <button
            onClick={handleNewChat}
            className={`
              flex w-full items-center gap-2 rounded-lg border border-border-accent
              bg-accent-purple/10 px-3 py-2 text-sm font-medium text-accent-purple-light
              transition-all hover:bg-accent-purple/20
              ${!sidebarOpen ? 'justify-center px-0' : ''}
            `}
          >
            <Plus className="h-4 w-4 shrink-0" />
            {sidebarOpen && <span>New Chat</span>}
          </button>
        </div>

        {/* Navigation */}
        <nav className="px-3">
          <ul className="space-y-1">
            {NAV_ITEMS.map(({ view, label, icon: Icon }) => {
              const isActive = currentView === view;
              return (
                <li key={view}>
                  <button
                    onClick={() => setView(view)}
                    className={`
                      flex w-full items-center gap-3 rounded-lg px-3 py-2 text-sm
                      font-medium transition-all
                      ${!sidebarOpen ? 'justify-center px-0' : ''}
                      ${
                        isActive
                          ? 'bg-accent-purple/15 text-accent-purple-light'
                          : 'text-text-secondary hover:bg-bg-hover hover:text-text-primary'
                      }
                    `}
                    title={label}
                  >
                    <Icon className="h-4 w-4 shrink-0" />
                    {sidebarOpen && <span>{label}</span>}
                  </button>
                </li>
              );
            })}
          </ul>
        </nav>

        {/* Session list */}
        {sidebarOpen && (
          <div className="mt-4 flex min-h-0 flex-1 flex-col border-t border-border-default px-3 pt-3">
            <p className="mb-2 px-2 text-xs font-semibold uppercase tracking-wider text-text-tertiary">
              Recent Chats
            </p>
            <div className="flex-1 space-y-0.5 overflow-y-auto">
              {sessions.length === 0 && (
                <p className="px-2 text-xs text-text-tertiary">
                  No conversations yet
                </p>
              )}
              {sessions.map((session) => {
                const isActive = session.id === activeSessionId;
                return (
                  <button
                    key={session.id}
                    onClick={() => setActiveSession(session.id)}
                    className={`
                      group flex w-full items-center gap-2 rounded-lg px-2 py-1.5
                      text-left text-sm transition-all
                      ${
                        isActive
                          ? 'bg-bg-hover text-text-primary'
                          : 'text-text-secondary hover:bg-bg-hover/50 hover:text-text-primary'
                      }
                    `}
                  >
                    <MessageSquare className="h-3.5 w-3.5 shrink-0 text-text-tertiary" />
                    <span className="min-w-0 flex-1 truncate">{session.title}</span>
                    <button
                      onClick={(e) => handleDeleteSession(e, session.id)}
                      className="hidden shrink-0 rounded p-0.5 text-text-tertiary transition-colors hover:bg-accent-red/20 hover:text-accent-red group-hover:block"
                      aria-label="Delete session"
                    >
                      <Trash2 className="h-3 w-3" />
                    </button>
                  </button>
                );
              })}
            </div>
          </div>
        )}

        {/* Footer */}
        {sidebarOpen && (
          <div className="border-t border-border-default px-4 py-3">
            <p className="text-center text-[10px] text-text-tertiary">
              powered by{' '}
              <span className="font-medium text-accent-purple">Ouro</span> +{' '}
              <span className="font-medium text-accent-blue">ruvector</span>
            </p>
          </div>
        )}
      </aside>
    </>
  );
}
