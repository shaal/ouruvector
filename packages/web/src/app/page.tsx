'use client';

import { useEffect } from 'react';
import { Menu } from 'lucide-react';
import Sidebar from './components/sidebar';
import Chat from './components/chat';
import Documents from './components/documents';
import Dashboard from './components/dashboard';
import Settings from './components/settings';
import { useAppStore, type View } from './store';

const VIEW_COMPONENTS: Record<View, React.ComponentType> = {
  chat: Chat,
  documents: Documents,
  dashboard: Dashboard,
  settings: Settings,
};

export default function Home() {
  const currentView = useAppStore((s) => s.currentView);
  const sidebarOpen = useAppStore((s) => s.sidebarOpen);
  const toggleSidebar = useAppStore((s) => s.toggleSidebar);
  const fetchSettings = useAppStore((s) => s.fetchSettings);
  const sessions = useAppStore((s) => s.sessions);
  const createSession = useAppStore((s) => s.createSession);

  /* On mount: fetch settings and ensure at least one session exists */
  useEffect(() => {
    fetchSettings();
  }, [fetchSettings]);

  useEffect(() => {
    if (sessions.length === 0) {
      createSession();
    }
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  const ActiveView = VIEW_COMPONENTS[currentView];

  return (
    <div className="flex h-screen overflow-hidden bg-bg-primary">
      {/* Sidebar */}
      <Sidebar />

      {/* Main content */}
      <main
        className={`
          flex min-w-0 flex-1 flex-col transition-all duration-300
          ${sidebarOpen ? 'lg:ml-0' : 'lg:ml-0'}
        `}
      >
        {/* Mobile header */}
        <header className="flex items-center gap-3 border-b border-border-default bg-bg-secondary px-4 py-3 lg:hidden">
          <button
            onClick={toggleSidebar}
            className="flex h-8 w-8 items-center justify-center rounded-lg text-text-secondary transition-colors hover:bg-bg-hover hover:text-text-primary"
            aria-label="Open menu"
          >
            <Menu className="h-5 w-5" />
          </button>
          <h1 className="brand-gradient text-lg font-bold">OuroVector</h1>
        </header>

        {/* View content */}
        <div className="flex-1 overflow-hidden">
          <ActiveView />
        </div>
      </main>
    </div>
  );
}
