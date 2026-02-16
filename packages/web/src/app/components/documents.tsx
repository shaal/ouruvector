'use client';

import { useState, useEffect, useCallback, useRef } from 'react';
import {
  Upload,
  FileText,
  Trash2,
  Plus,
  File,
  AlertCircle,
  CheckCircle2,
  Database,
} from 'lucide-react';
import type { StoredDocument, IngestResult } from '@ouruvector/shared';
import { useAppStore } from '../store';

const ACCEPTED_EXTENSIONS = ['.txt', '.md', '.pdf'];

function formatDate(ts: number): string {
  return new Date(ts).toLocaleDateString(undefined, {
    month: 'short',
    day: 'numeric',
    year: 'numeric',
  });
}

function truncate(text: string, len: number): string {
  return text.length > len ? text.slice(0, len) + '...' : text;
}

export default function Documents() {
  const documents = useAppStore((s) => s.documents);
  const fetchDocuments = useAppStore((s) => s.fetchDocuments);

  const [pasteText, setPasteText] = useState('');
  const [pasteTitle, setPasteTitle] = useState('');
  const [isDragging, setIsDragging] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [feedback, setFeedback] = useState<{ type: 'success' | 'error'; message: string } | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    fetchDocuments();
  }, [fetchDocuments]);

  const showFeedback = useCallback((type: 'success' | 'error', message: string) => {
    setFeedback({ type, message });
    setTimeout(() => setFeedback(null), 4000);
  }, []);

  const ingestDocuments = useCallback(
    async (docs: { content: string; title?: string; source?: string }[]) => {
      setIsUploading(true);
      try {
        const res = await fetch('/api/documents', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ documents: docs }),
        });
        if (res.ok) {
          const result: IngestResult = await res.json();
          showFeedback(
            'success',
            `Added ${result.documentsAdded} document(s), ${result.chunksCreated} chunk(s) created.`,
          );
          fetchDocuments();
        } else {
          const err = await res.text();
          showFeedback('error', `Upload failed: ${err}`);
        }
      } catch {
        showFeedback('error', 'Could not connect to the server.');
      } finally {
        setIsUploading(false);
      }
    },
    [fetchDocuments, showFeedback],
  );

  const handlePasteSubmit = useCallback(async () => {
    const text = pasteText.trim();
    if (!text) return;
    await ingestDocuments([
      { content: text, title: pasteTitle.trim() || undefined, source: 'paste' },
    ]);
    setPasteText('');
    setPasteTitle('');
  }, [pasteText, pasteTitle, ingestDocuments]);

  const readFileAsText = (file: File): Promise<string> => {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result as string);
      reader.onerror = () => reject(reader.error);
      reader.readAsText(file);
    });
  };

  const handleFiles = useCallback(
    async (files: FileList | File[]) => {
      const fileArr = Array.from(files);
      const docs: { content: string; title: string; source: string }[] = [];

      for (const file of fileArr) {
        const ext = '.' + file.name.split('.').pop()?.toLowerCase();
        if (!ACCEPTED_EXTENSIONS.includes(ext) && ext !== '.pdf') {
          showFeedback('error', `Unsupported file type: ${file.name}`);
          continue;
        }

        try {
          if (ext === '.pdf') {
            /* For PDFs, read as text (basic extraction -- real PDF parsing would need a library) */
            const text = await readFileAsText(file);
            docs.push({ content: text, title: file.name, source: 'upload' });
          } else {
            const text = await readFileAsText(file);
            docs.push({ content: text, title: file.name, source: 'upload' });
          }
        } catch {
          showFeedback('error', `Failed to read ${file.name}`);
        }
      }

      if (docs.length > 0) {
        await ingestDocuments(docs);
      }
    },
    [ingestDocuments, showFeedback],
  );

  const handleDrop = useCallback(
    (e: React.DragEvent) => {
      e.preventDefault();
      setIsDragging(false);
      if (e.dataTransfer.files.length > 0) {
        handleFiles(e.dataTransfer.files);
      }
    },
    [handleFiles],
  );

  const handleDeleteDocument = useCallback(
    async (id: string) => {
      try {
        const res = await fetch(`/api/documents/${id}`, { method: 'DELETE' });
        if (res.ok) {
          showFeedback('success', 'Document deleted.');
          fetchDocuments();
        } else {
          showFeedback('error', 'Failed to delete document.');
        }
      } catch {
        showFeedback('error', 'Could not connect to the server.');
      }
    },
    [fetchDocuments, showFeedback],
  );

  return (
    <div className="mx-auto h-full max-w-4xl overflow-y-auto px-6 py-8">
      <div className="mb-8">
        <h2 className="mb-1 text-2xl font-bold text-text-primary">Documents</h2>
        <p className="text-sm text-text-secondary">
          Manage your knowledge base. Upload files or paste text to enrich OuroVector&apos;s
          retrieval corpus.
        </p>
      </div>

      {/* Feedback banner */}
      {feedback && (
        <div
          className={`animate-fade-in mb-6 flex items-center gap-2 rounded-xl border px-4 py-3 text-sm ${
            feedback.type === 'success'
              ? 'border-accent-green/30 bg-accent-green/10 text-accent-green'
              : 'border-accent-red/30 bg-accent-red/10 text-accent-red'
          }`}
        >
          {feedback.type === 'success' ? (
            <CheckCircle2 className="h-4 w-4 shrink-0" />
          ) : (
            <AlertCircle className="h-4 w-4 shrink-0" />
          )}
          {feedback.message}
        </div>
      )}

      {/* Stats bar */}
      <div className="mb-6 flex items-center gap-4">
        <div className="flex items-center gap-2 rounded-lg bg-bg-tertiary px-4 py-2">
          <Database className="h-4 w-4 text-accent-purple" />
          <span className="text-sm font-medium text-text-secondary">
            {documents.length} document{documents.length !== 1 ? 's' : ''}
          </span>
        </div>
      </div>

      {/* Upload area */}
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={handleDrop}
        className={`
          mb-6 rounded-2xl border-2 border-dashed p-8 text-center transition-all
          ${
            isDragging
              ? 'border-accent-purple bg-accent-purple/10'
              : 'border-border-default bg-bg-secondary hover:border-border-accent'
          }
        `}
      >
        <Upload
          className={`mx-auto mb-3 h-8 w-8 ${
            isDragging ? 'text-accent-purple' : 'text-text-tertiary'
          }`}
        />
        <p className="mb-1 text-sm font-medium text-text-primary">
          Drag & drop files here
        </p>
        <p className="mb-4 text-xs text-text-tertiary">
          Supports .txt, .md, .pdf
        </p>
        <button
          onClick={() => fileInputRef.current?.click()}
          className="rounded-lg bg-accent-purple/15 px-4 py-2 text-sm font-medium text-accent-purple-light transition-colors hover:bg-accent-purple/25"
        >
          Browse Files
        </button>
        <input
          ref={fileInputRef}
          type="file"
          multiple
          accept=".txt,.md,.pdf"
          className="hidden"
          onChange={(e) => {
            if (e.target.files) handleFiles(e.target.files);
            e.target.value = '';
          }}
        />
      </div>

      {/* Paste area */}
      <div className="mb-8 rounded-2xl border border-border-default bg-bg-secondary p-5">
        <h3 className="mb-3 flex items-center gap-2 text-sm font-semibold text-text-primary">
          <Plus className="h-4 w-4 text-accent-purple" />
          Quick Text Ingestion
        </h3>
        <input
          type="text"
          value={pasteTitle}
          onChange={(e) => setPasteTitle(e.target.value)}
          placeholder="Title (optional)"
          className="mb-3 w-full rounded-lg border border-border-default bg-bg-tertiary px-4 py-2 text-sm text-text-primary placeholder-text-tertiary outline-none transition-colors focus:border-accent-purple/50"
        />
        <textarea
          value={pasteText}
          onChange={(e) => setPasteText(e.target.value)}
          placeholder="Paste your text content here..."
          rows={5}
          className="mb-3 w-full resize-none rounded-lg border border-border-default bg-bg-tertiary px-4 py-3 text-sm text-text-primary placeholder-text-tertiary outline-none transition-colors focus:border-accent-purple/50"
        />
        <button
          onClick={handlePasteSubmit}
          disabled={!pasteText.trim() || isUploading}
          className="rounded-lg bg-accent-purple px-5 py-2 text-sm font-medium text-white transition-all hover:bg-accent-purple-dim disabled:opacity-40"
        >
          {isUploading ? 'Ingesting...' : 'Ingest Text'}
        </button>
      </div>

      {/* Document list */}
      <div>
        <h3 className="mb-4 text-sm font-semibold uppercase tracking-wider text-text-tertiary">
          Stored Documents
        </h3>
        {documents.length === 0 ? (
          <div className="rounded-2xl border border-border-default bg-bg-secondary p-12 text-center">
            <FileText className="mx-auto mb-3 h-10 w-10 text-text-tertiary" />
            <p className="text-sm text-text-secondary">No documents yet</p>
            <p className="text-xs text-text-tertiary">Upload files or paste text to get started</p>
          </div>
        ) : (
          <div className="space-y-2">
            {documents.map((doc: StoredDocument) => (
              <div
                key={doc.id}
                className="group flex items-start gap-4 rounded-xl border border-border-default bg-bg-secondary p-4 transition-all hover:border-border-accent hover:bg-bg-tertiary"
              >
                <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-lg bg-accent-blue/15">
                  <File className="h-5 w-5 text-accent-blue" />
                </div>
                <div className="min-w-0 flex-1">
                  <p className="mb-0.5 truncate text-sm font-medium text-text-primary">
                    {doc.title || 'Untitled Document'}
                  </p>
                  <p className="mb-1 text-xs text-text-tertiary">
                    {doc.source ? `Source: ${doc.source}` : ''}{' '}
                    {doc.createdAt ? `  ${formatDate(doc.createdAt)}` : ''}
                  </p>
                  <p className="text-xs text-text-secondary">
                    {truncate(doc.content, 150)}
                  </p>
                </div>
                <button
                  onClick={() => handleDeleteDocument(doc.id)}
                  className="shrink-0 rounded-lg p-2 text-text-tertiary opacity-0 transition-all hover:bg-accent-red/15 hover:text-accent-red group-hover:opacity-100"
                  aria-label="Delete document"
                >
                  <Trash2 className="h-4 w-4" />
                </button>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
