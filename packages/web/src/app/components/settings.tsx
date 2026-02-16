'use client';

import { useEffect, useState, useCallback } from 'react';
import {
  Settings as SettingsIcon,
  Save,
  Download,
  Cpu,
  Thermometer,
  RotateCcw,
  Zap,
  Brain,
  Search,
  Network,
  CheckCircle2,
  AlertCircle,
} from 'lucide-react';
import { useAppStore } from '../store';

/* ─── Toggle Switch ─── */

interface ToggleProps {
  checked: boolean;
  onChange: (checked: boolean) => void;
  label: string;
  description?: string;
}

function Toggle({ checked, onChange, label, description }: ToggleProps) {
  return (
    <label className="flex cursor-pointer items-center justify-between gap-4">
      <div>
        <p className="text-sm font-medium text-text-primary">{label}</p>
        {description && <p className="text-xs text-text-tertiary">{description}</p>}
      </div>
      <button
        type="button"
        role="switch"
        aria-checked={checked}
        onClick={() => onChange(!checked)}
        className={`
          relative inline-flex h-6 w-11 shrink-0 items-center rounded-full
          transition-colors focus:outline-none
          ${checked ? 'bg-accent-purple' : 'bg-bg-hover'}
        `}
      >
        <span
          className={`
            inline-block h-4 w-4 rounded-full bg-white shadow-sm transition-transform
            ${checked ? 'translate-x-6' : 'translate-x-1'}
          `}
        />
      </button>
    </label>
  );
}

/* ─── Slider ─── */

interface SliderProps {
  value: number;
  min: number;
  max: number;
  step: number;
  label: string;
  icon: React.ElementType;
  displayValue: string;
  onChange: (value: number) => void;
}

function Slider({ value, min, max, step, label, icon: Icon, displayValue, onChange }: SliderProps) {
  return (
    <div>
      <div className="mb-2 flex items-center justify-between">
        <div className="flex items-center gap-2">
          <Icon className="h-4 w-4 text-accent-purple" />
          <span className="text-sm font-medium text-text-primary">{label}</span>
        </div>
        <span className="rounded-md bg-bg-primary px-2 py-0.5 text-xs font-mono font-medium text-accent-purple-light">
          {displayValue}
        </span>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(parseFloat(e.target.value))}
        className="w-full cursor-pointer accent-accent-purple"
      />
      <div className="mt-1 flex justify-between text-[10px] text-text-tertiary">
        <span>{min}</span>
        <span>{max}</span>
      </div>
    </div>
  );
}

/* ─── Main Settings ─── */

export default function Settings() {
  const settings = useAppStore((s) => s.settings);
  const updateSettings = useAppStore((s) => s.updateSettings);
  const fetchSettings = useAppStore((s) => s.fetchSettings);
  const saveSettings = useAppStore((s) => s.saveSettings);

  const [feedback, setFeedback] = useState<{ type: 'success' | 'error'; message: string } | null>(null);
  const [isSaving, setIsSaving] = useState(false);
  const [isExporting, setIsExporting] = useState(false);

  useEffect(() => {
    fetchSettings();
  }, [fetchSettings]);

  const showFeedback = useCallback((type: 'success' | 'error', message: string) => {
    setFeedback({ type, message });
    setTimeout(() => setFeedback(null), 4000);
  }, []);

  const handleSave = useCallback(async () => {
    setIsSaving(true);
    try {
      await saveSettings();
      showFeedback('success', 'Settings saved successfully.');
    } catch {
      showFeedback('error', 'Failed to save settings.');
    } finally {
      setIsSaving(false);
    }
  }, [saveSettings, showFeedback]);

  const handleExport = useCallback(async () => {
    setIsExporting(true);
    try {
      const res = await fetch('/api/stats/export', { method: 'POST' });
      if (res.ok) {
        const blob = await res.blob();
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `ouruvector-export-${Date.now()}.json`;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        URL.revokeObjectURL(url);
        showFeedback('success', 'Cognitive container exported.');
      } else {
        showFeedback('error', 'Export failed.');
      }
    } catch {
      showFeedback('error', 'Could not connect to the server.');
    } finally {
      setIsExporting(false);
    }
  }, [showFeedback]);

  return (
    <div className="mx-auto h-full max-w-2xl overflow-y-auto px-6 py-8">
      <div className="mb-8">
        <h2 className="mb-1 text-2xl font-bold text-text-primary">Settings</h2>
        <p className="text-sm text-text-secondary">
          Configure the reasoning engine, retrieval, and self-improvement parameters.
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

      {/* Model section */}
      <section className="mb-6 rounded-2xl border border-border-default bg-bg-secondary p-6">
        <h3 className="mb-5 flex items-center gap-2 text-sm font-semibold text-text-primary">
          <Cpu className="h-4 w-4 text-accent-purple" />
          Model Configuration
        </h3>

        <div className="space-y-6">
          {/* Model size */}
          <div>
            <p className="mb-2 text-sm font-medium text-text-primary">Model Size</p>
            <div className="flex gap-3">
              {(['1.4B', '2.6B'] as const).map((size) => (
                <button
                  key={size}
                  onClick={() => updateSettings({ modelSize: size })}
                  className={`
                    rounded-xl border px-5 py-3 text-sm font-medium transition-all
                    ${
                      settings.modelSize === size
                        ? 'border-accent-purple bg-accent-purple/15 text-accent-purple-light'
                        : 'border-border-default bg-bg-tertiary text-text-secondary hover:border-border-accent hover:text-text-primary'
                    }
                  `}
                >
                  <span className="text-lg font-bold">{size}</span>
                  <br />
                  <span className="text-xs opacity-70">
                    {size === '1.4B' ? 'Faster' : 'Smarter'}
                  </span>
                </button>
              ))}
            </div>
          </div>

          {/* Temperature */}
          <Slider
            value={settings.temperature}
            min={0}
            max={2}
            step={0.1}
            label="Temperature"
            icon={Thermometer}
            displayValue={settings.temperature.toFixed(1)}
            onChange={(v) => updateSettings({ temperature: v })}
          />

          {/* Max Loops */}
          <Slider
            value={settings.maxLoops}
            min={1}
            max={16}
            step={1}
            label="Max Reasoning Loops"
            icon={RotateCcw}
            displayValue={String(settings.maxLoops)}
            onChange={(v) => updateSettings({ maxLoops: v })}
          />
        </div>
      </section>

      {/* Retrieval section */}
      <section className="mb-6 rounded-2xl border border-border-default bg-bg-secondary p-6">
        <h3 className="mb-5 flex items-center gap-2 text-sm font-semibold text-text-primary">
          <Search className="h-4 w-4 text-accent-blue" />
          Retrieval Configuration
        </h3>

        <div className="space-y-6">
          {/* Embedding model (read-only display) */}
          <div>
            <p className="mb-1 text-sm font-medium text-text-primary">Embedding Model</p>
            <div className="flex items-center gap-2 rounded-lg bg-bg-tertiary px-4 py-2.5">
              <Brain className="h-4 w-4 text-text-tertiary" />
              <span className="font-mono text-sm text-text-secondary">
                {settings.embeddingModel}
              </span>
            </div>
          </div>

          {/* Retrieval K */}
          <Slider
            value={settings.retrievalK}
            min={1}
            max={50}
            step={1}
            label="Retrieval K"
            icon={Search}
            displayValue={String(settings.retrievalK)}
            onChange={(v) => updateSettings({ retrievalK: v })}
          />

          {/* GNN Rerank */}
          <Toggle
            checked={settings.gnnRerank}
            onChange={(checked) => updateSettings({ gnnRerank: checked })}
            label="GNN Reranking"
            description="Use graph neural network to rerank retrieval results"
          />
        </div>
      </section>

      {/* Engine section */}
      <section className="mb-6 rounded-2xl border border-border-default bg-bg-secondary p-6">
        <h3 className="mb-5 flex items-center gap-2 text-sm font-semibold text-text-primary">
          <Zap className="h-4 w-4 text-accent-amber" />
          Engine Options
        </h3>

        <div className="space-y-5">
          <Toggle
            checked={settings.autoFeedback}
            onChange={(checked) => updateSettings({ autoFeedback: checked })}
            label="Auto-Feedback"
            description="Automatically score and learn from each interaction"
          />

          <Toggle
            checked={settings.useOuro}
            onChange={(checked) => updateSettings({ useOuro: checked })}
            label="Use Ouro Engine"
            description="Enable recursive Ouro reasoning loop for deeper analysis"
          />
        </div>
      </section>

      {/* Actions */}
      <div className="flex flex-wrap gap-3">
        <button
          onClick={handleSave}
          disabled={isSaving}
          className="flex items-center gap-2 rounded-xl bg-accent-purple px-6 py-3 text-sm font-medium text-white transition-all hover:bg-accent-purple-dim disabled:opacity-50"
        >
          <Save className="h-4 w-4" />
          {isSaving ? 'Saving...' : 'Save Settings'}
        </button>

        <button
          onClick={handleExport}
          disabled={isExporting}
          className="flex items-center gap-2 rounded-xl border border-border-default bg-bg-secondary px-6 py-3 text-sm font-medium text-text-secondary transition-all hover:border-border-accent hover:text-text-primary disabled:opacity-50"
        >
          <Download className="h-4 w-4" />
          {isExporting ? 'Exporting...' : 'Export Cognitive Container'}
        </button>
      </div>

      {/* Info footer */}
      <div className="mt-8 rounded-2xl border border-border-subtle bg-bg-secondary/50 p-5">
        <div className="flex items-start gap-3">
          <SettingsIcon className="mt-0.5 h-4 w-4 shrink-0 text-text-tertiary" />
          <div className="text-xs leading-relaxed text-text-tertiary">
            <p className="mb-1">
              <strong className="text-text-secondary">Cognitive Container Export</strong> bundles
              all documents, interactions, graph edges, and settings into a single portable JSON
              file. Use it to back up or migrate your knowledge base.
            </p>
            <p>
              <Network className="mb-0.5 mr-1 inline h-3 w-3" />
              Graph edges are automatically created as the system learns from your interactions.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}
