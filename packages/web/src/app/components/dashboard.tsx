'use client';

import { useEffect, useMemo } from 'react';
import {
  FileText,
  MessageSquare,
  Clock,
  BarChart3,
  Brain,
  Zap,
  Network,
  Activity,
} from 'lucide-react';
import type { PerformanceDataPoint, GraphEdge } from '@ouruvector/shared';
import { useAppStore } from '../store';

/* ─── Stat Card ─── */

interface StatCardProps {
  icon: React.ElementType;
  label: string;
  value: string | number;
  color: string;
  bgColor: string;
}

function StatCard({ icon: Icon, label, value, color, bgColor }: StatCardProps) {
  return (
    <div className="rounded-2xl border border-border-default bg-bg-secondary p-5 transition-all hover:border-border-accent">
      <div className="mb-3 flex items-center gap-3">
        <div className={`flex h-10 w-10 items-center justify-center rounded-xl ${bgColor}`}>
          <Icon className={`h-5 w-5 ${color}`} />
        </div>
        <span className="text-sm text-text-secondary">{label}</span>
      </div>
      <p className="text-2xl font-bold text-text-primary">{value}</p>
    </div>
  );
}

/* ─── SVG Line Chart ─── */

interface LineChartProps {
  data: PerformanceDataPoint[];
  width?: number;
  height?: number;
}

function LineChart({ data, width = 700, height = 250 }: LineChartProps) {
  const padding = { top: 20, right: 20, bottom: 30, left: 50 };
  const chartWidth = width - padding.left - padding.right;
  const chartHeight = height - padding.top - padding.bottom;

  const { latencyPath, confidencePath, gnnPath, xLabels, latencyMax, confidenceMax } =
    useMemo(() => {
      if (data.length === 0) {
        return {
          latencyPath: '',
          confidencePath: '',
          gnnPath: '',
          xLabels: [] as string[],
          latencyMax: 100,
          confidenceMax: 1,
        };
      }

      const latMax = Math.max(...data.map((d) => d.latencyMs), 100);
      const confMax = 1;

      const xScale = (i: number) => (i / Math.max(data.length - 1, 1)) * chartWidth;
      const yScaleLat = (v: number) => chartHeight - (v / latMax) * chartHeight;
      const yScaleConf = (v: number) => chartHeight - (v / confMax) * chartHeight;

      const buildPath = (points: { x: number; y: number }[]) => {
        return points
          .map((p, i) => `${i === 0 ? 'M' : 'L'}${p.x},${p.y}`)
          .join(' ');
      };

      const latPts = data.map((d, i) => ({ x: xScale(i), y: yScaleLat(d.latencyMs) }));
      const confPts = data.map((d, i) => ({ x: xScale(i), y: yScaleConf(d.confidence) }));
      const gnnPts = data.map((d, i) => ({ x: xScale(i), y: yScaleConf(d.gnnImprovement) }));

      const labels = data.map((d) =>
        new Date(d.timestamp).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
      );

      return {
        latencyPath: buildPath(latPts),
        confidencePath: buildPath(confPts),
        gnnPath: buildPath(gnnPts),
        xLabels: labels,
        latencyMax: latMax,
        confidenceMax: confMax,
      };
    }, [data, chartWidth, chartHeight]);

  if (data.length === 0) {
    return (
      <div className="flex h-[250px] items-center justify-center text-sm text-text-tertiary">
        No performance data available yet
      </div>
    );
  }

  /* Show a subset of x-axis labels to avoid clutter */
  const labelStep = Math.max(1, Math.floor(data.length / 6));

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      className="w-full"
      preserveAspectRatio="xMidYMid meet"
    >
      <g transform={`translate(${padding.left}, ${padding.top})`}>
        {/* Grid lines */}
        {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
          const y = chartHeight * (1 - frac);
          return (
            <g key={frac}>
              <line
                x1={0}
                y1={y}
                x2={chartWidth}
                y2={y}
                stroke="var(--color-border-default)"
                strokeDasharray="4,4"
              />
              {/* Left axis: latency */}
              <text
                x={-8}
                y={y + 4}
                textAnchor="end"
                fill="var(--color-text-tertiary)"
                fontSize={10}
              >
                {Math.round(latencyMax * frac)}
              </text>
              {/* Right axis: confidence */}
              <text
                x={chartWidth + 8}
                y={y + 4}
                textAnchor="start"
                fill="var(--color-text-tertiary)"
                fontSize={10}
              >
                {(confidenceMax * frac).toFixed(1)}
              </text>
            </g>
          );
        })}

        {/* X-axis labels */}
        {xLabels.map((label, i) =>
          i % labelStep === 0 ? (
            <text
              key={i}
              x={(i / Math.max(data.length - 1, 1)) * chartWidth}
              y={chartHeight + 18}
              textAnchor="middle"
              fill="var(--color-text-tertiary)"
              fontSize={10}
            >
              {label}
            </text>
          ) : null,
        )}

        {/* Latency line */}
        <path
          d={latencyPath}
          fill="none"
          stroke="var(--color-accent-blue)"
          strokeWidth={2}
          strokeLinecap="round"
          strokeLinejoin="round"
        />

        {/* Confidence line */}
        <path
          d={confidencePath}
          fill="none"
          stroke="var(--color-accent-green)"
          strokeWidth={2}
          strokeLinecap="round"
          strokeLinejoin="round"
        />

        {/* GNN improvement line */}
        <path
          d={gnnPath}
          fill="none"
          stroke="var(--color-accent-purple)"
          strokeWidth={2}
          strokeLinecap="round"
          strokeLinejoin="round"
          strokeDasharray="6,3"
        />
      </g>
    </svg>
  );
}

/* ─── Edge Distribution ─── */

function EdgeDistribution({ edges }: { edges: GraphEdge[] }) {
  const distribution = useMemo(() => {
    const counts: Record<string, number> = {};
    for (const edge of edges) {
      counts[edge.relation] = (counts[edge.relation] || 0) + 1;
    }
    return Object.entries(counts).sort((a, b) => b[1] - a[1]);
  }, [edges]);

  const maxCount = Math.max(...distribution.map(([, c]) => c), 1);

  if (distribution.length === 0) {
    return (
      <p className="text-sm text-text-tertiary">No graph edges recorded yet</p>
    );
  }

  const colors: Record<string, string> = {
    RELATED_TO: 'bg-accent-blue',
    USED_IN_QUERY: 'bg-accent-purple',
    CITES: 'bg-accent-green',
    SIMILAR_TO: 'bg-accent-cyan',
    LED_TO_ANSWER: 'bg-accent-amber',
  };

  return (
    <div className="space-y-3">
      {distribution.map(([rel, count]) => (
        <div key={rel}>
          <div className="mb-1 flex items-center justify-between text-xs">
            <span className="font-medium text-text-secondary">{rel.replace(/_/g, ' ')}</span>
            <span className="text-text-tertiary">{count}</span>
          </div>
          <div className="h-2 rounded-full bg-bg-primary">
            <div
              className={`h-full rounded-full ${colors[rel] ?? 'bg-accent-purple'} transition-all`}
              style={{ width: `${(count / maxCount) * 100}%` }}
            />
          </div>
        </div>
      ))}
    </div>
  );
}

/* ─── Uptime formatter ─── */

function formatUptime(ms: number): string {
  const seconds = Math.floor(ms / 1000);
  const minutes = Math.floor(seconds / 60);
  const hours = Math.floor(minutes / 60);
  const days = Math.floor(hours / 24);

  if (days > 0) return `${days}d ${hours % 24}h`;
  if (hours > 0) return `${hours}h ${minutes % 60}m`;
  if (minutes > 0) return `${minutes}m ${seconds % 60}s`;
  return `${seconds}s`;
}

/* ─── Main Dashboard ─── */

export default function Dashboard() {
  const stats = useAppStore((s) => s.stats);
  const performanceData = useAppStore((s) => s.performanceData);
  const edges = useAppStore((s) => s.edges);
  const fetchStats = useAppStore((s) => s.fetchStats);
  const fetchPerformanceData = useAppStore((s) => s.fetchPerformanceData);
  const fetchEdges = useAppStore((s) => s.fetchEdges);

  useEffect(() => {
    fetchStats();
    fetchPerformanceData();
    fetchEdges();

    /* Refresh every 30 seconds */
    const interval = setInterval(() => {
      fetchStats();
      fetchPerformanceData();
    }, 30_000);
    return () => clearInterval(interval);
  }, [fetchStats, fetchPerformanceData, fetchEdges]);

  return (
    <div className="mx-auto h-full max-w-5xl overflow-y-auto px-6 py-8">
      <div className="mb-8">
        <h2 className="mb-1 text-2xl font-bold text-text-primary">Dashboard</h2>
        <p className="text-sm text-text-secondary">
          System performance and self-improvement metrics
        </p>
      </div>

      {/* Stats Grid */}
      <div className="mb-8 grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-4">
        <StatCard
          icon={FileText}
          label="Documents"
          value={stats?.totalDocuments ?? 0}
          color="text-accent-blue"
          bgColor="bg-accent-blue/15"
        />
        <StatCard
          icon={MessageSquare}
          label="Interactions"
          value={stats?.totalInteractions ?? 0}
          color="text-accent-purple"
          bgColor="bg-accent-purple/15"
        />
        <StatCard
          icon={Clock}
          label="Avg Latency"
          value={stats ? `${Math.round(stats.avgLatencyMs)}ms` : '--'}
          color="text-accent-cyan"
          bgColor="bg-accent-cyan/15"
        />
        <StatCard
          icon={BarChart3}
          label="Avg Confidence"
          value={stats ? `${(stats.avgConfidence * 100).toFixed(1)}%` : '--'}
          color="text-accent-green"
          bgColor="bg-accent-green/15"
        />
        <StatCard
          icon={Brain}
          label="GNN Patterns"
          value={stats?.gnnPatternsLearned ?? 0}
          color="text-accent-amber"
          bgColor="bg-accent-amber/15"
        />
        <StatCard
          icon={Network}
          label="Memory Nodes"
          value={stats?.memoryNodes ?? 0}
          color="text-accent-purple-light"
          bgColor="bg-accent-purple/10"
        />
        <StatCard
          icon={Zap}
          label="Avg Loops"
          value={stats ? stats.avgLoopsUsed.toFixed(1) : '--'}
          color="text-accent-red"
          bgColor="bg-accent-red/15"
        />
        <StatCard
          icon={Activity}
          label="Uptime"
          value={stats ? formatUptime(stats.uptime) : '--'}
          color="text-accent-blue-light"
          bgColor="bg-accent-blue/10"
        />
      </div>

      {/* Performance Chart */}
      <div className="mb-8 rounded-2xl border border-border-default bg-bg-secondary p-6">
        <div className="mb-4 flex items-center justify-between">
          <h3 className="text-sm font-semibold text-text-primary">Performance Over Time</h3>
          <div className="flex items-center gap-4 text-xs">
            <span className="flex items-center gap-1.5">
              <span className="inline-block h-2 w-4 rounded-full bg-accent-blue" />
              Latency (ms)
            </span>
            <span className="flex items-center gap-1.5">
              <span className="inline-block h-2 w-4 rounded-full bg-accent-green" />
              Confidence
            </span>
            <span className="flex items-center gap-1.5">
              <span
                className="inline-block h-2 w-4 rounded-full bg-accent-purple"
                style={{
                  background:
                    'repeating-linear-gradient(90deg, var(--color-accent-purple) 0 6px, transparent 6px 9px)',
                }}
              />
              GNN Improvement
            </span>
          </div>
        </div>
        <LineChart data={performanceData} />
      </div>

      {/* Graph Edges */}
      <div className="rounded-2xl border border-border-default bg-bg-secondary p-6">
        <div className="mb-4 flex items-center justify-between">
          <h3 className="text-sm font-semibold text-text-primary">Graph Edge Distribution</h3>
          <span className="text-xs text-text-tertiary">{edges.length} total edges</span>
        </div>
        <EdgeDistribution edges={edges} />
      </div>
    </div>
  );
}
