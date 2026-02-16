# ── Stage 1: Install dependencies ─────────────────────────────────────────
FROM node:22-slim AS deps

RUN corepack enable && corepack prepare pnpm@10.28.2 --activate

WORKDIR /app

COPY package.json pnpm-workspace.yaml pnpm-lock.yaml* ./
COPY packages/shared/package.json ./packages/shared/
COPY packages/web/package.json ./packages/web/

RUN pnpm install --frozen-lockfile --ignore-scripts 2>/dev/null || pnpm install --no-frozen-lockfile --ignore-scripts

# ── Stage 2: Build ────────────────────────────────────────────────────────
FROM deps AS build

ENV NEXT_TELEMETRY_DISABLED=1

COPY tsconfig.base.json ./
COPY packages/shared/ ./packages/shared/
COPY packages/web/ ./packages/web/

RUN pnpm --filter @ouruvector/shared build 2>/dev/null || true
RUN pnpm --filter @ouruvector/web build

# ── Stage 3: Production runtime ──────────────────────────────────────────
FROM node:22-slim AS runtime

ENV NODE_ENV=production \
    NEXT_TELEMETRY_DISABLED=1

WORKDIR /app

# Next.js standalone output (if configured) or standard .next
COPY --from=build /app/packages/web/.next ./.next
COPY --from=build /app/packages/web/public ./public
COPY --from=build /app/packages/web/package.json ./
COPY --from=build /app/packages/web/next.config.ts ./
COPY --from=build /app/node_modules ./node_modules

EXPOSE 3000

HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=3 \
    CMD node -e "fetch('http://localhost:3000').then(r=>{if(!r.ok)throw 1})" || exit 1

CMD ["npx", "next", "start", "--port", "3000"]
