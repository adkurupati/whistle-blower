# Two-stage build: node builds the SPA, nginx serves it + reverse-proxies /api/.
# The container's only published port is 80 (mapped in docker-compose.prod.yml).

# ---- stage 1: build SPA ----
FROM node:22-alpine AS builder
WORKDIR /src

# Install deps first for layer caching.
# `--legacy-peer-deps` because openapi-typescript 7.x has a peer-dep on
# typescript 5.x while the project uses typescript 6.x. The devDep is only
# used by the `npm run gen:types` script, which this image doesn't run —
# the SPA build itself is unaffected. If the project ever drops down to
# typescript 5 or openapi-typescript widens its peer range, drop the flag.
COPY package.json package-lock.json* ./
RUN npm ci --no-audit --no-fund --legacy-peer-deps

COPY . .

# Same-origin build: the SPA talks to /api/*, nginx strips /api/ and proxies
# to the backend container on port 8000. No CORS roundtrip.
ENV VITE_API_BASE_URL=/api
RUN npm run build

# ---- stage 2: nginx static + reverse proxy ----
FROM nginx:1.27-alpine AS web
# Replace the default server config with ours.
COPY nginx.conf /etc/nginx/conf.d/default.conf
# SPA dist.
COPY --from=builder /src/dist /usr/share/nginx/html

EXPOSE 80
# Nginx image's default CMD runs nginx foreground; no override needed.
