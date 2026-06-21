# =============================================================================
# Dockerfile for the RAG Document Q&A Frontend (React + Vite)
# =============================================================================
# Two-stage build:
#   1. Build stage — install deps + create production bundle.
#   2. Serve stage — lightweight Nginx server for the static assets.
# =============================================================================

# --- Stage 1: Build ---
FROM node:20-alpine AS build

WORKDIR /app

# Install dependencies (cached unless package*.json changes).
COPY package.json package-lock.json* ./
RUN npm ci

# Copy source and build.
COPY . .
RUN npm run build

# --- Stage 2: Serve ---
FROM nginx:alpine

# Copy the built assets to Nginx's serve directory.
COPY --from=build /app/dist /usr/share/nginx/html

# Custom Nginx config for SPA routing (redirect all paths to index.html).
RUN echo 'server { \
    listen 80; \
    location / { \
        root /usr/share/nginx/html; \
        try_files $uri $uri/ /index.html; \
    } \
}' > /etc/nginx/conf.d/default.conf

EXPOSE 80

CMD ["nginx", "-g", "daemon off;"]
