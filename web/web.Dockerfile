# STAMP web: node (to build the React app) + nginx (to serve it and proxy /api to stamp-api).
# Same scheme as parkedge_v1.0/web/webOne.Dockerfile: docker-compose mounts ./web at /app and startup.sh runs
# npm install (if needed) + npm run build, then starts nginx with nginx.conf.
FROM node:22-alpine

WORKDIR /app

RUN apk add --no-cache nginx && mkdir -p /usr/share/nginx/html

COPY package*.json ./
RUN npm install --no-audit --no-fund

COPY nginx.conf /etc/nginx/http.d/default.conf

EXPOSE 80
