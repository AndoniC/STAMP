#!/bin/sh
# STAMP web container: build the React app from the mounted ./web (/app) and serve it with nginx.
set -eu

if [ -f /app/nginx.conf ]; then
    echo "[stamp-web] syncing nginx configuration"
    cp /app/nginx.conf /etc/nginx/http.d/default.conf
fi

# node_modules from the image are hidden by the ./web mount: install if missing or package.json changed.
if [ ! -d /app/node_modules ] || [ /app/package.json -nt /app/node_modules/.package-lock.json ]; then
    echo "[stamp-web] installing npm dependencies"
    npm install --no-audit --no-fund
fi

echo "[stamp-web] building"
npm run build

echo "[stamp-web] publishing build to nginx"
mkdir -p /usr/share/nginx/html
find /usr/share/nginx/html -mindepth 1 -maxdepth 1 -exec rm -rf {} +
cp -R build/. /usr/share/nginx/html/

echo "[stamp-web] starting nginx on :80"
exec nginx -g 'daemon off;'
