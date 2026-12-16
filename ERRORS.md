# Errores conocidos y soluciones

Problemas encontrados en STAMP y cómo se resolvieron. Los más recientes van primero.

## Índice

- [Web: Detener no para el modelo y los botones se quedan deshabilitados (2026-12-16)](#web-detener-no-para-el-modelo-y-los-botones-se-quedan-deshabilitados-2026-12-16)
- [Docker: `gst-discoverer-1.0 not found` al iniciar con el lector GStreamer (2026-12-16)](#docker-gst-discoverer-10-not-found-al-iniciar-con-el-lector-gstreamer-2026-12-16)
- [La web sigue mostrando `/hostmodel/STAMP` tras cambiar el compose (2026-12-16)](#la-web-sigue-mostrando-hostmodelstamp-tras-cambiar-el-compose-2026-12-16)
- [Docker build: `Cannot uninstall blinker 1.4` al instalar Flask (2026-12-16)](#docker-build-cannot-uninstall-blinker-14-al-instalar-flask-2026-12-16)

---

### Web: Detener no para el modelo y los botones se quedan deshabilitados (2026-12-16)

**Síntoma:** tras iniciar y parar (o reiniciar) varias veces, al pulsar Detener los botones "Reiniciar" y "Detener"
se quedan deshabilitados para siempre, el modelo sigue corriendo y el vídeo se sigue actualizando. La web tampoco
refleja el estado.

**Causa:** cada vez que el visor cambiaba de stream (nueva ejecución, parada, reconexión), quitaba el `<img>` del
MJPEG, pero Chrome no cierra la conexión de un `multipart/x-mixed-replace` solo porque se quite la imagen del DOM.
Chrome permite 6 conexiones HTTP/1.1 por servidor: con 6 streams abandonados abiertos, el resto de peticiones
(`POST /api/stop`, `/api/status`...) se quedaban en la cola del navegador sin llegar nunca a la API. Además, mientras
no había frame (modelo cargando), el servidor no escribía nada en el stream y no se enteraba de que el cliente se
había ido. Reproducido con Playwright: el contador `viewers` de `/api/status` subía de uno en uno en cada
iniciar/parar, y a la 5.ª vuelta Detener ya no llegaba.

**Solución:**
- `web/src/modules/viewer.tsx`: `MjpegImage` pone un GIF vacío en el `src` al cambiar de URL o al desmontarse, y
  así Chrome cierra la conexión.
- `server/app.py` (`/stream`): sin frame todavía, envía cada 2 s una imagen de relleno diminuta, para que una
  escritura fallida descubra a los clientes que se han ido.
- `web/src/api.ts`: las peticiones se abortan a los 45 s, para que un botón nunca se quede deshabilitado
  indefinidamente.

Comprobado: 8 vueltas de iniciar/parar con `viewers` a 0 al parar y 1 con el motor en marcha.

Ojo en desarrollo: el proxy de `webpack serve` no cierra la conexión con la API cuando el navegador cierra la suya,
así que allí `viewers` sigue subiendo. Llamando a la API directamente no pasa. nginx (Docker) cierra por defecto
la conexión con la API cuando el cliente se va (`proxy_ignore_client_abort off`), aunque esto no se ha comprobado aquí.

---

### Docker: `gst-discoverer-1.0 not found` al iniciar con el lector GStreamer (2026-12-16)

**Síntoma:** al pulsar Iniciar en la web (lector `gstreamer`, el de por defecto), la ejecución pasa a error con:

```
Error: gst-discoverer-1.0 not found. Install GStreamer or use --reader/--writer opencv.
```

**Causa:** el Dockerfile instalaba `gstreamer1.0-tools`, que trae `gst-launch-1.0` y `gst-inspect-1.0`, pero
`gst-discoverer-1.0` está en otro paquete de Ubuntu, `gstreamer1.0-plugins-base-apps`. `tools/video_poly.py` lo usa
para leer el tamaño, los FPS y la duración de la entrada.

**Solución:** se añade `gstreamer1.0-plugins-base-apps` a la capa de GStreamer de `docker/Dockerfile`, y la
comprobación del final de la capa de onnxruntime falla si no está `gst-discoverer-1.0`. Hay que reconstruir:
`docker compose build && docker compose up -d --force-recreate stamp-api`. Mientras tanto, se puede elegir el lector
`opencv` en "Opciones avanzadas".

---

### La web sigue mostrando `/hostmodel/STAMP` tras cambiar el compose (2026-12-16)

**Síntoma:** después de cambiar en `docker-compose.yaml` la ruta de los modelos de `/hostmodel/STAMP` a
`/hostmodels/STAMP`, la web sigue diciendo `No hay modelos en /hostmodel/STAMP, /workspace/models, /workspace/runs`,
y `GET /api/files` devuelve `"model_dirs": ["/hostmodel/STAMP", ...]`.

**Causa:** las variables de entorno (`STAMP_MODEL_DIRS`, `STAMP_MODEL_UPLOAD_DIR`) y los volúmenes se fijan al
**crear** el contenedor. `docker compose restart` reinicia el mismo contenedor sin volver a leer `docker-compose.yaml`.
El código sí se actualiza, porque llega por el volumen `/workspace`, y eso despista.

**Solución:** recrear el contenedor:

```bash
docker compose up -d --force-recreate stamp-api
```

`deploy/run_docker.sh` vuelve a pasar el entorno al servicio systemd en cada arranque
(`/etc/default/stamp-api`), así que no hace falta nada más. Regla general: si se cambia `environment`, `volumes`,
`ports` o `devices` en el compose, `up -d` (recrea); si solo cambia código Python o de la web, basta con `restart`.

---

### Docker build: `Cannot uninstall blinker 1.4` al instalar Flask (2026-12-16)

**Síntoma:** `docker compose build` falla en la capa de la API web (`docker/Dockerfile`, línea
`RUN python3.12 -m pip install --no-cache-dir -r /tmp/requirements_api.txt -c /tmp/constraints.txt`) con:

```
error: uninstall-distutils-installed-package
× Cannot uninstall blinker 1.4
╰─> It is a distutils installed project and thus we cannot accurately determine which files belong to it which would lead to only a partial uninstall.
```

y el target `stamp-api` no se construye.

**Causa:** el paquete de apt `python3-blinker` deja `blinker 1.4` en `/usr/lib/python3/dist-packages`, instalado con
distutils. Flask 3 necesita `blinker>=1.9`, así que pip intenta desinstalar la 1.4. No puede, porque un paquete
instalado con distutils no tiene lista de ficheros.

**Solución:** en `docker/Dockerfile`, antes de instalar `requirements/api.txt`, se instala `blinker>=1.9` con
`--ignore-installed`. Así queda instalado encima, sin desinstalar el de apt. Al final de la capa se importa Flask para
comprobarlo:

```dockerfile
RUN python3.12 -m pip install --no-cache-dir --ignore-installed "blinker>=1.9" \
    && python3.12 -m pip install --no-cache-dir -r /tmp/requirements_api.txt -c /tmp/constraints.txt \
    && python3.12 -c "import flask, flask_cors; print('Flask', flask.__version__, 'OK')"
```

Si otro paquete de apt da el mismo error, se arregla igual: se instala antes con `--ignore-installed`.
