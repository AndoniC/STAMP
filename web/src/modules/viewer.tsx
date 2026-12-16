import { CSSProperties, MouseEvent as ReactMouseEvent, RefObject, useEffect, useRef, useState } from 'react';
import { FiMaximize, FiMinimize, FiRefreshCw, FiCamera, FiZoomOut, FiVideo, FiSquare } from 'react-icons/fi';
import { api, Status } from '../api';

// Vídeo anotado: MJPEG de /api/stream en un <img>. El servidor dibuja todo (suelo, polígonos, panel), así que
// aquí solo se muestra, se superpone el estado (cargando, error, parado) y se ofrece pantalla completa.

type Props = { status: Status | null; reachable: boolean };

// GIF transparente de 1x1: se pone en el src al cerrar el stream.
const BLANK = 'data:image/gif;base64,R0lGODlhAQABAAAAACH5BAEKAAEALAAAAAABAAEAAAICTAEAOw==';

// <img> de un MJPEG que cierra la conexión al cambiar de URL o al desmontarse. Chrome NO la cierra solo por quitar
// el <img> del DOM: cada stream abandonado seguía ocupando una de las 6 conexiones por servidor, y con 6 abiertas
// las demás peticiones (Detener, estado...) se quedaban en cola para siempre. Ver ERRORS.md.
// crossOrigin="anonymous": con la API de otro dispositivo (CORS activado en server/app.py) el canvas de la grabación
// no queda "contaminado" y MediaRecorder puede leerlo.
type MjpegProps = { url: string; onError: () => void; style?: CSSProperties; imgRef: RefObject<HTMLImageElement> };
const MjpegImage = ({ url, onError, style, imgRef: ref }: MjpegProps) => {
    useEffect(() => {
        const img = ref.current;
        if (!img) return;
        img.src = url;
        return () => { img.src = BLANK; };
    }, [url]);
    return (
        <img ref={ref} className="viewer-img" alt="Vídeo anotado" style={style} draggable={false} crossOrigin="anonymous"
             onError={e => { if (e.currentTarget.src !== BLANK) onError(); }} />
    );
};

// Zoom: escala y desplazamiento (px) de la imagen dentro del visor. Ctrl + rueda acerca hacia el ratón (también el
// gesto de pellizcar del touchpad, que llega como rueda con Ctrl); con zoom se arrastra para moverse; doble clic o
// el botón de la lupa vuelven al 100 %.
type Zoom = { scale: number; x: number; y: number };
const NO_ZOOM: Zoom = { scale: 1, x: 0, y: 0 };
const MAX_ZOOM = 10;

// Que la imagen escalada no deje huecos: el desplazamiento queda entre (tamaño - tamaño·escala) y 0.
function clampZoom(z: Zoom, width: number, height: number): Zoom {
    if (z.scale <= 1.001) return NO_ZOOM;
    return {
        scale: z.scale,
        x: Math.min(0, Math.max(width - width * z.scale, z.x)),
        y: Math.min(0, Math.max(height - height * z.scale, z.y)),
    };
}

// Grabación: cada frame del <img> se copia a un canvas (a su resolución original, sin el zoom del visor) y
// MediaRecorder graba canvas.captureStream(). Lo que se ve es lo que dibuja el servidor (panel, suelo, ejes...),
// así que el vídeo lleva lo mismo. MP4 (H.264) si el navegador lo sabe grabar (Chrome 126+), si no WebM.
const REC_FPS = 30;
const REC_TYPES = ['video/mp4;codecs=avc1', 'video/mp4', 'video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm'];

type Recording = {
    recorder: MediaRecorder; canvas: HTMLCanvasElement; timer: number; chunks: Blob[]; type: string; started: number;
};

function stamp(): string {
    const d = new Date();
    const p = (n: number) => String(n).padStart(2, '0');
    return `${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}_${p(d.getHours())}${p(d.getMinutes())}${p(d.getSeconds())}`;
}

function formatElapsed(s: number): string {
    const m = Math.floor(s / 60);
    return `${String(m).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`;
}

export const Viewer = ({ status, reachable }: Props) => {
    const [token, setToken] = useState(() => Date.now());
    const [fullscreen, setFullscreen] = useState(false);
    const [zoom, setZoom] = useState<Zoom>(NO_ZOOM);
    const drag = useRef<{ x: number; y: number; zx: number; zy: number } | null>(null);
    const boxRef = useRef<HTMLDivElement>(null);
    const lastState = useRef<string | null>(null);
    const retry = useRef<number | null>(null);
    const imgRef = useRef<HTMLImageElement>(null);
    const recording = useRef<Recording | null>(null);
    const [recSeconds, setRecSeconds] = useState<number | null>(null);

    // Una ejecución nueva (o la API vuelve tras una caída): se reabre el stream.
    useEffect(() => {
        const state = reachable ? status?.state ?? null : 'unreachable';
        if (state === 'running' && lastState.current !== 'running') setToken(Date.now());
        lastState.current = state;
    }, [status?.state, reachable]);

    useEffect(() => {
        const handler = () => setFullscreen(document.fullscreenElement === boxRef.current);
        document.addEventListener('fullscreenchange', handler);
        return () => {
            document.removeEventListener('fullscreenchange', handler);
            if (retry.current) window.clearTimeout(retry.current);
        };
    }, []);

    // Tecla F: pantalla completa (como F1 en online_poly.py).
    useEffect(() => {
        const handler = () => toggleFullscreen();
        window.addEventListener('stamp:fullscreen', handler);
        return () => window.removeEventListener('stamp:fullscreen', handler);
    }, []);

    // La rueda se escucha a mano con passive: false: si no, preventDefault no impide el zoom de la página.
    useEffect(() => {
        const box = boxRef.current;
        if (!box) return;
        const onWheel = (e: WheelEvent) => {
            if (!e.ctrlKey) return;
            e.preventDefault();
            const rect = box.getBoundingClientRect();
            const mx = e.clientX - rect.left;
            const my = e.clientY - rect.top;
            setZoom(z => {
                const scale = Math.min(MAX_ZOOM, Math.max(1, z.scale * Math.exp(-e.deltaY * 0.0015)));
                const k = scale / z.scale;
                // El punto bajo el ratón se queda quieto.
                return clampZoom({ scale, x: mx - (mx - z.x) * k, y: my - (my - z.y) * k }, rect.width, rect.height);
            });
        };
        box.addEventListener('wheel', onWheel, { passive: false });
        return () => box.removeEventListener('wheel', onWheel);
    }, []);

    const onMouseDown = (e: ReactMouseEvent) => {
        if (zoom.scale <= 1 || e.button !== 0) return;
        if ((e.target as HTMLElement).closest('.viewer-tools')) return;
        e.preventDefault();
        drag.current = { x: e.clientX, y: e.clientY, zx: zoom.x, zy: zoom.y };
        const onMove = (ev: MouseEvent) => {
            const d = drag.current;
            const box = boxRef.current;
            if (!d || !box) return;
            setZoom(z => clampZoom({ scale: z.scale, x: d.zx + ev.clientX - d.x, y: d.zy + ev.clientY - d.y },
                                   box.clientWidth, box.clientHeight));
        };
        const onUp = () => {
            drag.current = null;
            window.removeEventListener('mousemove', onMove);
            window.removeEventListener('mouseup', onUp);
        };
        window.addEventListener('mousemove', onMove);
        window.addEventListener('mouseup', onUp);
    };

    // Al cambiar el tamaño del visor (pantalla completa, ventana) se recoloca dentro de los nuevos límites.
    useEffect(() => {
        const box = boxRef.current;
        if (!box || typeof ResizeObserver === 'undefined') return;
        const observer = new ResizeObserver(() => setZoom(z => clampZoom(z, box.clientWidth, box.clientHeight)));
        observer.observe(box);
        return () => observer.disconnect();
    }, []);

    const zoomed = zoom.scale > 1;

    const stopRecording = () => {
        const rec = recording.current;
        if (!rec) return;
        recording.current = null;
        window.clearInterval(rec.timer);
        setRecSeconds(null);
        if (rec.recorder.state !== 'inactive') rec.recorder.stop();  // onstop descarga el fichero
    };

    const startRecording = () => {
        const img = imgRef.current;
        if (recording.current || !img) return;
        if (typeof MediaRecorder === 'undefined') { alert('Este navegador no permite grabar vídeo (MediaRecorder).'); return; }
        const width = img.naturalWidth, height = img.naturalHeight;
        if (width < 32 || height < 32) { alert('Todavía no hay vídeo que grabar.'); return; }
        const canvas = document.createElement('canvas');
        // H.264 exige dimensiones pares.
        canvas.width = width - (width % 2);
        canvas.height = height - (height % 2);
        const ctx = canvas.getContext('2d');
        if (!ctx) return;
        const draw = () => {
            const cur = imgRef.current;
            if (!cur || !cur.complete || cur.naturalWidth < 32) return;
            try { ctx.drawImage(cur, 0, 0, canvas.width, canvas.height); } catch { /* frame roto: se repite el anterior */ }
        };
        draw();
        const type = REC_TYPES.find(t => MediaRecorder.isTypeSupported(t)) ?? '';
        let recorder: MediaRecorder;
        try {
            recorder = new MediaRecorder(canvas.captureStream(REC_FPS),
                                         { ...(type ? { mimeType: type } : {}), videoBitsPerSecond: 8_000_000 });
        } catch (e) {
            alert(`No se puede grabar: ${e instanceof Error ? e.message : e}`);
            return;
        }
        const rec: Recording = { recorder, canvas, chunks: [], type: recorder.mimeType || type || 'video/webm',
                                 started: Date.now(), timer: 0 };
        recorder.ondataavailable = e => { if (e.data.size) rec.chunks.push(e.data); };
        recorder.onstop = () => {
            if (!rec.chunks.length) return;
            const blob = new Blob(rec.chunks, { type: rec.type });
            const url = URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = `stamp_${stamp()}.${rec.type.includes('mp4') ? 'mp4' : 'webm'}`;
            document.body.appendChild(a);
            a.click();
            a.remove();
            window.setTimeout(() => URL.revokeObjectURL(url), 10_000);
        };
        // setInterval y no requestAnimationFrame: rAF se para del todo con la pestaña en segundo plano.
        rec.timer = window.setInterval(() => {
            draw();
            setRecSeconds(Math.floor((Date.now() - rec.started) / 1000));
        }, 1000 / REC_FPS);
        recorder.start(1000);
        recording.current = rec;
        setRecSeconds(0);
    };

    // Si el vídeo desaparece (Detener, error, API caída) o se desmonta el visor, se para y se descarga lo grabado.
    const streaming = reachable && status?.state !== 'idle' && status?.state !== 'error';
    useEffect(() => { if (!streaming) stopRecording(); }, [streaming]);
    useEffect(() => () => stopRecording(), []);

    const toggleFullscreen = () => {
        if (document.fullscreenElement) document.exitFullscreen();
        else boxRef.current?.requestFullscreen?.();
    };

    const onError = () => {
        // Corte del stream (API reiniciada, red...): reintento en 2 s.
        if (retry.current) window.clearTimeout(retry.current);
        retry.current = window.setTimeout(() => setToken(Date.now()), 2000);
    };

    const state = status?.state;
    const hasFrame = !!status && status.stats.frame_index >= 0;
    let overlay: { kind: string; text: string } | null = null;
    if (!reachable) overlay = { kind: 'error', text: 'La API no responde' };
    else if (!status) overlay = { kind: 'info', text: 'Conectando…' };
    else if (state === 'loading') overlay = { kind: 'loading', text: status.message };
    else if (state === 'error') overlay = { kind: 'error', text: status.message };
    else if (state === 'idle') overlay = { kind: 'info', text: 'Parado. Elige modelo y entrada y pulsa Iniciar.' };
    else if (!hasFrame) overlay = { kind: 'loading', text: 'Esperando el primer frame…' };

    return (
        <div className={`viewer ${fullscreen ? 'is-fullscreen' : ''} ${zoomed ? 'is-zoomed' : ''}`} ref={boxRef}
             onMouseDown={onMouseDown} onDoubleClick={() => setZoom(NO_ZOOM)}>
            {streaming && (
                <MjpegImage url={api.streamUrl(token)} onError={onError} imgRef={imgRef}
                            style={zoomed ? { transform: `translate(${zoom.x}px, ${zoom.y}px) scale(${zoom.scale})` } : undefined} />
            )}
            {recSeconds !== null && <span className="viewer-rec">REC {formatElapsed(recSeconds)}</span>}
            {zoomed && <span className="viewer-zoom">{Math.round(zoom.scale * 100)} %</span>}
            {overlay && (
                <div className={`viewer-overlay ${overlay.kind}`}>
                    {overlay.kind === 'loading' && <span className="spinner" aria-hidden="true" />}
                    <span>{overlay.text}</span>
                </div>
            )}
            <div className="viewer-tools" onDoubleClick={e => e.stopPropagation()}>
                {zoomed && (
                    <button type="button" title="Volver al 100 % (o doble clic en la imagen)" onClick={() => setZoom(NO_ZOOM)}>
                        <FiZoomOut aria-hidden="true" />
                    </button>
                )}
                <button type="button" title="Reconectar el vídeo" onClick={() => setToken(Date.now())}>
                    <FiRefreshCw aria-hidden="true" />
                </button>
                <a className="button" title="Descargar el frame actual (JPEG)" href={api.snapshotUrl()}
                   download={`stamp_${Date.now()}.jpg`} target="_blank" rel="noreferrer">
                    <FiCamera aria-hidden="true" />
                </a>
                {recSeconds !== null ? (
                    <button type="button" className="is-recording" title="Parar la grabación y descargar el vídeo"
                            onClick={stopRecording}>
                        <FiSquare aria-hidden="true" />
                    </button>
                ) : (
                    <button type="button" title="Grabar el vídeo tal como se ve (se descarga al parar)"
                            onClick={startRecording} disabled={!streaming || !hasFrame}>
                        <FiVideo aria-hidden="true" />
                    </button>
                )}
                <button type="button" title="Pantalla completa (F)" onClick={toggleFullscreen}>
                    {fullscreen ? <FiMinimize aria-hidden="true" /> : <FiMaximize aria-hidden="true" />}
                </button>
            </div>
        </div>
    );
};

export default Viewer;
