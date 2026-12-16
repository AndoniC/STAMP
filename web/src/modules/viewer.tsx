import { CSSProperties, MouseEvent as ReactMouseEvent, useEffect, useRef, useState } from 'react';
import { FiMaximize, FiMinimize, FiRefreshCw, FiCamera, FiZoomOut } from 'react-icons/fi';
import { api, Status } from '../api';

// Vídeo anotado: MJPEG de /api/stream en un <img>. El servidor dibuja todo (suelo, polígonos, panel), así que
// aquí solo se muestra, se superpone el estado (cargando, error, parado) y se ofrece pantalla completa.

type Props = { status: Status | null; reachable: boolean };

// GIF transparente de 1x1: se pone en el src al cerrar el stream.
const BLANK = 'data:image/gif;base64,R0lGODlhAQABAAAAACH5BAEKAAEALAAAAAABAAEAAAICTAEAOw==';

// <img> de un MJPEG que cierra la conexión al cambiar de URL o al desmontarse. Chrome NO la cierra solo por quitar
// el <img> del DOM: cada stream abandonado seguía ocupando una de las 6 conexiones por servidor, y con 6 abiertas
// las demás peticiones (Detener, estado...) se quedaban en cola para siempre. Ver ERRORS.md.
const MjpegImage = ({ url, onError, style }: { url: string; onError: () => void; style?: CSSProperties }) => {
    const ref = useRef<HTMLImageElement>(null);
    useEffect(() => {
        const img = ref.current;
        if (!img) return;
        img.src = url;
        return () => { img.src = BLANK; };
    }, [url]);
    return (
        <img ref={ref} className="viewer-img" alt="Vídeo anotado" style={style} draggable={false}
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

export const Viewer = ({ status, reachable }: Props) => {
    const [token, setToken] = useState(() => Date.now());
    const [fullscreen, setFullscreen] = useState(false);
    const [zoom, setZoom] = useState<Zoom>(NO_ZOOM);
    const drag = useRef<{ x: number; y: number; zx: number; zy: number } | null>(null);
    const boxRef = useRef<HTMLDivElement>(null);
    const lastState = useRef<string | null>(null);
    const retry = useRef<number | null>(null);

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
            {reachable && state !== 'idle' && state !== 'error' && (
                <MjpegImage url={api.streamUrl(token)} onError={onError}
                            style={zoomed ? { transform: `translate(${zoom.x}px, ${zoom.y}px) scale(${zoom.scale})` } : undefined} />
            )}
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
                <button type="button" title="Pantalla completa (F)" onClick={toggleFullscreen}>
                    {fullscreen ? <FiMinimize aria-hidden="true" /> : <FiMaximize aria-hidden="true" />}
                </button>
            </div>
        </div>
    );
};

export default Viewer;
