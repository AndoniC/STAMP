import { useEffect, useRef, useState } from 'react';
import { FiMaximize, FiMinimize, FiRefreshCw, FiCamera } from 'react-icons/fi';
import { api, Status } from '../api';

// Vídeo anotado: MJPEG de /api/stream en un <img>. El servidor dibuja todo (suelo, polígonos, panel), así que
// aquí solo se muestra, se superpone el estado (cargando, error, parado) y se ofrece pantalla completa.

type Props = { status: Status | null; reachable: boolean };

// GIF transparente de 1x1: se pone en el src al cerrar el stream.
const BLANK = 'data:image/gif;base64,R0lGODlhAQABAAAAACH5BAEKAAEALAAAAAABAAEAAAICTAEAOw==';

// <img> de un MJPEG que cierra la conexión al cambiar de URL o al desmontarse. Chrome NO la cierra solo por quitar
// el <img> del DOM: cada stream abandonado seguía ocupando una de las 6 conexiones por servidor, y con 6 abiertas
// las demás peticiones (Detener, estado...) se quedaban en cola para siempre. Ver ERRORS.md.
const MjpegImage = ({ url, onError }: { url: string; onError: () => void }) => {
    const ref = useRef<HTMLImageElement>(null);
    useEffect(() => {
        const img = ref.current;
        if (!img) return;
        img.src = url;
        return () => { img.src = BLANK; };
    }, [url]);
    return (
        <img ref={ref} className="viewer-img" alt="Vídeo anotado"
             onError={e => { if (e.currentTarget.src !== BLANK) onError(); }} />
    );
};

export const Viewer = ({ status, reachable }: Props) => {
    const [token, setToken] = useState(() => Date.now());
    const [fullscreen, setFullscreen] = useState(false);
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
        <div className={`viewer ${fullscreen ? 'is-fullscreen' : ''}`} ref={boxRef}>
            {reachable && state !== 'idle' && state !== 'error' && (
                <MjpegImage url={api.streamUrl(token)} onError={onError} />
            )}
            {overlay && (
                <div className={`viewer-overlay ${overlay.kind}`}>
                    {overlay.kind === 'loading' && <span className="spinner" aria-hidden="true" />}
                    <span>{overlay.text}</span>
                </div>
            )}
            <div className="viewer-tools">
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
