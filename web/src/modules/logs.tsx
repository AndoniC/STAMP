import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import {
    FaBroom, FaChevronDown, FaChevronRight, FaClipboard, FaClipboardCheck, FaFilter, FaICursor, FaPause, FaPlay,
} from 'react-icons/fa';
import { api, LogEntry } from '../api';

// Mensajes del motor (carga del modelo, suelo, errores...), los mismos que imprime online_poly.py en consola.
// Mismos controles que el panel de logs de parkedge_v1.0: filtro, auto-scroll, no-focus, pausar, seleccionar,
// copiar y limpiar.

const POLL_MS = 2000;
const MAX_LINES = 2000;

const time = (t: number) => new Date(t * 1000).toLocaleTimeString();

export const Logs = () => {
    const [logs, setLogs] = useState<LogEntry[]>([]);
    const [open, setOpen] = useState(false);
    const [paused, setPaused] = useState(false);
    const [autoScroll, setAutoScroll] = useState(true);
    // No-focus: el auto-scroll solo mueve la lista, no la página (sin él, la página baja hasta los logs).
    const [noFocus, setNoFocus] = useState(true);
    const [filter, setFilter] = useState('');
    const [copied, setCopied] = useState(false);
    const lastId = useRef(0);
    const session = useRef<string | null>(null);
    const listRef = useRef<HTMLDivElement>(null);

    useEffect(() => {
        if (paused) return;
        let cancelled = false;
        const poll = async () => {
            try {
                let res = await api.logs(lastId.current);
                if (cancelled) return;
                // La API se ha reiniciado: sus ids empiezan otra vez en 1, así que se piden todos de nuevo.
                if (res.session !== session.current) {
                    const restarted = session.current !== null && lastId.current > 0;
                    session.current = res.session;
                    if (restarted) {
                        lastId.current = 0;
                        res = await api.logs(0);
                        if (cancelled) return;
                        setLogs([{ id: 0, t: Date.now() / 1000, level: 'warning', text: '--- API reiniciada ---' }]);
                    }
                }
                if (!res.logs.length) return;
                lastId.current = res.logs[res.logs.length - 1].id;
                setLogs(prev => [...prev, ...res.logs].slice(-MAX_LINES));
            } catch { /* API caída: el visor ya lo indica */ }
        };
        poll();
        const id = setInterval(poll, POLL_MS);
        return () => { cancelled = true; clearInterval(id); };
    }, [paused]);

    useLayoutEffect(() => {
        const el = listRef.current;
        if (!autoScroll || !el) return;
        el.scrollTop = el.scrollHeight;
        if (!noFocus) el.scrollIntoView({ behavior: 'smooth', block: 'end' });
    }, [logs, autoScroll, noFocus, open]);

    const shown = filter
        ? logs.filter(l => `${l.level} ${l.text}`.toLowerCase().includes(filter.toLowerCase()))
        : logs;

    const clear = async () => {
        try { await api.clearLogs(); } catch { /* sin API: se limpia solo aquí */ }
        setLogs([]);
    };

    const selectAll = () => {
        if (!listRef.current) return;
        const range = document.createRange();
        range.selectNodeContents(listRef.current);
        const selection = window.getSelection();
        selection?.removeAllRanges();
        selection?.addRange(range);
    };

    const copy = async () => {
        const text = shown.map(l => `${time(l.t)} [${l.level.toUpperCase()}] ${l.text}`).join('\n');
        try {
            await navigator.clipboard.writeText(text);
        } catch {
            // navigator.clipboard solo existe con https o localhost: desde otro PC por http se copia a la antigua.
            const area = document.createElement('textarea');
            area.value = text;
            area.style.position = 'fixed';
            area.style.opacity = '0';
            document.body.appendChild(area);
            area.select();
            document.execCommand('copy');
            area.remove();
        }
        setCopied(true);
        window.setTimeout(() => setCopied(false), 2000);
    };

    return (
        <section className="card logs">
            <div className="logs-header">
                <button type="button" className="logs-toggle" onClick={() => setOpen(!open)} aria-expanded={open}>
                    {open ? <FaChevronDown /> : <FaChevronRight />}
                    <h2>Mensajes del servidor</h2>
                    {logs.length > 0 && <span className="logs-count">{logs.length}</span>}
                    {paused && <span className="logs-count paused">en pausa</span>}
                </button>
                {open && (
                    <div className="logs-tools">
                        <div className="logs-filter">
                            <FaFilter aria-hidden="true" />
                            <input placeholder="Filtrar..." value={filter} onChange={e => setFilter(e.target.value)}
                                   aria-label="Filtrar mensajes" />
                        </div>
                        <label className="logs-check" title="Bajar al último mensaje cuando llega uno nuevo">
                            <input type="checkbox" checked={autoScroll} onChange={() => setAutoScroll(!autoScroll)} />
                            Auto-scroll
                        </label>
                        <label className="logs-check"
                               title="El auto-scroll mueve solo la lista; desmarcado, también lleva la página hasta los mensajes">
                            <input type="checkbox" checked={noFocus} onChange={() => setNoFocus(!noFocus)} />
                            No-focus
                        </label>
                        <button type="button" className={`icon-button ${paused ? 'on-green' : ''}`}
                                onClick={() => setPaused(!paused)} title={paused ? 'Reanudar' : 'Pausar'}>
                            {paused ? <FaPlay /> : <FaPause />}
                        </button>
                        <button type="button" className="icon-button" onClick={selectAll} title="Seleccionar todo">
                            <FaICursor />
                        </button>
                        <button type="button" className={`icon-button ${copied ? 'on-blue' : ''}`} onClick={copy}
                                title={copied ? '¡Copiado!' : filter ? 'Copiar los mensajes filtrados' : 'Copiar mensajes'}>
                            {copied ? <FaClipboardCheck /> : <FaClipboard />}
                        </button>
                        <button type="button" className="icon-button danger" onClick={clear}
                                title="Limpiar (borra los mensajes también en el servidor)">
                            <FaBroom />
                        </button>
                    </div>
                )}
            </div>
            {open && (
                <div className="logs-list" ref={listRef}>
                    {shown.length === 0
                        ? <div className="logs-empty">{filter ? 'Ningún mensaje coincide con el filtro.' : 'No hay mensajes.'}</div>
                        : shown.map(l => (
                            <div key={l.id} className={`log-line ${l.level}`}>
                                <span className="log-time">{time(l.t)}</span>
                                <span className="log-level">[{l.level.toUpperCase()}]</span>
                                <span className="log-text">{l.text}</span>
                            </div>
                        ))}
                </div>
            )}
        </section>
    );
};

export default Logs;
