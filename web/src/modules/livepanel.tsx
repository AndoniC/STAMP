import { useEffect, useRef, useState } from 'react';
import toast from 'react-hot-toast';
import { FiPause, FiPlay, FiSkipForward } from 'react-icons/fi';
import { api, LiveParams, Status } from '../api';

// Parámetros que cambian en caliente, sin recargar nada: los equivalentes a las teclas de online_poly.py
// (S suelo, Ctrl+P panel, Espacio pausa, N siguiente) y a --threshold, --nms y --merge.

type Props = { status: Status | null; onStatus: (s: Status) => void };

const PANELS: { value: LiveParams['panel']; label: string }[] = [
    { value: 'top', label: 'Arriba' },
    { value: 'left', label: 'Izquierda' },
    { value: 'overlay', label: 'Encima' },
    { value: 'none', label: 'Sin panel' },
];

const WIDTHS = [
    { value: 960, label: '960 px' },
    { value: 1280, label: '1280 px' },
    { value: 1920, label: '1920 px' },
    { value: 0, label: 'Original' },
];

// Mientras se arrastra un slider, el estado que llega por polling no pisa el valor local durante este tiempo.
const LOCAL_HOLD_MS = 1500;
const SEND_DELAY_MS = 120;

// Texto de fusión: se envía al pulsar Enter o al salir del campo (a medio escribir, 'van=' no es válido).
const MergeInput = ({ value, onCommit }: { value: string; onCommit: (v: string) => void }) => {
    const [text, setText] = useState(value);
    useEffect(() => setText(value), [value]);
    const commit = () => { if (text.trim() !== value) onCommit(text.trim() || 'none'); };
    return (
        <input type="text" value={text} placeholder="van=car,bus=truck  (Enter)"
               onChange={e => setText(e.target.value)} onBlur={commit}
               onKeyDown={e => { if (e.key === 'Enter') commit(); }} />
    );
};

export const LivePanel = ({ status, onStatus }: Props) => {
    const [params, setParams] = useState<LiveParams | null>(null);
    const lastLocal = useRef(0);
    const pending = useRef<Partial<LiveParams>>({});
    const timer = useRef<number | null>(null);

    useEffect(() => {
        if (status && Date.now() - lastLocal.current > LOCAL_HOLD_MS) setParams(status.params);
    }, [status]);

    useEffect(() => () => { if (timer.current) window.clearTimeout(timer.current); }, []);

    const flush = async () => {
        const body = pending.current;
        pending.current = {};
        timer.current = null;
        try {
            onStatus(await api.params(body));
        } catch (e: any) {
            toast.error(`No se pudo cambiar: ${e.message}`);
        }
    };

    const change = (patch: Partial<LiveParams>, immediate = false) => {
        lastLocal.current = Date.now();
        setParams(p => (p ? { ...p, ...patch } : p));
        pending.current = { ...pending.current, ...patch };
        if (timer.current) window.clearTimeout(timer.current);
        if (immediate) flush();
        else timer.current = window.setTimeout(flush, SEND_DELAY_MS);
    };

    // Atajos de teclado globales (app.tsx emite estos eventos).
    useEffect(() => {
        const onKey = (e: Event) => {
            const key = (e as CustomEvent<string>).detail;
            if (!params || !status) return;
            if (key === 'ground' && status.has_ground) change({ show_ground: !params.show_ground }, true);
            if (key === 'axes' && status.has_ground) change({ show_axes: !params.show_axes }, true);
            if (key === 'vectors' && status.has_ground) change({ show_vectors: !params.show_vectors }, true);
            if (key === 'pause') change({ paused: !params.paused }, true);
            if (key === 'panel') {
                const i = PANELS.findIndex(p => p.value === params.panel);
                change({ panel: PANELS[(i + 1) % PANELS.length].value }, true);
            }
            if (key === 'step') step();
        };
        window.addEventListener('stamp:key', onKey);
        return () => window.removeEventListener('stamp:key', onKey);
    });

    const step = async () => {
        if (!status || status.live) return;
        try {
            onStatus(await api.step());
        } catch (e: any) {
            toast.error(e.message);
        }
    };

    if (!params || !status) return null;

    const nmsOn = params.nms < 1;
    const mergeMode = params.merge === 'auto' || params.merge === 'none' ? params.merge : 'custom';
    const running = status.state === 'running' || status.state === 'ended';
    const classes = status.model?.classes || [];

    return (
        <section className="card">
            <header className="card-header">
                <h2>Parámetros en vivo</h2>
                <div className="row tight">
                    <button type="button" className={`btn small ${params.paused ? 'primary' : ''}`}
                            onClick={() => change({ paused: !params.paused }, true)} disabled={!running}
                            title="Pausa / continuar (Espacio)">
                        {params.paused ? <FiPlay aria-hidden="true" /> : <FiPause aria-hidden="true" />}
                        {params.paused ? 'Continuar' : 'Pausa'}
                    </button>
                    <button type="button" className="btn small" onClick={step}
                            disabled={!running || status.live || !params.paused}
                            title="Siguiente frame en pausa (N); solo vídeos y carpetas">
                        <FiSkipForward aria-hidden="true" /> Siguiente
                    </button>
                </div>
            </header>

            <div className="field">
                <div className="field-label">
                    <label htmlFor="p-threshold">Umbral de confianza</label>
                    <span className="value">{params.threshold.toFixed(2)}</span>
                </div>
                <input id="p-threshold" type="range" min={0.05} max={0.95} step={0.01} value={params.threshold}
                       onChange={e => change({ threshold: Number(e.target.value) })} />
            </div>

            <div className="field">
                <div className="field-label">
                    <label className="check inline">
                        <input type="checkbox" checked={nmsOn}
                               onChange={e => change({ nms: e.target.checked ? 0.7 : 1 }, true)} />
                        NMS entre clases (IoU)
                    </label>
                    <span className="value">{nmsOn ? params.nms.toFixed(2) : 'off'}</span>
                </div>
                <input type="range" min={0.1} max={0.95} step={0.01} value={nmsOn ? params.nms : 0.95}
                       disabled={!nmsOn} aria-label="IoU de NMS"
                       onChange={e => change({ nms: Number(e.target.value) })} />
            </div>

            <div className="field">
                <label htmlFor="p-merge">Fusionar clases</label>
                <div className="row">
                    <select id="p-merge" value={mergeMode} onChange={e => {
                        const v = e.target.value;
                        change({ merge: v === 'custom' ? (classes.includes('van') ? 'van=car' : '') : v }, true);
                    }}>
                        <option value="auto">Automático (van=car si existen)</option>
                        <option value="none">No fusionar</option>
                        <option value="custom">Personalizado</option>
                    </select>
                    {mergeMode === 'custom' && <MergeInput value={params.merge} onCommit={v => change({ merge: v }, true)} />}
                </div>
                {classes.length > 0 && <div className="hint">Clases: {classes.join(', ')}</div>}
            </div>

            <div className="field">
                <label className={`switch ${!status.has_ground ? 'disabled' : ''}`}
                       title={status.has_ground ? 'Rejilla métrica, horizonte y marcas de distancia (S)' : 'Sin JSON de suelo en esta ejecución'}>
                    <input type="checkbox" checked={params.show_ground && status.has_ground}
                           disabled={!status.has_ground}
                           onChange={e => change({ show_ground: e.target.checked }, true)} />
                    <span className="switch-track" aria-hidden="true" />
                    Plano del suelo (S)
                </label>
                <label className={`switch ${!status.has_ground ? 'disabled' : ''}`}
                       title={status.has_ground ? 'Flechas de los ejes X e Y con sus textos, sobre la rejilla (C)' : 'Sin JSON de suelo en esta ejecución'}>
                    <input type="checkbox" checked={params.show_axes && status.has_ground}
                           disabled={!status.has_ground}
                           onChange={e => change({ show_axes: e.target.checked }, true)} />
                    <span className="switch-track" aria-hidden="true" />
                    Sistema de coordenadas (C)
                </label>
                <label className={`switch ${!status.has_ground ? 'disabled' : ''}`}
                       title={status.has_ground ? 'Vectores de posición de cada objeto, en cm (V)' : 'Sin JSON de suelo en esta ejecución'}>
                    <input type="checkbox" checked={params.show_vectors && status.has_ground}
                           disabled={!status.has_ground}
                           onChange={e => change({ show_vectors: e.target.checked }, true)} />
                    <span className="switch-track" aria-hidden="true" />
                    Vectores de posición (V)
                </label>
            </div>

            <div className="field">
                <label>Panel de información (P)</label>
                <div className="segmented" role="radiogroup" aria-label="Posición del panel">
                    {PANELS.map(p => (
                        <button key={p.value} type="button" role="radio" aria-checked={params.panel === p.value}
                                className={params.panel === p.value ? 'active' : ''}
                                onClick={() => change({ panel: p.value }, true)}>
                            {p.label}
                        </button>
                    ))}
                </div>
            </div>

            <details className="advanced">
                <summary>Calidad del vídeo</summary>
                <div className="field">
                    <div className="field-label">
                        <label htmlFor="p-quality">Calidad JPEG</label>
                        <span className="value">{params.jpeg_quality}</span>
                    </div>
                    <input id="p-quality" type="range" min={30} max={100} step={5} value={params.jpeg_quality}
                           onChange={e => change({ jpeg_quality: Number(e.target.value) })} />
                </div>
                <div className="field">
                    <label>Ancho máximo del vídeo</label>
                    <div className="segmented">
                        {WIDTHS.map(w => (
                            <button key={w.value} type="button" className={params.max_width === w.value ? 'active' : ''}
                                    onClick={() => change({ max_width: w.value }, true)}>
                                {w.label}
                            </button>
                        ))}
                    </div>
                </div>
                <div className="grid-2">
                    <div className="field">
                        <label htmlFor="p-font">Escala del texto (0 = auto)</label>
                        <input id="p-font" type="number" min={0} max={3} step={0.05} value={params.font_scale}
                               onChange={e => change({ font_scale: Number(e.target.value) || 0 })} />
                    </div>
                    <div className="field">
                        <label htmlFor="p-panelsize">Tamaño del panel (0 = auto)</label>
                        <input id="p-panelsize" type="number" min={0} max={2000} step={10} value={params.panel_size}
                               onChange={e => change({ panel_size: Math.round(Number(e.target.value) || 0) })} />
                    </div>
                </div>
            </details>
        </section>
    );
};

export default LivePanel;
