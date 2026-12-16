import { Status } from '../api';

// Barra de tiempos por etapa, como la de parkedge_v1.0, debajo del vídeo. Mismas claves que TIMING_STAGES de
// server/engine.py. El detector y el dibujo van en hilos distintos y se solapan, así que cada uno tiene su barra,
// las dos a la misma escala: el frame rate lo marca la más larga.

type Stage = { key: string; label: string; color: string; title: string };

const DETECTOR: Stage[] = [
    { key: 'wait', label: 'Espera del frame', color: '#64748b',
      title: 'El detector esperando al lector: decodificación del vídeo o llegada del frame de la cámara' },
    { key: 'infer', label: 'Inferencia', color: '#ef4444',
      title: 'PolyModel.predict: subida a GPU, preproceso, red y umbral' },
    { key: 'post', label: 'Postproceso', color: '#f59e0b',
      title: 'Polígonos, fusión de clases y NMS (fuera del tiempo de inferencia)' },
];

const DRAWING: Stage[] = [
    { key: 'floor', label: 'Suelo', color: '#10b981', title: 'Rejilla, horizonte y ejes del plano del suelo' },
    { key: 'detections', label: 'Detecciones', color: '#3b82f6', title: 'Cajas y polígonos' },
    { key: 'vectors', label: 'Vectores', color: '#a855f7', title: 'Vectores de posición en cm' },
    { key: 'panel', label: 'Panel', color: '#0ea5e9', title: 'Panel de información' },
    { key: 'resize', label: 'Redimensionar', color: '#94a3b8', title: 'Reducción al ancho máximo del stream' },
    { key: 'encode', label: 'JPEG', color: '#ec4899', title: 'Codificación JPEG para el stream' },
];

const fmt = (ms: number) => `${ms.toFixed(ms < 10 ? 1 : 0)} ms`;

const Bar = ({ title, note, stages, byKey, scale }: {
    title: string; note?: string; stages: Stage[]; byKey: Record<string, number>; scale: number;
}) => {
    const items = stages.map(st => ({ ...st, ms: byKey[st.key] ?? 0 }));
    const sum = items.reduce((acc, st) => acc + st.ms, 0);
    return (
        <div className="timing-group">
            <div className="timing-group-title">
                {title}: <b>{fmt(sum)}</b>{note && <span className="timing-note">{note}</span>}
            </div>
            <div className="timing-bar">
                {items.filter(st => st.ms > 0).map(st => {
                    const pct = (st.ms / scale) * 100;
                    return (
                        <div key={st.key} className="timing-segment"
                             style={{ width: `${pct}%`, backgroundColor: st.color }}
                             title={`${st.label}: ${st.ms.toFixed(1)} ms (${((st.ms / (sum || 1)) * 100).toFixed(0)}% del grupo)`}>
                            {pct >= 9 ? `${st.ms.toFixed(0)} ms` : ''}
                        </div>
                    );
                })}
            </div>
            <div className="timing-legend">
                {items.map(st => (
                    <span key={st.key} className="timing-legend-item" title={st.title}>
                        <span className="timing-dot" style={{ backgroundColor: st.color }} />
                        {st.label}: <b>{fmt(st.ms)}</b>
                    </span>
                ))}
            </div>
        </div>
    );
};

export const TimingBar = ({ status }: { status: Status | null }) => {
    const timings = status?.timings;
    if (!status || !timings || (status.state !== 'running' && status.state !== 'ended')) return null;
    const byKey: Record<string, number> = {};
    timings.stages.forEach(s => { byKey[s.key] = s.ms; });
    const sum = (stages: Stage[]) => stages.reduce((acc, st) => acc + (byKey[st.key] ?? 0), 0);
    const detector = sum(DETECTOR);
    const drawing = sum(DRAWING);
    if (detector <= 0 && drawing <= 0) return null;
    // Las dos barras a la misma escala: el tiempo entre frames mostrados, o la más larga si la supera.
    const scale = Math.max(timings.frame_ms, detector, drawing);
    const fps = timings.frame_ms > 0 ? 1000 / timings.frame_ms : 0;
    return (
        <div className="card timing-panel">
            <div className="timing-header">
                <span>Tiempos por etapa <span className="timing-note">media de los últimos 30 frames</span></span>
                <span className="timing-total">
                    {timings.frame_ms > 0 ? `${timings.frame_ms.toFixed(0)} ms entre frames · ${fps.toFixed(1)} FPS` : '—'}
                </span>
            </div>
            <Bar title="Detector" stages={DETECTOR} byKey={byKey} scale={scale} />
            <Bar title="Dibujo y envío" stages={DRAWING} byKey={byKey} scale={scale}
                 note={timings.drawing ? 'en paralelo con el detector' : 'sin nadie mirando no se dibuja'} />
        </div>
    );
};

export default TimingBar;
