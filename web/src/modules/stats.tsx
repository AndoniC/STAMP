import { Status } from '../api';

// Cifras de la ejecución (las mismas del panel de online_poly.py), para leerlas sin depender del panel dibujado.

const STATE_LABEL: Record<string, string> = {
    idle: 'Parado', loading: 'Cargando', running: 'En marcha', ended: 'Fin de la entrada', error: 'Error',
};

type Props = { status: Status | null; reachable: boolean };

const fmt = (v: number, digits = 1) => (v ? v.toFixed(digits) : '–');

export const StateBadge = ({ status, reachable }: Props) => {
    const state = !reachable ? 'offline' : status?.state || 'idle';
    const label = !reachable ? 'Sin conexión' : status?.params.paused && state === 'running'
        ? 'En pausa' : STATE_LABEL[state] || state;
    return <span className={`state-badge ${state}`}>{label}</span>;
};

export const Stats = ({ status }: Props) => {
    if (!status) return null;
    const { stats, model, source } = status;
    const counts = Object.entries(stats.counts);
    const max = Math.max(1, ...counts.map(([, n]) => n));
    const position = stats.frame_index >= 0
        ? `${stats.frame_index + 1}${source?.total ? ` / ${source.total}` : ''}` : '–';

    return (
        <section className="card">
            <header className="card-header">
                <h2>Ejecución actual</h2>
            </header>
            <dl className="kv">
                <dt>Modelo</dt><dd title={model?.path}>{model?.name || '–'}</dd>
                <dt>Runtime</dt><dd>{model ? `${model.runtime} ${model.precision}` : '–'}</dd>
                <dt>Dispositivo</dt>
                <dd className={model ? (model.device.startsWith('CUDA') ? 'ok' : 'warn') : ''}>{model?.device || '–'}</dd>
                <dt>Entrada</dt>
                <dd title={status.config.input}>
                    {source ? `${source.kind} ${source.width}×${source.height} @ ${source.fps.toFixed(1)} fps` : '–'}
                </dd>
                <dt>{source?.kind === 'folder' ? 'Imagen' : 'Frame'}</dt>
                <dd>{source?.kind === 'folder' && stats.frame_name ? `${stats.frame_name} (${position})` : position}</dd>
                {model && model.input_size.length > 0 && <><dt>Red</dt><dd>{model.input_size.join('×')}</dd></>}
            </dl>

            <div className="metrics">
                <div className="metric"><span className="metric-value">{fmt(stats.infer_ms)}</span><span className="metric-label">ms inferencia</span></div>
                <div className="metric"><span className="metric-value">{fmt(stats.mean_infer_ms)}</span><span className="metric-label">ms media 30</span></div>
                <div className="metric"><span className="metric-value">{fmt(stats.model_fps)}</span><span className="metric-label">FPS modelo</span></div>
                <div className="metric"><span className="metric-value">{fmt(stats.total_fps)}</span><span className="metric-label">FPS total</span></div>
            </div>

            <div className="counts">
                <div className="counts-header">
                    <span>Detecciones</span><strong>{stats.detections}</strong>
                </div>
                {counts.map(([name, n]) => (
                    <div className="count-row" key={name}>
                        <span className="count-name">{name}</span>
                        <span className="count-bar"><span style={{ width: `${(100 * n) / max}%` }} /></span>
                        <span className="count-value">{n}</span>
                    </div>
                ))}
                {status.live && stats.dropped > 0 && (
                    <div className="hint">{stats.dropped} frames de la cámara descartados (la inferencia va más lenta)</div>
                )}
            </div>
        </section>
    );
};

export default Stats;
