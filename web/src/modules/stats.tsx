import { GpuInfo, Status } from '../api';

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

const THROTTLE_LABEL: Record<string, string> = {
    sw_thermal: 'temperatura (driver)',
    hw_thermal: 'temperatura (hardware)',
    sw_power_cap: 'límite de consumo',
    hw_slowdown: 'freno de hardware',
    hw_power_brake: 'freno de alimentación',
};

// La GPU del modelo si corre en CUDA ("CUDA:N (...)"); si no, la primera.
function pickGpu(status: Status): GpuInfo | undefined {
    const match = /^CUDA:(\d+)/.exec(status.model?.device || '');
    const index = match ? Number(match[1]) : 0;
    return status.gpu?.find(g => g.index === index) ?? status.gpu?.[0];
}

const Gpu = ({ gpu }: { gpu: GpuInfo }) => {
    const temp = gpu.temperature;
    const limit = gpu.temp_max_operating;
    // Rojo si frena por temperatura o está en su máximo de trabajo; ámbar a menos de 10 °C de él.
    const hot = gpu.throttle.some(t => t.endsWith('thermal')) || (temp != null && limit != null && temp >= limit);
    const warm = !hot && temp != null && limit != null && temp >= limit - 10;
    const clockPct = gpu.sm_clock && gpu.sm_clock_max ? Math.round((100 * gpu.sm_clock) / gpu.sm_clock_max) : null;
    return (
        <div className="gpu">
            <div className="counts-header"><span>GPU {gpu.index} · {gpu.name}</span></div>
            <dl className="kv">
                <dt>Temperatura</dt>
                <dd className={hot ? 'bad' : warm ? 'warn' : 'ok'}
                    title={[limit && `máx. de trabajo ${limit} °C`, gpu.temp_slowdown && `freno hardware ${gpu.temp_slowdown} °C`,
                            gpu.temp_shutdown && `apagado ${gpu.temp_shutdown} °C`].filter(Boolean).join(' · ')}>
                    {temp != null ? `${temp} °C` : '–'}{limit ? ` / ${limit} °C` : ''}
                </dd>
                <dt>Reloj</dt>
                <dd className={clockPct != null && clockPct < 60 && gpu.throttle.length ? 'warn' : ''}>
                    {gpu.sm_clock != null ? `${gpu.sm_clock} / ${gpu.sm_clock_max} MHz` : '–'}
                    {clockPct != null ? ` (${clockPct} %)` : ''}
                </dd>
                <dt>Uso</dt><dd>{gpu.utilization != null ? `${gpu.utilization} %` : '–'}</dd>
                <dt>Consumo</dt>
                <dd>{gpu.power != null ? `${gpu.power.toFixed(0)} / ${gpu.power_limit?.toFixed(0)} W` : '–'}</dd>
                <dt>Memoria</dt>
                <dd>{gpu.memory_used != null ? `${(gpu.memory_used / 1024).toFixed(1)} / ${((gpu.memory_total || 0) / 1024).toFixed(1)} GB` : '–'}</dd>
                <dt>Frenando</dt>
                <dd className={gpu.throttle.length ? 'bad' : 'ok'}
                    title="Motivos por los que la GPU está bajando su reloj (nvidia-smi: clocks_throttle_reasons)">
                    {gpu.throttle.length ? `sí: ${gpu.throttle.map(t => THROTTLE_LABEL[t] || t).join(', ')}` : 'no'}
                </dd>
            </dl>
        </div>
    );
};

export const Stats = ({ status }: Props) => {
    if (!status) return null;
    const { stats, model, source } = status;
    const gpu = pickGpu(status);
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

            {gpu && <Gpu gpu={gpu} />}
        </section>
    );
};

export default Stats;
