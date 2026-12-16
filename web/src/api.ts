import { apiUrl } from './config/constants';

// Tipos de la API de server/app.py.

export type RunConfig = {
    model: string;
    input: string;
    ground: string;
    device: string;
    precision: string;
    reader: 'gstreamer' | 'opencv';
    fps: number;
    no_sync: boolean;
    camera_size: string;
    loop: boolean;
    no_compile: boolean;
    no_cpu_resize: boolean;
};

export type LiveParams = {
    threshold: number;
    nms: number;
    merge: string;
    show_ground: boolean;
    show_axes: boolean;
    show_vectors: boolean;
    panel: 'top' | 'left' | 'overlay' | 'none';
    panel_size: number;
    font_scale: number;
    paused: boolean;
    jpeg_quality: number;
    max_width: number;
};

export type EngineState = 'idle' | 'loading' | 'running' | 'ended' | 'error';

export type Status = {
    state: EngineState;
    message: string;
    config: RunConfig;
    params: LiveParams;
    live: boolean;
    has_ground: boolean;
    panel_modes: string[];
    model: null | {
        path: string; name: string; runtime: string; precision: string; device: string;
        classes: string[]; merge: Record<string, string>; input_size: number[];
    };
    source: null | { kind: string; width: number; height: number; fps: number; total: number | null; reader: string };
    stats: {
        frame_index: number; frame_name: string; detections: number; counts: Record<string, number>;
        infer_ms: number; mean_infer_ms: number; model_fps: number; total_fps: number; shown: number; dropped: number;
    };
    timings: Timings;
    gpu: GpuInfo[];
    viewers: number;
    started_at: number | null;
    jpeg_seq: number;
};

// Medias móviles (últimos 30 frames) de cada etapa, en ms. drawing = alguien mira el stream (si no, no se dibuja).
export type Timings = { stages: { key: string; ms: number }[]; frame_ms: number; drawing: boolean };

// Lectura de nvidia-smi (server/gpu.py), cada 2 s. throttle: motivos por los que la GPU está bajando el reloj.
export type GpuInfo = {
    index: number; name: string; temperature: number | null; sm_clock: number | null; sm_clock_max: number | null;
    utilization: number | null; power: number | null; power_limit: number | null;
    memory_used: number | null; memory_total: number | null; throttle: string[];
    temp_max_operating?: number; temp_slowdown?: number; temp_shutdown?: number;
};

export type FileEntry = { path: string; name: string; kind: string; size: number; mtime: number; root: string; images?: number };

export type Files = {
    models: FileEntry[];
    inputs: FileEntry[];
    grounds: FileEntry[];
    model_dirs: string[];
    media_dirs: string[];
    upload_dir: string;
    model_upload_dir: string;
};

export type LogEntry = { id: number; t: number; level: string; text: string };

export const DEFAULT_CONFIG: RunConfig = {
    model: '', input: '', ground: '', device: 'auto', precision: '', reader: 'gstreamer', fps: 10,
    no_sync: false, camera_size: '', loop: true, no_compile: false, no_cpu_resize: false,
};

// Ninguna petición de control tarda más (parar espera como mucho ~20 s a los hilos del motor): pasado este tiempo se
// aborta, para que un botón no se quede deshabilitado para siempre si la petición no llega a salir.
const REQUEST_TIMEOUT_MS = 45000;

async function request<T>(method: string, path: string, body?: unknown): Promise<T> {
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
    let res: Response;
    try {
        res = await fetch(apiUrl() + path, {
            method,
            cache: 'no-store',
            headers: body !== undefined ? { 'Content-Type': 'application/json' } : undefined,
            body: body !== undefined ? JSON.stringify(body) : undefined,
            signal: controller.signal,
        });
    } catch (e: any) {
        if (e?.name === 'AbortError') throw new Error(`la API no ha respondido en ${REQUEST_TIMEOUT_MS / 1000} s`);
        throw e;
    } finally {
        window.clearTimeout(timer);
    }
    let data: any = null;
    try { data = await res.json(); } catch { /* sin cuerpo JSON */ }
    if (!res.ok) throw new Error((data && data.error) || `${res.status} ${res.statusText}`);
    return data as T;
}

export const api = {
    status: () => request<Status>('GET', '/status'),
    files: () => request<Files>('GET', '/files'),
    lastRun: () => request<Partial<RunConfig> & { params?: Partial<LiveParams> }>('GET', '/last_run'),
    start: (config: RunConfig) => request<Status>('POST', '/start', config),
    stop: () => request<Status>('POST', '/stop'),
    unload: () => request<Status>('POST', '/unload'),
    params: (params: Partial<LiveParams>) => request<Status>('POST', '/params', params),
    step: () => request<Status>('POST', '/step'),
    logs: (since: number) => request<{ session: string; logs: LogEntry[] }>('GET', `/logs?since=${since}`),
    clearLogs: () => request<{ ok: boolean }>('DELETE', '/logs'),
    streamUrl: (token: number) => `${apiUrl()}/stream?t=${token}`,
    downloadUrl: (path: string) => `${apiUrl()}/download?path=${encodeURIComponent(path)}`,
    snapshotUrl: () => `${apiUrl()}/snapshot?t=${Date.now()}`,
    upload: async (file: File): Promise<{ path: string; name: string }> => {
        const form = new FormData();
        form.append('file', file);
        const res = await fetch(apiUrl() + '/upload', { method: 'POST', body: form });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(data.error || `${res.status} ${res.statusText}`);
        return data;
    },
    // Con XMLHttpRequest para tener el progreso (los modelos pesan cientos de MB). Un 409 (ya existe) llega como
    // UploadExistsError, para preguntar y repetir con overwrite.
    uploadModel: (files: File[], overwrite: boolean, onProgress: (fraction: number) => void) =>
        new Promise<{ path: string; name: string; files: string[] }>((resolve, reject) => {
            const form = new FormData();
            files.forEach(f => form.append('file', f));
            const xhr = new XMLHttpRequest();
            xhr.open('POST', `${apiUrl()}/upload_model${overwrite ? '?overwrite=1' : ''}`);
            xhr.upload.onprogress = e => { if (e.lengthComputable) onProgress(e.loaded / e.total); };
            xhr.onload = () => {
                let data: any = {};
                try { data = JSON.parse(xhr.responseText); } catch { /* sin cuerpo JSON */ }
                if (xhr.status === 200) resolve(data);
                else if (xhr.status === 409) reject(new UploadExistsError(data.error, data.exists || []));
                else reject(new Error(data.error || `${xhr.status} ${xhr.statusText}`));
            };
            xhr.onerror = () => reject(new Error('sin conexión con la API'));
            xhr.send(form);
        }),
};

export class UploadExistsError extends Error {
    constructor(message: string, public exists: string[]) {
        super(message);
    }
}
