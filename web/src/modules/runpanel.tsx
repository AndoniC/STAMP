import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import toast from 'react-hot-toast';
import { FiPlay, FiSquare, FiUpload, FiDownload, FiRefreshCw, FiCpu } from 'react-icons/fi';
import { api, DEFAULT_CONFIG, FileEntry, Files, RunConfig, Status, UploadExistsError } from '../api';

// Configuración de la ejecución: lo que necesita reiniciar el motor (modelo, entrada, suelo, dispositivo...).
// Equivale a los argumentos de online_poly.py. El modelo se mantiene cargado si solo cambia la entrada.

type Props = { status: Status | null; onChange: () => void };

const KIND_LABEL: Record<string, string> = { video: 'Vídeos', folder: 'Carpetas de imágenes', image: 'Imágenes' };

function shortPath(entry: FileEntry): string {
    const root = entry.root.endsWith('/') ? entry.root : entry.root + '/';
    return entry.path.startsWith(root) ? entry.path.slice(root.length) : entry.path;
}

// Descarga del fichero seleccionado (GET /api/download): un enlace normal, así el navegador muestra su progreso.
// Solo se puede descargar lo que está en las carpetas que lista la API, así que con una ruta escrita a mano que no
// esté en la lista el botón queda desactivado.
const DownloadButton = ({ path, known, title }: { path: string; known: boolean; title: string }) =>
    path && known ? (
        <a className="icon-btn" href={api.downloadUrl(path)} download title={title}>
            <FiDownload aria-hidden="true" />
        </a>
    ) : (
        <button type="button" className="icon-btn" disabled title={path ? 'Solo se pueden descargar ficheros de la lista' : title}>
            <FiDownload aria-hidden="true" />
        </button>
    );

function sizeLabel(bytes: number): string {
    if (bytes > 1e9) return `${(bytes / 1e9).toFixed(1)} GB`;
    if (bytes > 1e6) return `${(bytes / 1e6).toFixed(0)} MB`;
    return `${Math.max(1, Math.round(bytes / 1e3))} kB`;
}

export const RunPanel = ({ status, onChange }: Props) => {
    const [cfg, setCfg] = useState<RunConfig>(DEFAULT_CONFIG);
    const [files, setFiles] = useState<Files | null>(null);
    const [loadingFiles, setLoadingFiles] = useState(false);
    const [manualInput, setManualInput] = useState(false);
    const [manualModel, setManualModel] = useState(false);
    const [busy, setBusy] = useState(false);
    const [uploading, setUploading] = useState(false);
    const initialised = useRef(false);
    const inputFile = useRef<HTMLInputElement>(null);
    const groundFile = useRef<HTMLInputElement>(null);
    const modelFile = useRef<HTMLInputElement>(null);

    const set = (patch: Partial<RunConfig>) => setCfg(c => ({ ...c, ...patch }));

    const loadFiles = useCallback(async () => {
        setLoadingFiles(true);
        try {
            setFiles(await api.files());
        } catch (e: any) {
            toast.error(`No se pudo leer la lista de ficheros: ${e.message}`);
        } finally {
            setLoadingFiles(false);
        }
    }, []);

    useEffect(() => { loadFiles(); }, [loadFiles]);

    // Valores iniciales: la ejecución en curso si la hay; si no, la última lanzada (server/last_run.json).
    useEffect(() => {
        if (initialised.current || !status) return;
        initialised.current = true;
        if (status.config.model) {
            setCfg({ ...DEFAULT_CONFIG, ...status.config });
            return;
        }
        api.lastRun().then(last => {
            const { params, ...rest } = last || {};
            if (rest && rest.model) setCfg(c => ({ ...c, ...rest }));
        }).catch(() => { /* sin ejecución previa */ });
    }, [status]);

    // Si la ruta elegida no está en las listas (RTSP, ruta escrita a mano...), se muestra el campo de texto.
    useEffect(() => {
        if (!files) return;
        if (cfg.input && !files.inputs.some(f => f.path === cfg.input)) setManualInput(true);
        if (cfg.model && !files.models.some(f => f.path === cfg.model)) setManualModel(true);
    }, [files, cfg.input, cfg.model]);

    const inputsByKind = useMemo(() => {
        const groups: Record<string, FileEntry[]> = {};
        (files?.inputs || []).forEach(f => { (groups[f.kind] = groups[f.kind] || []).push(f); });
        return groups;
    }, [files]);

    const upload = async (file: File | undefined, target: 'input' | 'ground') => {
        if (!file) return;
        setUploading(true);
        const id = toast.loading(`Subiendo ${file.name}…`);
        try {
            const res = await api.upload(file);
            await loadFiles();
            if (target === 'input') { set({ input: res.path }); setManualInput(false); }
            else set({ ground: res.path });
            toast.success(`Subido: ${res.path}`, { id });
        } catch (e: any) {
            toast.error(`No se pudo subir ${file.name}: ${e.message}`, { id });
        } finally {
            setUploading(false);
            if (inputFile.current) inputFile.current.value = '';
            if (groundFile.current) groundFile.current.value = '';
        }
    };

    // Modelo y, opcionalmente, su .json (metadatos del engine TensorRT o de YOLOX-Poly) al directorio de modelos.
    const uploadModel = async (list: FileList | null) => {
        const chosen = Array.from(list || []);
        if (modelFile.current) modelFile.current.value = '';
        if (!chosen.length) return;
        const label = chosen.map(f => f.name).join(' + ');
        setUploading(true);
        const id = toast.loading(`Subiendo ${label}…`);
        const progress = (fraction: number) =>
            toast.loading(`Subiendo ${label}… ${Math.round(fraction * 100)} %`, { id });
        // Si ya está en la lista, se pregunta antes de enviar nada (un modelo pesa cientos de MB). El 409 del
        // servidor cubre lo que la lista no sabe (el .json, ficheros nuevos desde la última lectura).
        const dir = files?.model_upload_dir.replace(/\/$/, '');
        const known = chosen.filter(f => files?.models.some(m => m.path === `${dir}/${f.name}`)).map(f => f.name);
        if (known.length && !window.confirm(`Ya existe en ${dir}: ${known.join(', ')}\n\n¿Sustituirlo?`)) {
            setUploading(false);
            toast.dismiss(id);
            return;
        }
        try {
            let res;
            try {
                res = await api.uploadModel(chosen, known.length > 0, progress);
            } catch (e) {
                if (!(e instanceof UploadExistsError)) throw e;
                if (!window.confirm(`${e.message}\n\n¿Sustituirlo?`)) {
                    toast.dismiss(id);
                    return;
                }
                res = await api.uploadModel(chosen, true, progress);
            }
            await loadFiles();
            set({ model: res.path });
            setManualModel(false);
            toast.success(`Modelo subido: ${res.path}`, { id });
        } catch (e: any) {
            toast.error(`No se pudo subir ${label}: ${e.message}`, { id });
        } finally {
            setUploading(false);
        }
    };

    const start = async () => {
        if (!cfg.model || !cfg.input) { toast.error('Falta el modelo o la entrada'); return; }
        setBusy(true);
        try {
            await api.start({ ...cfg, fps: Number(cfg.fps) || 10 });
            onChange();
        } catch (e: any) {
            toast.error(`No se pudo iniciar: ${e.message}`);
        } finally {
            setBusy(false);
        }
    };

    const stop = async (unload = false) => {
        setBusy(true);
        try {
            await (unload ? api.unload() : api.stop());
            onChange();
        } catch (e: any) {
            toast.error(e.message);
        } finally {
            setBusy(false);
        }
    };

    const active = status && (status.state === 'running' || status.state === 'loading' || status.state === 'ended');
    const isCamera = /^\d+$/.test(cfg.input.trim());

    return (
        <section className="card">
            <header className="card-header">
                <h2>Ejecución</h2>
                <button type="button" className="icon-btn" onClick={loadFiles} disabled={loadingFiles}
                        title="Volver a leer modelos, entradas y suelos">
                    <FiRefreshCw className={loadingFiles ? 'spin' : ''} aria-hidden="true" />
                </button>
            </header>

            <div className="field">
                <div className="field-label">
                    <label htmlFor="run-model">Modelo</label>
                    <button type="button" className="link-btn" onClick={() => setManualModel(m => !m)}>
                        {manualModel ? 'elegir de la lista' : 'escribir ruta'}
                    </button>
                </div>
                <div className="row">
                    {manualModel ? (
                        <input id="run-model" type="text" value={cfg.model} placeholder="/hostmodels/stamp/modelo.trt"
                               onChange={e => set({ model: e.target.value })} />
                    ) : (
                        <select id="run-model" value={cfg.model} onChange={e => set({ model: e.target.value })}>
                            <option value="">— elige un modelo —</option>
                            {(files?.models || []).map(f => (
                                <option key={f.path} value={f.path}>{shortPath(f)} ({sizeLabel(f.size)})</option>
                            ))}
                        </select>
                    )}
                    <button type="button" className="icon-btn" disabled={uploading}
                            title={`Subir un modelo (.pth .pt .onnx .trt .engine; con su .json si lo tiene) a ${files?.model_upload_dir || 'la carpeta de modelos'}`}
                            onClick={() => modelFile.current?.click()}>
                        <FiUpload aria-hidden="true" />
                    </button>
                    <input ref={modelFile} type="file" hidden multiple accept=".pth,.pt,.onnx,.trt,.engine,.json"
                           onChange={e => uploadModel(e.target.files)} />
                    <DownloadButton path={cfg.model} known={!!files?.models.some(f => f.path === cfg.model)}
                                    title="Descargar el modelo seleccionado (un .trt o un ONNX de YOLOX va en un .zip con sus .json)" />
                </div>
                {files && files.models.length === 0 && !manualModel && (
                    <div className="hint">No hay modelos en {files.model_dirs.join(', ')}</div>
                )}
            </div>

            <div className="field">
                <div className="field-label">
                    <label htmlFor="run-input">Entrada</label>
                    <button type="button" className="link-btn" onClick={() => setManualInput(m => !m)}>
                        {manualInput ? 'elegir de la lista' : 'RTSP / ruta / cámara'}
                    </button>
                </div>
                <div className="row">
                    {manualInput ? (
                        <input id="run-input" type="text" value={cfg.input}
                               placeholder="rtsp://usuario:clave@ip/stream, /media/video.mp4, carpeta/ o 0"
                               onChange={e => set({ input: e.target.value })} />
                    ) : (
                        <select id="run-input" value={cfg.input} onChange={e => set({ input: e.target.value })}>
                            <option value="">— elige vídeo, carpeta o imagen —</option>
                            {Object.keys(KIND_LABEL).filter(k => inputsByKind[k]).map(kind => (
                                <optgroup key={kind} label={KIND_LABEL[kind]}>
                                    {inputsByKind[kind].map(f => (
                                        <option key={f.path} value={f.path}>
                                            {shortPath(f)}{f.kind === 'folder' ? ` (${f.images} imágenes)` : ` (${sizeLabel(f.size)})`}
                                        </option>
                                    ))}
                                </optgroup>
                            ))}
                        </select>
                    )}
                    <button type="button" className="icon-btn" disabled={uploading}
                            title="Subir un vídeo o una imagen" onClick={() => inputFile.current?.click()}>
                        <FiUpload aria-hidden="true" />
                    </button>
                    <input ref={inputFile} type="file" hidden accept="video/*,image/*,.mkv,.ts,.h264,.h265"
                           onChange={e => upload(e.target.files?.[0], 'input')} />
                </div>
                {isCamera && (
                    <div className="hint warn">
                        Cámara local: dentro del contenedor tiene que verse /dev/video{cfg.input.trim()} (stamp-api es
                        privileged, así que basta con que la cámara esté conectada al host).
                    </div>
                )}
            </div>

            <div className="field">
                <label htmlFor="run-ground">Plano del suelo</label>
                <div className="row">
                    <select id="run-ground" value={cfg.ground} onChange={e => set({ ground: e.target.value })}>
                        <option value="">Sin suelo</option>
                        {(files?.grounds || []).map(f => (
                            <option key={f.path} value={f.path}>{shortPath(f)}</option>
                        ))}
                        {cfg.ground && files && !files.grounds.some(f => f.path === cfg.ground) && (
                            <option value={cfg.ground}>{cfg.ground}</option>
                        )}
                    </select>
                    <button type="button" className="icon-btn" disabled={uploading}
                            title="Subir un JSON de calibración del suelo" onClick={() => groundFile.current?.click()}>
                        <FiUpload aria-hidden="true" />
                    </button>
                    <input ref={groundFile} type="file" hidden accept=".json,application/json"
                           onChange={e => upload(e.target.files?.[0], 'ground')} />
                    <DownloadButton path={cfg.ground} known={!!files?.grounds.some(f => f.path === cfg.ground)}
                                    title="Descargar el JSON del suelo seleccionado" />
                </div>
            </div>

            <details className="advanced">
                <summary>Opciones avanzadas</summary>
                <div className="grid-2">
                    <div className="field">
                        <label htmlFor="run-device">Dispositivo</label>
                        <input id="run-device" type="text" list="device-options" value={cfg.device}
                               onChange={e => set({ device: e.target.value })} />
                        <datalist id="device-options">
                            <option value="auto" /><option value="cuda:0" /><option value="cuda:1" /><option value="cpu" />
                        </datalist>
                    </div>
                    <div className="field">
                        <label htmlFor="run-precision">Precisión (.pth)</label>
                        <select id="run-precision" value={cfg.precision}
                                onChange={e => set({ precision: e.target.value })}>
                            <option value="">por defecto</option>
                            <option value="fp32">fp32</option>
                            <option value="fp16">fp16</option>
                            <option value="int8">int8</option>
                        </select>
                    </div>
                    <div className="field">
                        <label htmlFor="run-reader">Lector</label>
                        <select id="run-reader" value={cfg.reader}
                                onChange={e => set({ reader: e.target.value as RunConfig['reader'] })}>
                            <option value="gstreamer">GStreamer</option>
                            <option value="opencv">OpenCV</option>
                        </select>
                    </div>
                    <div className="field">
                        <label htmlFor="run-fps" title="Ritmo de las carpetas de imágenes">FPS carpetas</label>
                        <input id="run-fps" type="number" min={0.1} step={1} value={cfg.fps}
                               onChange={e => set({ fps: e.target.value as any })} />
                    </div>
                    <div className="field">
                        <label htmlFor="run-camsize">Tamaño cámara</label>
                        <input id="run-camsize" type="text" placeholder="1280x720" value={cfg.camera_size}
                               disabled={!isCamera} onChange={e => set({ camera_size: e.target.value })} />
                    </div>
                </div>
                <label className="check">
                    <input type="checkbox" checked={cfg.loop} onChange={e => set({ loop: e.target.checked })} />
                    Repetir al terminar (vídeos y carpetas)
                </label>
                <label className="check">
                    <input type="checkbox" checked={cfg.no_sync} onChange={e => set({ no_sync: e.target.checked })} />
                    Lo más rápido posible (sin respetar los fps del fichero)
                </label>
                <label className="check">
                    <input type="checkbox" checked={cfg.no_compile} onChange={e => set({ no_compile: e.target.checked })} />
                    PyTorch: sin trazado TorchScript
                </label>
                <label className="check">
                    <input type="checkbox" checked={cfg.no_cpu_resize}
                           onChange={e => set({ no_cpu_resize: e.target.checked })} />
                    RF-DETR ONNX: preproceso original de rfdetr
                </label>
            </details>

            <div className="actions">
                <button type="button" className="btn primary" onClick={start} disabled={busy || !cfg.model || !cfg.input}>
                    <FiPlay aria-hidden="true" /> {active ? 'Reiniciar con esta configuración' : 'Iniciar'}
                </button>
                <button type="button" className="btn" onClick={() => stop(false)} disabled={busy || !active}>
                    <FiSquare aria-hidden="true" /> Detener
                </button>
                <button type="button" className="btn ghost" onClick={() => stop(true)} disabled={busy || !status?.model}
                        title="Detener y liberar la memoria de la GPU">
                    <FiCpu aria-hidden="true" /> Liberar modelo
                </button>
            </div>
        </section>
    );
};

export default RunPanel;
