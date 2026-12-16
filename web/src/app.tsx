import './scss/app.scss';
import { useCallback, useEffect, useState } from 'react';
import { Toaster } from 'react-hot-toast';
import { api, Status } from './api';
import { setDeviceAddress, STATUS_POLL_MS } from './config/constants';
import DeviceSelector from './modules/devices';
import Viewer from './modules/viewer';
import RunPanel from './modules/runpanel';
import LivePanel from './modules/livepanel';
import Stats, { StateBadge } from './modules/stats';
import Logs from './modules/logs';
import TimingBar from './modules/timings';

const DEVICE_STORAGE_KEY = 'stamp.device';

function loadStoredDevice(): string | null {
    try { return localStorage.getItem(DEVICE_STORAGE_KEY); } catch { return null; }
}

// Teclas como en online_poly.py: S suelo, Espacio pausa, N siguiente, P panel (Ctrl+P es imprimir en el
// navegador), F pantalla completa (F1 es la ayuda del navegador).
const KEYS: Record<string, string> = { s: 'ground', c: 'axes', v: 'vectors', ' ': 'pause', n: 'step', p: 'panel' };

// Panel de un dispositivo: se vuelve a montar entero (key) al cambiar de dispositivo.
const DeviceView = () => {
    const [status, setStatus] = useState<Status | null>(null);
    const [reachable, setReachable] = useState(true);

    const refresh = useCallback(async () => {
        try {
            setStatus(await api.status());
            setReachable(true);
        } catch {
            setReachable(false);
        }
    }, []);

    useEffect(() => {
        refresh();
        const id = setInterval(refresh, STATUS_POLL_MS);
        return () => clearInterval(id);
    }, [refresh]);

    useEffect(() => {
        const handler = (e: KeyboardEvent) => {
            const target = e.target as HTMLElement;
            if (e.ctrlKey || e.metaKey || e.altKey) return;
            if (target.closest('input, select, textarea, [contenteditable="true"]')) return;
            const key = e.key.toLowerCase();
            if (key === 'f') {
                window.dispatchEvent(new Event('stamp:fullscreen'));
                return;
            }
            if (KEYS[key]) {
                e.preventDefault();
                window.dispatchEvent(new CustomEvent('stamp:key', { detail: KEYS[key] }));
            }
        };
        window.addEventListener('keydown', handler);
        return () => window.removeEventListener('keydown', handler);
    }, []);

    return (
        <main className="layout">
            <div className="main-column">
                <div className="status-line">
                    <StateBadge status={status} reachable={reachable} />
                    {/* El mensaje solo aporta algo al cargar o con error (si no, repite la etiqueta de estado) */}
                    <span className="status-message" title={status?.message}>
                        {reachable && (status?.state === 'loading' || status?.state === 'error') ? status.message : ''}
                    </span>
                    <span className="keys-help">S suelo · C coordenadas · V vectores · Espacio pausa · N siguiente · P panel · F pantalla completa · Ctrl+rueda zoom</span>
                </div>
                <Logs />
                <Viewer status={status} reachable={reachable} />
                <TimingBar status={status} />
            </div>
            <aside className="side-column">
                <RunPanel status={status} onChange={refresh} />
                <LivePanel status={status} onStatus={setStatus} />
                <Stats status={status} reachable={reachable} />
            </aside>
        </main>
    );
};

export const App = () => {
    // Dispositivo cuya API usa la web ('ip:puerto'; null = el equipo que sirve la web).
    const [device, setDevice] = useState<string | null>(() => {
        const stored = loadStoredDevice();
        setDeviceAddress(stored);
        return stored;
    });

    const handleDeviceChange = (address: string) => {
        setDeviceAddress(address);
        try { localStorage.setItem(DEVICE_STORAGE_KEY, address); } catch { /* sin almacenamiento */ }
        setDevice(address);
    };

    return (
        <div className="screen">
            <header className="app-header">
                <div className="brand">
                    <span className="brand-name">STAMP</span>
                    <span className="brand-sub">RF-DETR Poly · proyección en el suelo</span>
                </div>
                <DeviceSelector current={device} onSelect={handleDeviceChange} />
            </header>
            <Toaster toastOptions={{
                style: { maxWidth: 'min(640px, calc(100vw - 32px))', overflowWrap: 'anywhere' },
                error: { duration: 8000 },
            }} />
            <DeviceView key={device || 'local'} />
        </div>
    );
};

export default App;
