import { useState, useEffect, useCallback, useRef } from 'react';
import { FiEdit2, FiTrash2 } from 'react-icons/fi';
import { LOCAL_API_URL, deviceApiUrl } from '../config/constants';

// Selector de dispositivo de la barra superior.
// - La lista sale de server/devices.json del equipo que sirve la web (GET/POST /api/devices).
// - Verde: el dispositivo responde a /api/health; rojo: no responde.
// - Al elegir uno se llama a onSelect(address) y la app vuelve a cargar todo desde el.

export type Device = { name: string; address: string };

const ADDRESS_RE = /^[A-Za-z0-9.-]+:\d{1,5}$/;
const STATUS_POLL_MS = 5000;
const STATUS_TIMEOUT_MS = 2500;

async function isOnline(address: string): Promise<boolean> {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), STATUS_TIMEOUT_MS);
    try {
        const res = await fetch(deviceApiUrl(address) + '/health', { signal: ctrl.signal, cache: 'no-store' });
        return res.ok;
    } catch {
        return false;
    } finally {
        clearTimeout(timer);
    }
}

type Props = {
    current: string | null;
    onSelect: (address: string) => void;
};

function addressFormatError(address: string): string {
    const port = Number(address.split(':')[1]);
    return ADDRESS_RE.test(address) && port > 0 && port < 65536 ? '' : 'Formato ip:puerto, p. ej. 192.168.1.50:5060';
}

export const DeviceSelector = ({ current, onSelect }: Props) => {
    const [devices, setDevices] = useState<Device[]>([]);
    const [online, setOnline] = useState<Record<string, boolean>>({});
    const [open, setOpen] = useState(false);
    const [newAddress, setNewAddress] = useState('');
    const [addressError, setAddressError] = useState('');
    const [listError, setListError] = useState('');
    const [askName, setAskName] = useState(false);
    const [newName, setNewName] = useState('');
    const [saving, setSaving] = useState(false);
    const [toDelete, setToDelete] = useState<Device | null>(null);
    const [toEdit, setToEdit] = useState<Device | null>(null);
    const [editName, setEditName] = useState('');
    const [editAddress, setEditAddress] = useState('');
    const [editError, setEditError] = useState('');
    const editNameRef = useRef<HTMLInputElement>(null);
    const rootRef = useRef<HTMLDivElement>(null);
    const nameInputRef = useRef<HTMLInputElement>(null);

    const loadDevices = useCallback(async () => {
        try {
            const res = await fetch(LOCAL_API_URL + '/devices', { cache: 'no-store' });
            const data = await res.json();
            if (!res.ok) throw new Error(data.error || res.statusText);
            setDevices(data.devices || []);
            setListError('');
        } catch (e: any) {
            setListError(`No se pudo cargar la lista de dispositivos (${e.message || e})`);
        }
    }, []);

    useEffect(() => { loadDevices(); }, [loadDevices]);

    // Estado de cada dispositivo (y del actual aunque no este registrado)
    useEffect(() => {
        let cancelled = false;
        const addresses = devices.map(d => d.address);
        if (current && addresses.indexOf(current) < 0) addresses.push(current);
        const check = async () => {
            const flags = await Promise.all(addresses.map(isOnline));
            const result: Record<string, boolean> = {};
            addresses.forEach((a, i) => { result[a] = flags[i]; });
            if (!cancelled) setOnline(result);
        };
        check();
        const id = setInterval(check, STATUS_POLL_MS);
        return () => { cancelled = true; clearInterval(id); };
    }, [devices, current]);

    // Cerrar el desplegable al pulsar fuera (salvo con la ventana del nombre abierta)
    useEffect(() => {
        if (!open) return;
        const handler = (e: MouseEvent) => {
            if (!askName && !toDelete && !toEdit && rootRef.current && !rootRef.current.contains(e.target as Node)) setOpen(false);
        };
        document.addEventListener('mousedown', handler);
        return () => document.removeEventListener('mousedown', handler);
    }, [open, askName, toDelete, toEdit]);

    useEffect(() => {
        if (toEdit) editNameRef.current?.focus();
    }, [toEdit]);

    useEffect(() => {
        if (askName) nameInputRef.current?.focus();
    }, [askName]);

    const validAddress = () => {
        const a = newAddress.trim();
        const port = Number(a.split(':')[1]);
        if (!ADDRESS_RE.test(a) || !(port > 0 && port < 65536)) {
            setAddressError('Formato ip:puerto, p. ej. 192.168.1.50:5060');
            return null;
        }
        setAddressError('');
        return a;
    };

    const select = (address: string) => {
        setOpen(false);
        if (address !== current) onSelect(address);
    };

    const connectNew = () => {
        const a = validAddress();
        if (a) { select(a); setNewAddress(''); }
    };

    const startRegister = () => {
        if (!validAddress()) return;
        const known = devices.find(d => d.address === newAddress.trim());
        setNewName(known ? known.name : '');
        setAskName(true);
    };

    const cancelRegister = () => { setAskName(false); setNewName(''); };

    const confirmRegister = async () => {
        const name = newName.trim();
        if (!name) return;
        setSaving(true);
        try {
            const res = await fetch(LOCAL_API_URL + '/devices', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ name, address: newAddress.trim() }),
            });
            const data = await res.json();
            if (!res.ok) throw new Error(data.error || res.statusText);
            setDevices(data.devices || []);
            setNewAddress('');
            setAskName(false);
            setNewName('');
        } catch (e: any) {
            setAddressError(`No se pudo registrar: ${e.message || e}`);
            setAskName(false);
        } finally {
            setSaving(false);
        }
    };

    const startEdit = (d: Device) => {
        setToEdit(d);
        setEditName(d.name);
        setEditAddress(d.address);
        setEditError('');
    };

    const cancelEdit = () => { setToEdit(null); setEditError(''); };

    const confirmEdit = async () => {
        if (!toEdit) return;
        const name = editName.trim();
        const address = editAddress.trim();
        if (!name) { setEditError('Falta el nombre'); return; }
        const err = addressFormatError(address);
        if (err) { setEditError(err); return; }
        if (address !== toEdit.address && devices.some(d => d.address === address)) {
            setEditError(`${address} ya está registrado`);
            return;
        }
        setSaving(true);
        try {
            const res = await fetch(LOCAL_API_URL + '/devices', {
                method: 'PUT',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ old_address: toEdit.address, name, address }),
            });
            const data = await res.json();
            if (!res.ok) throw new Error(data.error || res.statusText);
            setDevices(data.devices || []);
            setListError('');
            // Si se cambia la direccion del dispositivo en uso, la web pasa a la nueva
            if (toEdit.address === current && address !== current) onSelect(address);
            setToEdit(null);
        } catch (e: any) {
            setEditError(`No se pudo guardar: ${e.message || e}`);
        } finally {
            setSaving(false);
        }
    };

    const confirmDelete = async () => {
        if (!toDelete) return;
        setSaving(true);
        try {
            const res = await fetch(LOCAL_API_URL + '/devices?address=' + encodeURIComponent(toDelete.address), {
                method: 'DELETE',
            });
            const data = await res.json();
            if (!res.ok) throw new Error(data.error || res.statusText);
            setDevices(data.devices || []);
            setListError('');
        } catch (e: any) {
            setListError(`No se pudo borrar: ${e.message || e}`);
        } finally {
            setSaving(false);
            setToDelete(null);
        }
    };

    const currentDevice = devices.find(d => d.address === current);
    const status = (a: string | null) => a == null ? 'unknown' : online[a] === undefined ? 'unknown' : online[a] ? 'online' : 'offline';
    const currentLabel = current ? (currentDevice ? currentDevice.name : current) : 'Este equipo';

    return (
        <div className="device-selector" ref={rootRef}>
            <button
                type="button"
                className="device-current"
                onClick={() => setOpen(o => !o)}
                aria-haspopup="listbox"
                aria-expanded={open}
                title={current || 'API de este equipo (/api)'}
            >
                <span className={`device-dot ${current ? status(current) : 'online'}`} aria-hidden="true" />
                <span className="device-current-name">{currentLabel}</span>
                <span className="device-caret" aria-hidden="true">▾</span>
            </button>

            {open && (
                <div className="device-menu">
                    <div className="device-menu-title">Dispositivos registrados</div>
                    {listError && <div className="device-error">{listError}</div>}
                    {!listError && devices.length === 0 && <div className="device-empty">No hay dispositivos registrados</div>}
                    <ul className="device-list" role="listbox">
                        {devices.map(d => {
                            const st = status(d.address);
                            return (
                                <li key={d.address} className="device-row">
                                    <button
                                        type="button"
                                        role="option"
                                        aria-selected={d.address === current}
                                        className={`device-item ${d.address === current ? 'selected' : ''}`}
                                        onClick={() => select(d.address)}
                                    >
                                        <span className={`device-dot ${st}`} aria-hidden="true" />
                                        <span className="device-item-text">
                                            <span className="device-item-name">{d.name}</span>
                                            <span className="device-item-address">{d.address}</span>
                                        </span>
                                        <span className="device-item-status">
                                            {st === 'online' ? 'Activo' : st === 'offline' ? 'Desconectado' : '…'}
                                        </span>
                                    </button>
                                    <button
                                        type="button"
                                        className="device-icon-btn device-edit"
                                        onClick={() => startEdit(d)}
                                        title={`Editar nombre o dirección de ${d.name}`}
                                        aria-label={`Editar ${d.name}`}
                                    >
                                        <FiEdit2 aria-hidden="true" />
                                    </button>
                                    <button
                                        type="button"
                                        className="device-icon-btn device-delete"
                                        onClick={() => setToDelete(d)}
                                        title={`Borrar ${d.name} de la lista`}
                                        aria-label={`Borrar ${d.name}`}
                                    >
                                        <FiTrash2 aria-hidden="true" />
                                    </button>
                                </li>
                            );
                        })}
                    </ul>

                    <div className="device-add">
                        <input
                            type="text"
                            placeholder="ip:puerto"
                            value={newAddress}
                            onChange={e => { setNewAddress(e.target.value); setAddressError(''); }}
                            onKeyDown={e => { if (e.key === 'Enter') connectNew(); }}
                            aria-label="Dirección del dispositivo (ip:puerto)"
                        />
                        <button type="button" className="device-btn" onClick={connectNew} title="Conectar sin registrar">
                            Conectar
                        </button>
                        <button type="button" className="device-btn primary" onClick={startRegister}>
                            Registrar
                        </button>
                    </div>
                    {addressError && <div className="device-error">{addressError}</div>}
                </div>
            )}

            {toEdit && (
                <div className="device-modal-backdrop" role="presentation">
                    <div className="device-modal" role="dialog" aria-modal="true" aria-labelledby="device-edit-title">
                        <h3 id="device-edit-title">Editar dispositivo</h3>
                        <label className="device-field">
                            <span>Nombre</span>
                            <input
                                ref={editNameRef}
                                type="text"
                                value={editName}
                                onChange={e => { setEditName(e.target.value); setEditError(''); }}
                                onKeyDown={e => {
                                    if (e.key === 'Enter') confirmEdit();
                                    if (e.key === 'Escape') cancelEdit();
                                }}
                            />
                        </label>
                        <label className="device-field">
                            <span>Dirección (ip:puerto)</span>
                            <input
                                type="text"
                                value={editAddress}
                                onChange={e => { setEditAddress(e.target.value); setEditError(''); }}
                                onKeyDown={e => {
                                    if (e.key === 'Enter') confirmEdit();
                                    if (e.key === 'Escape') cancelEdit();
                                }}
                            />
                        </label>
                        {editError && <div className="device-error">{editError}</div>}
                        <div className="device-modal-actions">
                            <button type="button" className="device-btn" onClick={cancelEdit} disabled={saving}>
                                Cancel
                            </button>
                            <button type="button" className="device-btn primary" onClick={confirmEdit}
                                    disabled={saving || !editName.trim() || !editAddress.trim()}>
                                OK
                            </button>
                        </div>
                    </div>
                </div>
            )}

            {toDelete && (
                <div className="device-modal-backdrop" role="presentation">
                    <div className="device-modal" role="dialog" aria-modal="true" aria-labelledby="device-delete-title">
                        <h3 id="device-delete-title">Borrar dispositivo</h3>
                        <p>
                            ¿Quitar <strong>{toDelete.name}</strong> ({toDelete.address}) de la lista?
                            El dispositivo no se toca; solo deja de aparecer aquí.
                        </p>
                        <div className="device-modal-actions">
                            <button type="button" className="device-btn" onClick={() => setToDelete(null)} disabled={saving}>
                                Cancel
                            </button>
                            <button type="button" className="device-btn danger" onClick={confirmDelete} disabled={saving}>
                                Borrar
                            </button>
                        </div>
                    </div>
                </div>
            )}

            {askName && (
                <div className="device-modal-backdrop" role="presentation">
                    <div className="device-modal" role="dialog" aria-modal="true" aria-labelledby="device-modal-title">
                        <h3 id="device-modal-title">Registrar dispositivo</h3>
                        <p>Nombre para <strong>{newAddress.trim()}</strong>:</p>
                        <input
                            ref={nameInputRef}
                            type="text"
                            value={newName}
                            onChange={e => setNewName(e.target.value)}
                            onKeyDown={e => {
                                if (e.key === 'Enter') confirmRegister();
                                if (e.key === 'Escape') cancelRegister();
                            }}
                            placeholder="p. ej. Odiseo (GPU)"
                        />
                        <div className="device-modal-actions">
                            <button type="button" className="device-btn" onClick={cancelRegister} disabled={saving}>
                                Cancel
                            </button>
                            <button type="button" className="device-btn primary" onClick={confirmRegister}
                                    disabled={saving || !newName.trim()}>
                                OK
                            </button>
                        </div>
                    </div>
                </div>
            )}
        </div>
    );
};

export default DeviceSelector;
