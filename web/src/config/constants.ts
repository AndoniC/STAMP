// API del equipo que sirve la web (nginx hace de proxy de /api a stamp-api). La lista de dispositivos
// registrados (server/devices.json) se lee y escribe siempre aquí.
export const LOCAL_API_URL: string = process.env.STAMP_API_URL || '/api';

// API del dispositivo seleccionado en la barra superior. Los módulos la leen con apiUrl(): al cambiar de
// dispositivo la app vuelve a montar todo y cada módulo pide de nuevo al dispositivo nuevo.
let currentApiUrl = LOCAL_API_URL;

export function apiUrl(): string {
    return currentApiUrl;
}

// URL base de la API de un dispositivo 'ip:puerto'. Si es el mismo equipo que sirve la web se usa el proxy de
// nginx (/api), que funciona aunque el puerto de Flask no sea accesible desde fuera.
export function deviceApiUrl(address: string | null): string {
    if (!address) return LOCAL_API_URL;
    const host = address.split(':')[0];
    if (host === window.location.hostname || host === 'localhost') return LOCAL_API_URL;
    return `${window.location.protocol === 'https:' ? 'https' : 'http'}://${address}/api`;
}

export function setDeviceAddress(address: string | null) {
    currentApiUrl = deviceApiUrl(address);
}

export const STATUS_POLL_MS = 1000;
