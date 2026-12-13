// GuardAI EPI — Copyright (C) 2026 Gabriel Telles e colaboradores
// SPDX-License-Identifier: AGPL-3.0-or-later
// GuardAI EPI — dashboard client.
//
// CHANGED (vigilância -> EPI): o painel lia data.weapon_detected e
// data.weapon_confidence de /api/status. Esses campos não existem mais.
// O alerta de EPI nasce da AUSÊNCIA de uma detecção, e ausência não tem
// score, então no lugar da confiança vêm violation_count (quantas pessoas
// estão fora de conformidade) e missing_items (quais itens faltam).
//
// Talks to the FastAPI backend (same origin, see backend/main.py):
//   GET  /api/health
//   GET  /api/status
//   GET  /api/incidents
//   WS   /ws/detections
//
// The WebSocket is the primary source of live detection updates; polling
// /api/status is only a fallback used while the socket is disconnected.

(function () {
    'use strict';

    const WS_RECONNECT_MIN_MS = 2000;
    const WS_RECONNECT_MAX_MS = 15000;
    const STATUS_POLL_MS = 5000;
    const INCIDENTS_POLL_MS = 8000;

    const RISK_LABELS = { low: 'Baixo', medium: 'Médio', critical: 'Crítico' };

    const el = (id) => document.getElementById(id);

    const els = {
        sidebarStatus: el('sidebar-status'),
        sidebarPulse: el('sidebar-pulse'),
        sidebarStatusText: el('sidebar-status-text'),
        statCameraStatus: el('stat-camera-status'),
        statPersonCount: el('stat-person-count'),
        statRiskLevel: el('stat-risk-level'),
        statPpe: el('stat-ppe'),
        cardPpe: el('card-ppe'),
        cardRisk: el('card-risk'),
        streamFps: el('stream-fps'),
        cameraStatusText: el('camera-status-text'),
        primaryLiveBadge: el('primary-live-badge'),
        alertsSidebarList: el('alerts-sidebar-list'),
        alertsFullList: el('alerts-full-list'),
        incidentList: el('incident-list'),
        incidentsStatCritical: el('incidents-stat-critical'),
        incidentsStatOpen: el('incidents-stat-open'),
        incidentsStatTotal: el('incidents-stat-total'),
        statRequired: el('stat-required'),
    };

    let ws = null;
    let wsConnected = false;
    let wsReconnectDelay = WS_RECONNECT_MIN_MS;

    // ------------------------------------------------------------------
    // Clock (unchanged from the original inline script)
    // ------------------------------------------------------------------

    function updateClock() {
        const clockEl = el('clock');
        if (clockEl) clockEl.textContent = new Date().toLocaleTimeString('pt-BR');
    }

    // ------------------------------------------------------------------
    // Sidebar navigation (unchanged from the original inline script)
    // ------------------------------------------------------------------

    function initNavigation() {
        const viewMeta = {
            dashboard: { eyebrow: 'Painel de controle', title: 'Bem-vindo de volta, Admin' },
            cameras: { eyebrow: 'Monitoramento', title: 'Câmeras' },
            clientes: { eyebrow: 'Gestão', title: 'Clientes' },
            incidentes: { eyebrow: 'Segurança', title: 'Incidentes' },
            alertas: { eyebrow: 'Tempo real', title: 'Alertas' },
            relatorios: { eyebrow: 'Análise', title: 'Relatórios' },
            configuracoes: { eyebrow: 'Conta', title: 'Configurações' },
        };

        const navLinks = document.querySelectorAll('#nav a[data-view]');
        const views = document.querySelectorAll('.view');
        const titleEl = el('view-title');
        const eyebrowEl = el('view-eyebrow');

        navLinks.forEach((link) => {
            link.addEventListener('click', () => {
                const target = link.dataset.view;

                navLinks.forEach((l) => l.classList.remove('active'));
                link.classList.add('active');

                views.forEach((v) => v.classList.remove('active'));
                const targetView = el('view-' + target);
                if (targetView) targetView.classList.add('active');

                const meta = viewMeta[target];
                if (meta) {
                    eyebrowEl.textContent = meta.eyebrow;
                    titleEl.textContent = meta.title;
                }
            });
        });
    }

    // ------------------------------------------------------------------
    // Live detection state -> DOM
    // ------------------------------------------------------------------

    function setBackendOffline() {
        wsConnected = false;
        if (els.sidebarStatus) els.sidebarStatus.classList.add('offline');
        if (els.sidebarPulse) els.sidebarPulse.style.background = 'var(--text-muted)';
        if (els.sidebarStatusText) {
            els.sidebarStatusText.textContent = 'Backend indisponível — tentando reconectar...';
        }
        if (els.statCameraStatus) els.statCameraStatus.textContent = 'Offline';
        if (els.cameraStatusText) els.cameraStatusText.textContent = 'OFFLINE';
        if (els.primaryLiveBadge) {
            els.primaryLiveBadge.classList.add('offline');
            els.primaryLiveBadge.classList.remove('critical');
        }
    }

    function applyStatus(data) {
        if (els.sidebarStatus) els.sidebarStatus.classList.remove('offline');

        if (els.statPersonCount) els.statPersonCount.textContent = data.person_count ?? 0;

        const risk = data.risk_level || 'low';
        if (els.statRiskLevel) els.statRiskLevel.textContent = RISK_LABELS[risk] || risk;
        if (els.cardRisk) els.cardRisk.classList.toggle('danger', risk === 'critical');

        // O card mostra a contagem de pessoas fora de conformidade e, quando
        // há alguma, os itens que faltam — que é o que a equipe de campo
        // precisa saber. Não há percentual: ver o comentário no topo.
        if (els.statPpe) {
            const missing = (data.missing_items || []).join(', ');
            els.statPpe.textContent = data.ppe_violation
                ? `${data.violation_count || 0} sem ${missing || 'EPI'}`
                : 'Conforme';
        }
        if (els.cardPpe) els.cardPpe.classList.toggle('danger', !!data.ppe_violation);

        if (els.statRequired) {
            els.statRequired.textContent = (data.required_ppe || []).join(', ') || '--';
        }

        if (els.streamFps) els.streamFps.textContent = `${(data.fps || 0).toFixed(1)} FPS`;

        if (els.statCameraStatus) {
            els.statCameraStatus.textContent = data.camera_connected ? 'Online' : 'Offline';
        }
        if (els.cameraStatusText) {
            els.cameraStatusText.textContent = data.camera_connected ? 'LIVE' : 'OFFLINE';
        }
        if (els.primaryLiveBadge) {
            els.primaryLiveBadge.classList.toggle('offline', !data.camera_connected);
            els.primaryLiveBadge.classList.toggle('critical', !!data.ppe_violation);
        }

        if (els.sidebarStatusText && els.sidebarPulse) {
            if (!data.camera_connected) {
                els.sidebarStatusText.textContent = 'Câmera desconectada';
                els.sidebarPulse.style.background = 'var(--text-muted)';
            } else if (data.ppe_violation) {
                els.sidebarStatusText.textContent = data.alert_message || 'Alerta crítico';
                els.sidebarPulse.style.background = 'var(--danger)';
            } else if (risk === 'medium') {
                els.sidebarStatusText.textContent = data.alert_message || 'Risco médio detectado';
                els.sidebarPulse.style.background = 'var(--medium)';
            } else {
                els.sidebarStatusText.textContent = 'Sistema operando normalmente';
                els.sidebarPulse.style.background = 'var(--ok)';
            }
        }
    }

    async function fetchStatus() {
        try {
            const res = await fetch('/api/status');
            if (!res.ok) throw new Error('bad response');
            applyStatus(await res.json());
        } catch (err) {
            setBackendOffline();
        }
    }

    async function fetchHealth() {
        try {
            const res = await fetch('/api/health');
            if (!res.ok) throw new Error('bad response');
            return await res.json();
        } catch (err) {
            setBackendOffline();
            return null;
        }
    }

    // ------------------------------------------------------------------
    // Incidents / alerts rendering
    // ------------------------------------------------------------------

    function riskAlertClass(risk) {
        if (risk === 'critical') return 'critical-alert';
        if (risk === 'medium') return 'medium-alert';
        return 'warning-alert';
    }

    function riskIncidentClass(risk) {
        if (risk === 'critical') return 'incident-critical';
        if (risk === 'medium') return 'incident-medium';
        return 'incident-warning';
    }

    function riskStatusPill(risk) {
        if (risk === 'critical') return 'status-danger';
        if (risk === 'medium') return 'status-medium';
        return 'status-warn';
    }

    function formatTimestamp(iso) {
        try {
            return new Date(iso).toLocaleString('pt-BR');
        } catch (err) {
            return iso;
        }
    }

    function detectionLabel(type) {
        // weapon_detected continua mapeado porque a base tem linhas
        // antigas gravadas pela versão de vigilância — ver a coluna details
        // em backend/database.py.
        const labels = {
            ppe_violation: 'EPI obrigatório ausente',
            weapon_detected: 'Arma detectada (registro antigo)',
        };
        return labels[type] || type;
    }

    function renderAlertItem(incident) {
        const item = document.createElement('div');
        item.className = `alert ${riskAlertClass(incident.risk_level)}`;
        item.innerHTML = `
            <span class="alert-icon">⚠</span>
            <div>
                <strong>${detectionLabel(incident.detection_type).toUpperCase()}</strong>
                <small>${incident.camera_name} · ${formatTimestamp(incident.timestamp)}</small>
            </div>
        `;
        return item;
    }

    function renderIncidentRow(incident) {
        const row = document.createElement('div');
        row.className = `incident-row ${riskIncidentClass(incident.risk_level)}`;
        row.innerHTML = `
            <span class="alert-icon">⚠</span>
            <div class="incident-info">
                <strong>${detectionLabel(incident.detection_type)}</strong>
                <small>${incident.camera_name} · ${formatTimestamp(incident.timestamp)}</small>
            </div>
            <span class="status-pill ${riskStatusPill(incident.risk_level)}">${RISK_LABELS[incident.risk_level] || incident.risk_level}</span>
        `;
        return row;
    }

    function fillOrEmpty(container, items, renderFn, emptyMessage) {
        if (!container) return;
        container.innerHTML = '';
        if (items.length === 0) {
            container.innerHTML = `<p class="section-sub">${emptyMessage}</p>`;
            return;
        }
        items.forEach((item) => container.appendChild(renderFn(item)));
    }

    async function fetchIncidents() {
        try {
            const res = await fetch('/api/incidents?limit=20');
            if (!res.ok) throw new Error('bad response');
            const incidents = await res.json();

            fillOrEmpty(els.alertsSidebarList, incidents.slice(0, 3), renderAlertItem, 'Nenhum alerta registrado.');
            fillOrEmpty(els.alertsFullList, incidents, renderAlertItem, 'Nenhum alerta registrado.');
            fillOrEmpty(els.incidentList, incidents, renderIncidentRow, 'Nenhum incidente registrado.');

            const criticalCount = incidents.filter((i) => i.risk_level === 'critical').length;
            const openCount = incidents.filter((i) => i.status === 'new').length;
            if (els.incidentsStatCritical) els.incidentsStatCritical.textContent = criticalCount;
            if (els.incidentsStatOpen) els.incidentsStatOpen.textContent = openCount;
            if (els.incidentsStatTotal) els.incidentsStatTotal.textContent = incidents.length;
        } catch (err) {
            // Backend offline is already surfaced via setBackendOffline(); keep
            // whatever incidents are currently on screen rather than clearing them.
        }
    }

    // ------------------------------------------------------------------
    // WebSocket with automatic reconnection
    // ------------------------------------------------------------------

    function connectWebSocket() {
        const protocol = location.protocol === 'https:' ? 'wss://' : 'ws://';
        ws = new WebSocket(`${protocol}${location.host}/ws/detections`);

        ws.onopen = () => {
            wsConnected = true;
            wsReconnectDelay = WS_RECONNECT_MIN_MS;
        };

        ws.onmessage = (event) => {
            try {
                applyStatus(JSON.parse(event.data));
            } catch (err) {
                // ignore malformed frame
            }
        };

        ws.onclose = () => {
            wsConnected = false;
            setTimeout(connectWebSocket, wsReconnectDelay);
            wsReconnectDelay = Math.min(wsReconnectDelay * 1.5, WS_RECONNECT_MAX_MS);
        };

        ws.onerror = () => {
            if (ws) ws.close();
        };
    }

    // ------------------------------------------------------------------
    // Init
    // ------------------------------------------------------------------

    function init() {
        updateClock();
        setInterval(updateClock, 1000);
        initNavigation();

        fetchHealth();
        fetchStatus();
        fetchIncidents();
        connectWebSocket();

        // Fallback polling: only takes over while the WebSocket is down.
        setInterval(() => {
            if (!wsConnected) fetchStatus();
        }, STATUS_POLL_MS);
        setInterval(fetchIncidents, INCIDENTS_POLL_MS);
    }

    document.addEventListener('DOMContentLoaded', init);
})();
