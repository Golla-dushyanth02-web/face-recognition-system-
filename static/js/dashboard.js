// static/js/dashboard.js

document.addEventListener('DOMContentLoaded', () => {
    
    // --- API Key for POST requests ---
    const API_KEY = 'fr-system-api-key-2024';
    
    // --- State ---
    let sseSource = null;
    let statsInterval = null;
    
    // --- Elements ---
    const statusIndicators = document.querySelectorAll('.status-indicator');
    const btnStartCam = document.getElementById('btn-start-cam');
    const btnStopCam = document.getElementById('btn-stop-cam');
    const eventFeed = document.getElementById('event-feed');
    
    // Stats elements
    const statFps = document.getElementById('stat-fps');
    const statFaces = document.getElementById('stat-faces');
    const statPersons = document.getElementById('stat-total-persons');
    const statUptime = document.getElementById('stat-uptime');
    
    // --- SSE Connection ---
    function initSSE() {
        if (sseSource) sseSource.close();
        
        sseSource = new EventSource('/stream/events');
        
        sseSource.onmessage = (event) => {
            if (event.data === 'keepalive') return;
            
            try {
                const data = JSON.parse(event.data);
                if (data.type === 'recognition' && eventFeed) {
                    addEventToFeed(data);
                    refreshAttendanceTable();
                }
            } catch (err) {
                console.error('Error parsing SSE data:', err);
            }
        };
        
        sseSource.onerror = () => {
            console.log('SSE connection lost. Reconnecting in 5s...');
            sseSource.close();
            setTimeout(initSSE, 5000);
        };
    }
    
    function addEventToFeed(data) {
        // Remove empty state if present
        const emptyState = eventFeed.querySelector('.empty-state');
        if (emptyState) emptyState.remove();
        
        const isUnknown = data.person_id === -1;
        
        const card = document.createElement('div');
        card.className = `event-card ${isUnknown ? 'unknown' : ''}`;
        
        card.innerHTML = `
            <div class="event-header">
                <span class="event-name">${data.name}</span>
                <span class="event-time">${new Date().toLocaleTimeString()}</span>
            </div>
            <div class="event-meta">
                <span>ID: ${data.person_id}</span>
                <span>Conf: ${data.confidence.toFixed(1)}%</span>
            </div>
        `;
        
        eventFeed.prepend(card);
        
        // Keep only last 10 events
        if (eventFeed.children.length > 10) {
            eventFeed.removeChild(eventFeed.lastChild);
        }
    }
    
    // --- Stats Polling ---
    async function fetchStats() {
        try {
            const res = await fetch('/api/stats');
            const data = await res.json();
            
            // Update status dots
            statusIndicators.forEach(dot => {
                if (data.camera_running) {
                    dot.classList.add('online');
                } else {
                    dot.classList.remove('online');
                }
            });
            
            // Update dashboard stats if they exist
            if (statFps) statFps.textContent = data.fps.toFixed(1);
            if (statFaces) statFaces.textContent = data.active_faces;
            if (statPersons) statPersons.textContent = data.total_persons || 0;
            if (statUptime) statUptime.textContent = formatUptime(data.uptime_seconds);
            
        } catch (err) {
            console.error('Failed to fetch stats:', err);
        }
    }
    
    function formatUptime(seconds) {
        if (!seconds) return '0s';
        const h = Math.floor(seconds / 3600);
        const m = Math.floor((seconds % 3600) / 60);
        const s = seconds % 60;
        
        if (h > 0) return `${h}h ${m}m`;
        if (m > 0) return `${m}m ${s}s`;
        return `${s}s`;
    }
    
    // --- Camera Controls ---
    async function toggleCamera(action) {
        try {
            const res = await fetch(`/api/camera/${action}`, {
                method: 'POST',
                headers: { 'X-API-Key': API_KEY }
            });
            if (res.ok) {
                // Force image reload to bypass cache if started
                const img = document.getElementById('video-stream');
                if (img) {
                    img.src = '/video_feed?' + new Date().getTime();
                }
                fetchStats(); // Update dots immediately
            }
        } catch (err) {
            console.error(`Failed to ${action} camera:`, err);
        }
    }
    
    if (btnStartCam) btnStartCam.addEventListener('click', () => toggleCamera('start'));
    if (btnStopCam) btnStopCam.addEventListener('click', () => toggleCamera('stop'));
    
    // --- Attendance Table Auto-Refresh ---
    async function refreshAttendanceTable() {
        const table = document.getElementById('today-attendance-table');
        if (!table) return;
        
        const today = new Date().toISOString().split('T')[0];
        try {
            const res = await fetch(`/api/attendance?date_from=${today}&date_to=${today}&limit=10`);
            const data = await res.json();
            
            const tbody = table.querySelector('tbody');
            tbody.innerHTML = '';
            
            if (!data.records || data.records.length === 0) {
                tbody.innerHTML = '<tr><td colspan="6" class="text-center">No records today.</td></tr>';
                return;
            }
            
            data.records.forEach(r => {
                const tr = document.createElement('tr');
                tr.innerHTML = `
                    <td>${r.timestamp.split(' ')[1]}</td>
                    <td class="font-medium">${r.name}</td>
                    <td>${r.employee_id}</td>
                    <td>${r.department || '-'}</td>
                    <td><span class="badge badge-success">${r.event_type}</span></td>
                    <td>${r.confidence.toFixed(1)}%</td>
                `;
                tbody.appendChild(tr);
            });
            
        } catch (err) {
            console.error('Failed to refresh attendance table:', err);
        }
    }
    
    // --- Init ---
    initSSE();
    fetchStats();
    statsInterval = setInterval(fetchStats, 2000);
    
    if (document.getElementById('today-attendance-table')) {
        refreshAttendanceTable();
        // Refresh every 30s just in case SSE misses something
        setInterval(refreshAttendanceTable, 30000);
    }
});
