/**
 * Autonix — Cyber-Physical Rescue System Dashboard
 * js/main.js  |  UI Interactivity, Live Data & Backend Integration
 *
 * Responsibilities:
 *  1. Live digital clock (updates every second)
 *  2. Action log — seed entries + live backend event forwarding
 *  3. Telemetry — polls /api/status every second and reflects real data
 *  4. Live video feed — points <img> at Flask /video_feed MJPEG stream
 *  5. Emergency Stop & Manual Override button interactions
 *  6. Graceful fallback to simulated data when backend is unreachable
 */

'use strict';

/* ─── Backend Configuration ──────────────────────────────────── */
/**
 * Point this at your Flask server.
 * When running locally:   http://localhost:5000
 * When running on-device: http://<raspberry-pi-ip>:5000
 */
const BACKEND_URL       = 'http://172.168.18.224:5000';
const VIDEO_FEED_URL    = `${BACKEND_URL}/video_feed`;
const STATUS_API_URL    = `${BACKEND_URL}/api/status`;
const COMMAND_API_URL   = `${BACKEND_URL}/api/command`;   // reverse-telemetry command bus
const REMOTE_URL        = `${BACKEND_URL}/remote`;         // mobile D-Pad controller page
const STATUS_POLL_MS    = 1000;   // poll /api/status every 1 second
const MAX_FETCH_RETRIES = 5;      // give up after this many consecutive failures

/* ─── Constants ──────────────────────────────────────────────── */
const DAYS   = ['Sunday','Monday','Tuesday','Wednesday','Thursday','Friday','Saturday'];
const MONTHS = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'];

/** Pad a number to 2 digits */
const pad = n => String(n).padStart(2, '0');

/* ─── 1. DIGITAL CLOCK ───────────────────────────────────────── */
const clockEl  = document.getElementById('digital-clock');
const dateEl   = document.getElementById('clock-date');

function updateClock() {
  const now  = new Date();
  const h    = pad(now.getHours());
  const m    = pad(now.getMinutes());
  const s    = pad(now.getSeconds());
  const day  = DAYS[now.getDay()];
  const date = now.getDate();
  const mon  = MONTHS[now.getMonth()];
  const yr   = now.getFullYear();

  clockEl.textContent = `${h}:${m}:${s}`;
  dateEl.textContent  = `${date} ${mon} ${yr} | ${day}`;
}
updateClock();
setInterval(updateClock, 1000);

/* ─── 2. ACTION LOG ──────────────────────────────────────────── */
const logBody = document.getElementById('log-body');
const MAX_LOG_ENTRIES = 30;

/**
 * Append a new entry to the action log.
 * @param {string} text    — message text
 * @param {'info'|'alert'|'warn'|''} type — style class
 */
function addLogEntry(text, type = '') {
  const now  = new Date();
  const ts   = `${pad(now.getHours())}:${pad(now.getMinutes())}:${pad(now.getSeconds())}`;
  const div  = document.createElement('div');
  div.classList.add('log-entry');
  if (type) div.classList.add(`log-${type}`);
  div.innerHTML = `<span class="log-time">[${ts}]</span> ${text}`;
  logBody.appendChild(div);
  // Keep log from growing too large
  while (logBody.children.length > MAX_LOG_ENTRIES) {
    logBody.removeChild(logBody.firstChild);
  }
  logBody.scrollTop = logBody.scrollHeight;
}

function logRealAction(message) {
  let type = '';
  if (message.includes('ALERT') || message.includes('Halt') || message.includes('Confirmed') || message.includes('YOLO')) {
    type = 'alert';
  } else if (message.includes('switched') || message.includes('Autonomous') || message.includes('Override') || message.includes('Mode')) {
    type = 'info';
  }
  addLogEntry(message, type);
}

/** Initial log seeding (mirrors what's in the reference image) */
const SEED_LOGS = [
  { text: 'Target Locked &nbsp; Distance: 15 cm',        type: 'info'  },
  { text: 'Fire Detected &nbsp; Confidence: 99%',         type: 'alert' },
  { text: 'GPS Signal Strong',                            type: ''      },
  { text: 'Telegram Alert Dispatched (User: @Autonix_BOT)', type: 'warn' },
  { text: 'Initiating Extinguisher',                      type: 'alert' },
  { text: 'System Stable',                                type: ''      },
];

SEED_LOGS.forEach((l, i) => {
  setTimeout(() => addLogEntry(l.text, l.type), i * 250);
});

/* ─── 3. TELEMETRY SIMULATION ────────────────────────────────── */

// Gas level (MQ-6 sensor)
const gasLevelDisplayEl = document.getElementById('gas-level-display');
const gasLevelBarEl     = document.getElementById('gas-level-bar');
const GAS_ADC_MAX       = 4095;   // 12-bit ADC full scale
const GAS_ALERT_THRESH  = 1200;   // ADC units — triggers red alert in log

// Target Distance
const distanceValueEl = document.getElementById('distance-value');
const distanceFillEl  = document.getElementById('distance-fill');
const distanceThumbEl = document.getElementById('distance-thumb');

function updateDistanceCard(dist) {
  distanceValueEl.textContent = dist;
  const pct = Math.min(dist / 50, 1) * 100;
  distanceFillEl.style.width  = pct + '%';
  distanceThumbEl.style.left  = pct + '%';
}

// HUD temperature
const hudTempEl = document.getElementById('hud-temp');
function tickHudTemp() {
  const t = 44 + Math.round(Math.random() * 12);
  hudTempEl.textContent = `${t}°C`;
}
setInterval(tickHudTemp, 4500);

/* ─── 4. BUTTON INTERACTIONS ─────────────────────────────────── */

// ── Emergency Stop ──
const btnEmergency  = document.getElementById('btn-emergency');
const modalOverlay  = document.getElementById('modal-overlay');
const modalClose    = document.getElementById('modal-close');

btnEmergency.addEventListener('click', () => {
  addLogEntry('🚨 EMERGENCY STOP ENGAGED — All systems halted!', 'alert');
  modalOverlay.removeAttribute('hidden');
  document.body.style.pointerEvents = 'none';
  modalOverlay.style.pointerEvents  = 'all';
});

modalClose.addEventListener('click', () => {
  modalOverlay.setAttribute('hidden', '');
  document.body.style.pointerEvents = '';
  addLogEntry('Emergency Stop acknowledged — Awaiting restart', 'warn');
});

// ── Manual Override ──
const btnOverride      = document.getElementById('btn-override');
const modalOverride    = document.getElementById('modal-override');
const modalOverrClose  = document.getElementById('modal-override-close');
let   overrideActive   = false;

btnOverride.addEventListener('click', () => {
  overrideActive = !overrideActive;
  if (overrideActive) {
    // Populate the remote URL inside the modal so the user can open it on their phone
    const urlEl = document.getElementById('remote-url-text');
    if (urlEl) urlEl.textContent = REMOTE_URL;

    modalOverride.removeAttribute('hidden');
    document.body.style.pointerEvents    = 'none';
    modalOverride.style.pointerEvents    = 'all';
    btnOverride.style.background = 'linear-gradient(135deg, #001a60 0%, #0020a0 100%)';
    addLogEntry('🛡 Manual Override ACTIVATED — open remote controller on your phone', 'warn');

    // Tell the backend to switch the rover into MANUAL mode
    fetch(COMMAND_API_URL, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ mode: 'MANUAL' }),
    }).then(r => r.json()).then(d => {
      addLogEntry(`🎮 Rover mode → ${d.mode}`, 'warn');
    }).catch(() => addLogEntry('⚠ Could not reach backend to set MANUAL mode', 'warn'));
  }
});

modalOverrClose.addEventListener('click', () => {
  // Tell the backend to switch the rover back to AUTO mode and stop manual movement
  fetch(COMMAND_API_URL, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ mode: 'AUTO', command: 'STOP' }),
  })
  .then(response => {
    if (!response.ok) {
      throw new Error(`HTTP error! status: ${response.status}`);
    }
    return response.json();
  })
  .then(data => {
    // Only after successful resolution, hide modal and reset visual indicators
    overrideActive = false;
    modalOverride.setAttribute('hidden', '');
    document.body.style.pointerEvents = '';
    btnOverride.style.background = '';

    // Log success
    addLogEntry('[SYSTEM: Autonomous Mode Resumed]', 'info');
    addLogEntry(`🤖 Rover mode → ${data.mode}`, 'info');
  })
  .catch(err => {
    console.error("Failed to disengage Manual Override:", err);
    addLogEntry('⚠ Could not reach backend to restore AUTO mode', 'warn');
  });
});

/* ─── 5. FIRE BBOX CORNER ORNAMENTS (CSS trick via JS) ───────── */
// Add animated corner dots to the fire bounding box
const fireBbox = document.getElementById('fire-bbox');
['tl','tr','bl','br'].forEach(pos => {
  const dot = document.createElement('div');
  dot.style.cssText = `
    position: absolute;
    width: 8px; height: 8px; border-radius: 50%;
    background: #ff2020; box-shadow: 0 0 6px #ff2020;
    animation: blip-pulse 0.8s ease-in-out infinite;
    ${pos.includes('t') ? 'top:-4px' : 'bottom:-4px'};
    ${pos.includes('l') ? 'left:-4px' : 'right:-4px'};
  `;
  fireBbox.appendChild(dot);
});

/* ─── 6. CONNECTIVITY STATUS PULSING ─────────────────────────── */
const connItems = document.querySelectorAll('.conn-item');
connItems.forEach((item, idx) => {
  const colors = ['#39ff14', '#1a6fff', '#00f5ff'];
  const icon   = item.querySelector('svg');
  setInterval(() => {
    icon.style.filter = `drop-shadow(0 0 4px ${colors[idx]})`;
  }, 2000 + idx * 700);
});

/* ─── 7. STATUS DOT (shared helper used by both simulation & backend) ── */
const statusDot   = document.getElementById('status-dot');
const statusLabel = document.getElementById('status-label');

/**
 * backendOnline tracks the LAST KNOWN connection state.
 *  null  = never connected yet (first run)
 *  true  = backend responded successfully
 *  false = backend is unreachable
 */
let backendOnline = null;

/** Set the header status indicator colour + text without touching the log. */
function setStatusIndicator(online, text) {
  statusDot.style.background   = online ? '' : '#ffb800';
  statusDot.style.boxShadow    = online ? '' : '0 0 8px #ffb800, 0 0 20px #ffb800';
  statusLabel.style.color      = online ? '' : '#ffb800';
  statusLabel.style.textShadow = online ? '' : '0 0 8px #ffb800';
  statusLabel.textContent      = text || (online ? 'SYSTEM ONLINE' : 'BACKEND OFFLINE');
}

// Simulated hiccup — only fires when backend is NOT driving the indicator
function simulateNetworkHiccup() {
  if (backendOnline !== null) return;   // backend is driving; skip simulation
  if (Math.random() < 0.05) {
    setStatusIndicator(false, 'RECONNECTING...');
    addLogEntry('⚠ Network momentary drop — Reconnecting…', 'warn');
    setTimeout(() => {
      setStatusIndicator(true, 'SYSTEM ONLINE');
      addLogEntry('Connection restored — System Online', 'info');
    }, 2500);
  }
}
setInterval(simulateNetworkHiccup, 20000);

/* ─── 8. RADAR STATUS (driven by backend when connected) ─────── */
const radarStatusText = document.getElementById('radar-status-text');
const radarStatuses   = ['LOCKED', 'SCANNING', 'TRACKING', 'LOCKED'];
let   radarIdx        = 0;
let   radarFromBackend = false;   // set true once backend responds

function setRadarStatus(s) {
  radarStatusText.textContent = s;
  radarStatusText.style.color = s === 'LOCKED' ? 'var(--green, #39ff14)' : '#ffb800';
}

// Fallback local cycle — only runs when backend is unreachable
function cycleRadarStatus() {
  if (radarFromBackend) return;   // backend is driving; skip
  radarIdx = (radarIdx + 1) % radarStatuses.length;
  setRadarStatus(radarStatuses[radarIdx]);
}
setInterval(cycleRadarStatus, 7000);


/* ═══════════════════════════════════════════════════════════════
   BACKEND INTEGRATION
   ═══════════════════════════════════════════════════════════════ */

/**
 * Wire the live MJPEG video feed into the feed-container.
 * If the backend cannot be reached the placeholder div stays visible.
 */
function initVideoFeed() {
  const feedContainer = document.getElementById('feed-container');
  if (!feedContainer) return;

  // Create an <img> that reads the Flask MJPEG stream
  const img = document.createElement('img');
  img.id  = 'backend-video-feed';
  img.alt = 'Live MJPEG feed from ESP32-CAM via Flask backend';
  img.style.cssText = [
    'position:absolute', 'inset:0', 'width:100%', 'height:100%',
    'object-fit:cover', 'z-index:2', 'opacity:0',
    'transition:opacity 0.6s ease',
  ].join(';');

  img.onload = () => {
    img.style.opacity = '1';
    addLogEntry('📡 Live video feed connected (MJPEG)', 'info');
  };

  img.onerror = () => {
    img.style.opacity = '0';
    // Don't spam the log — just silently hide the img
  };

  img.src = VIDEO_FEED_URL;
  feedContainer.appendChild(img);
  console.info(`[Autonix] Video feed → ${VIDEO_FEED_URL}`);
}

/**
 * Apply a full telemetry payload received from /api/status
 * to every relevant UI element.
 *
 * @param {Object} data — the parsed JSON from the Flask endpoint
 */
function applyTelemetry(data) {
  const {
    fire_detected   = false,
    confidence      = 0,
    system_status   = 'UNKNOWN',
    radar           = 'SCANNING',
    acoustic_weapon = 'STANDBY',
    stream_ok       = false,
  } = data;

  // ── System status indicator ──────────────────────────────────────────────
  const online = system_status === 'ONLINE';
  statusDot.style.background   = online ? '' : '#ffb800';
  statusDot.style.boxShadow    = online ? '' : '0 0 8px #ffb800, 0 0 20px #ffb800';
  statusLabel.style.color      = online ? '' : '#ffb800';
  statusLabel.style.textShadow = online ? '' : '0 0 8px #ffb800';
  statusLabel.textContent      = system_status;

  // ── Radar ────────────────────────────────────────────────────────────────
  radarFromBackend = true;
  setRadarStatus(radar);

  // ── Target Distance ──────────────────────────────────────────────────────
  if (data.distance != null && distanceValueEl) {
    const distVal = Math.round(Number(data.distance));
    updateDistanceCard(distVal);
  }

  // ── Acoustic weapon status ───────────────────────────────────────────────
  const acousticEl = document.getElementById('acoustic-status');
  if (acousticEl) {
    acousticEl.textContent  = acoustic_weapon;
    acousticEl.style.color  = acoustic_weapon === 'ACTIVE'
      ? 'var(--red, #ff2020)'
      : 'var(--purple, #bf5af2)';
    acousticEl.style.textShadow = acoustic_weapon === 'ACTIVE'
      ? '0 0 8px #ff2020'
      : '0 0 8px #bf5af2';
  }

  // ── Fire bounding box visibility ─────────────────────────────────────────
  const fireBboxEl = document.getElementById('fire-bbox');
  if (fireBboxEl) {
    fireBboxEl.style.display = fire_detected ? 'flex' : 'none';
    if (fire_detected) {
      const confPctEl2 = document.getElementById('conf-pct');
      if (confPctEl2) confPctEl2.textContent = confidence + '%';
    }
  }

  // ── Gas Level (MQ-6) ─────────────────────────────────────────────────────
  if (data.gas_level != null && gasLevelDisplayEl && gasLevelBarEl) {
    const gasVal = Number(data.gas_level);
    const danger = gasVal > GAS_ALERT_THRESH;

    // Numerical display — red when above threshold, amber when safe
    gasLevelDisplayEl.textContent = gasVal;
    gasLevelDisplayEl.style.color       = danger ? 'var(--red)'   : 'var(--amber)';
    gasLevelDisplayEl.style.textShadow  = danger
      ? '0 0 8px #ff2020, 0 0 20px #ff202066'
      : '0 0 8px #ffb800, 0 0 20px #ffb80066';

    // Progress bar
    const pct = Math.min(gasVal / GAS_ADC_MAX, 1) * 100;
    gasLevelBarEl.style.width      = pct + '%';
    gasLevelBarEl.style.background = danger
      ? 'linear-gradient(90deg, #8a0000, var(--red))'
      : 'linear-gradient(90deg, #7a4d00, var(--amber))';
    gasLevelBarEl.style.boxShadow  = danger ? '0 0 6px var(--red)' : '0 0 6px var(--amber)';
  }

  // ── Flame Sensor Array (5 digital channels + 1 analog intensity) ─────────
  const flameIntensityBar = document.getElementById('flame-intensity-bar');
  if (data.fire_intensity != null && flameIntensityBar) {
    const intensityVal = Number(data.fire_intensity);
    const pct = Math.min(intensityVal / 4095, 1) * 100;
    flameIntensityBar.style.width = pct + '%';
  }

  const channels = ['l2', 'l1', 'c', 'r1', 'r2'];
  channels.forEach(ch => {
    const el = document.getElementById(`flame-${ch}`);
    if (el) {
      const active = data[`flame_${ch}`] === 1 || data[`flame_${ch}`] === true || data[`flame_${ch}`] === '1';
      if (active) {
        // Highlight active direction block
        el.className = "border border-neon-red bg-neon-red text-white text-center py-1 rounded-sm text-[0.65rem] font-orbitron transition-all duration-300 shadow-[0_0_10px_#ff2020]";
      } else {
        // Dim inactive direction block
        el.className = "border border-red-950/40 bg-red-950/10 text-red-900/60 text-center py-1 rounded-sm text-[0.65rem] font-orbitron transition-all duration-300";
      }
    }
  });

  // ── HUD temperature shimmer — keep running from local timer ──────────────
  // (no backend field for this; local timer handles it)
}

/**
 * Long-polling loop: fetch /api/status, apply data, wait, repeat.
 *
 * Log policy (prevents spam):
 *  • "Backend offline"  — logged ONCE when first failure is detected
 *  • "Backend online"   — logged ONCE when connection is (re)established
 *  • Repeated failures  — completely SILENT in the UI log (console.warn only)
 *  • Retry messages     — never shown in the log panel
 */
async function pollBackendStatus() {
  let consecutiveFailures = 0;
  let lastFireState       = false;
  let lastSystemStatus    = '';
  let lastGasAlert        = false;   // tracks whether gas alert has been logged
  let lastCamFireDetected = false;
  let lastDistance        = null;
  let lastMode            = null;
  // Dynamic back-off: starts at 1 s, doubles up to 16 s on failures
  let pollDelay           = STATUS_POLL_MS;

  while (true) {
    await new Promise(r => setTimeout(r, pollDelay));

    try {
      const resp = await fetch(STATUS_API_URL, {
        signal: AbortSignal.timeout(3000),
      });

      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);

      const data = await resp.json();

      // ── Transition: offline → online ─────────────────────────────────────
      if (backendOnline !== true) {
        if (backendOnline === false) {
          // Was offline before — log reconnection
          logRealAction('✔ Backend reconnected — live telemetry restored');
        } else {
          // Very first successful connect
          logRealAction('📡 Backend connected — live telemetry active');
        }
        backendOnline = true;
      }

      // Reset failure tracking
      consecutiveFailures = 0;
      pollDelay           = STATUS_POLL_MS;   // restore normal cadence

      // Apply all telemetry fields to the UI
      applyTelemetry(data);

      // ── Real Action Event Logging ─────────────────────────────────────────
      // 1. When cam_fire_detected goes from false to true -> logRealAction("ALERT: YOLO Visual Fire Confirmed!")
      const camFire = data.cam_fire_detected === true || data.cam_fire_detected === 'true';
      if (camFire && !lastCamFireDetected) {
        logRealAction("ALERT: YOLO Visual Fire Confirmed!");
      }
      lastCamFireDetected = camFire;

      // 2. When distance <= 100 -> logRealAction("Proximity Halt: 1 Meter threshold reached.")
      if (data.distance != null) {
        const dist = Number(data.distance);
        if (dist <= 100 && (lastDistance === null || lastDistance > 100)) {
          logRealAction("Proximity Halt: 1 Meter threshold reached.");
        }
        lastDistance = dist;
      }

      // 3. When mode switches from MANUAL to AUTO -> logRealAction("System switched to Autonomous Mode.")
      if (data.mode != null) {
        if (lastMode === null) {
          lastMode = data.mode;
        } else if (data.mode !== lastMode) {
          if (data.mode === 'AUTO') {
            logRealAction("System switched to Autonomous Mode.");
          } else if (data.mode === 'MANUAL') {
            logRealAction("System switched to Manual Override.");
          }
          lastMode = data.mode;
        }
      }

      // ── Log fire state transitions only ──────────────────────────────────
      if (data.fire_detected && !lastFireState) {
        logRealAction(`🔥 FIRE DETECTED — Confidence: ${data.confidence}%  |  Radar: ${data.radar}`);
      }
      if (!data.fire_detected && lastFireState) {
        logRealAction('✔ Fire no longer detected — Monitoring resumed');
      }
      lastFireState = data.fire_detected;

      // ── Log gas level threshold transitions (one log per crossing) ────────
      if (data.gas_level != null) {
        const gasNow = Number(data.gas_level);
        if (gasNow > GAS_ALERT_THRESH && !lastGasAlert) {
          logRealAction(`⚠ GAS LEAK ALERT — MQ-6 reading: ${gasNow} ppm  |  Threshold: ${GAS_ALERT_THRESH}`);
          lastGasAlert = true;
        }
        if (gasNow <= GAS_ALERT_THRESH && lastGasAlert) {
          logRealAction(`✔ Gas level normalised — MQ-6 reading: ${gasNow} ppm`);
          lastGasAlert = false;
        }
      }

      // ── Log system_status changes (e.g. STREAM ERROR) ────────────────────
      if (data.system_status !== lastSystemStatus && lastSystemStatus !== '') {
        logRealAction(`System status → ${data.system_status}`);
      }
      lastSystemStatus = data.system_status;

    } catch (err) {
      consecutiveFailures++;

      // ── Transition: online → offline (log ONCE, then go silent) ──────────
      if (backendOnline !== false) {
        backendOnline    = false;
        radarFromBackend = false;
        // Restore local simulation styling
        setStatusIndicator(true, 'SYSTEM ONLINE');   // keep header green
        logRealAction('⚠ Backend offline — running local simulation');
      }
      // All subsequent failures: silent in UI, verbose in console only
      console.warn(
        `[Autonix] /api/status unavailable (attempt ${consecutiveFailures}) — ${err.message}`,
      );

      // Exponential back-off: 1 s → 2 s → 4 s → 8 s → cap at 16 s
      pollDelay = Math.min(STATUS_POLL_MS * Math.pow(2, consecutiveFailures - 1), 16000);
    }
  }
}

/* ─── Initialise backend connections ─────────────────────────── */
// initVideoFeed(); // Disabled: Static img tag in index.html is used now
pollBackendStatus();   // non-blocking async loop

/* ─── 9. KEYBOARD SHORTCUTS ──────────────────────────────────── */
document.addEventListener('keydown', e => {
  switch (e.key.toUpperCase()) {
    case 'E':
      if (!modalOverlay.hasAttribute('hidden')) return;
      btnEmergency.click();
      break;
    case 'M':
      if (!modalOverride.hasAttribute('hidden')) return;
      btnOverride.click();
      break;
    case 'ESCAPE':
      if (!modalOverlay.hasAttribute('hidden'))  modalClose.click();
      if (!modalOverride.hasAttribute('hidden')) modalOverrClose.click();
      break;
  }
});

/* ─── Fail-Safe Camera Switching ────────────────────────────── */
const btnCamEsp = document.getElementById('cam-btn-esp');
const btnCamLaptop = document.getElementById('cam-btn-laptop');
const feedLoader = document.getElementById('feed-loader');

async function switchCamera(source) {
  if (feedLoader) {
    feedLoader.style.opacity = '1';
  }
  
  // Update button visual styles immediately
  if (source === 'esp32') {
    btnCamEsp.className = "font-orbitron px-2 py-0.5 rounded-sm bg-neon-cyan/20 text-neon-cyan border border-neon-cyan/30 transition-all duration-200";
    btnCamLaptop.className = "font-orbitron px-2 py-0.5 rounded-sm text-[#7090a0] hover:text-white transition-all duration-200";
  } else {
    btnCamLaptop.className = "font-orbitron px-2 py-0.5 rounded-sm bg-neon-cyan/20 text-neon-cyan border border-neon-cyan/30 transition-all duration-200";
    btnCamEsp.className = "font-orbitron px-2 py-0.5 rounded-sm text-[#7090a0] hover:text-white transition-all duration-200";
  }

  try {
    const response = await fetch(`${BACKEND_URL}/api/switch_camera`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ source })
    });
    const result = await response.json();
    if (result.status === 'success') {
      addLogEntry(`📷 Camera source switched to ${source.toUpperCase()}`, 'info');
    } else {
      addLogEntry(`⚠ Camera switch failed: ${result.error}`, 'warn');
    }
  } catch (err) {
    console.error("Camera switch error:", err);
    addLogEntry('⚠ Connection error while switching camera', 'warn');
  } finally {
    // Keep loader visible briefly for smooth transition
    setTimeout(() => {
      if (feedLoader) feedLoader.style.opacity = '0';
    }, 1200);
  }
}

if (btnCamEsp) {
  btnCamEsp.addEventListener('click', () => switchCamera('esp32'));
}
if (btnCamLaptop) {
  btnCamLaptop.addEventListener('click', () => switchCamera('laptop'));
}

/* ─── Init complete ───────────────────────────────────────────── */
console.log('%cAutonix Dashboard Loaded ✔', 'color:#00f5ff;font-size:14px;font-weight:bold;');
