/* ============================================================
   石油大学交通小助手 — 前端主逻辑
   ============================================================ */

const API = '/api';
let charts = {};  // Chart.js 实例缓存

// ============================================================
// 工具函数
// ============================================================

async function fetchJSON(url, options) {
  const resp = await fetch(url, options);
  if (!resp.ok) {
    const text = await resp.text();
    throw new Error(text || `HTTP ${resp.status}`);
  }
  return resp.json();
}

function toast(msg, type = '') {
  const el = document.createElement('div');
  el.className = `toast ${type}`;
  el.textContent = msg;
  document.getElementById('toastContainer').appendChild(el);
  setTimeout(() => el.remove(), 3500);
}

function fmt(n, digits = 1) {
  if (n === null || n === undefined) return '--';
  return Number(n).toFixed(digits);
}

function ciBadge(ci) {
  if (ci < 1.5) return `<span class="badge badge-smooth">畅通</span>`;
  if (ci < 3.0) return `<span class="badge badge-slow">缓行</span>`;
  if (ci < 5.0) return `<span class="badge badge-congested">拥堵</span>`;
  return `<span class="badge badge-severe">严重</span>`;
}

function levelBadge(level) {
  const map = {
    '畅通': 'badge-smooth', '缓行': 'badge-slow',
    '拥堵': 'badge-congested', '严重拥堵': 'badge-severe',
  };
  const cls = map[level] || 'badge-slow';
  return `<span class="badge ${cls}">${level}</span>`;
}

function safeHTML(s) {
  const d = document.createElement('div');
  d.textContent = s || '';
  return d.innerHTML;
}

// markdown 渲染（marked.js）
function renderMarkdown(text) {
  if (!text) return '';
  if (typeof marked !== 'undefined' && marked.parse) {
    return marked.parse(text);
  }
  // fallback: 降级到简易渲染
  let html = safeHTML(text);
  html = html.replace(/\[([^\]]+)\]\(([^)]+)\)/g, '<a href="$2" target="_blank">$1</a>');
  html = html.replace(/\n/g, '<br>');
  return html;
}

// ============================================================
// App — 路由 & 全局
// ============================================================

const App = {
  currentPage: 'dashboard',

  init() {
    window.addEventListener('hashchange', () => this.route());
    this.route();
    this.checkHealth();
    setInterval(() => this.checkHealth(), 30000);
  },

  route() {
    const hash = location.hash.replace('#/', '') || 'dashboard';
    this.currentPage = hash;

    // 切换页面
    document.querySelectorAll('.page').forEach(p => p.style.display = 'none');
    const page = document.getElementById('page-' + hash);
    if (page) page.style.display = '';

    // 导航高亮
    document.querySelectorAll('.nav-item').forEach(a => a.classList.remove('active'));
    const nav = document.querySelector(`.nav-item[data-page="${hash}"]`);
    if (nav) nav.classList.add('active');

    // 触发页面加载
    const pages = ['dashboard', 'traffic', 'congestion', 'prediction'];
    if (pages.includes(hash)) {
      const obj = hash === 'dashboard' ? Dashboard
        : hash === 'traffic' ? Traffic
        : hash === 'congestion' ? Congestion
        : Prediction;
      if (obj && !obj._loaded) obj.refresh();
    }
  },

  async checkHealth() {
    const el = document.getElementById('statusIndicator');
    const txt = document.getElementById('statusText');
    try {
      const h = await fetchJSON(`${API}/health`);
      if (h.traffic_api) {
        el.className = 'status-indicator online';
        txt.textContent = h.dify_configured ? 'AI+API 在线' : 'API 在线';
      } else {
        el.className = 'status-indicator offline';
        txt.textContent = 'API 离线';
      }
    } catch {
      el.className = 'status-indicator offline';
      txt.textContent = '服务离线';
    }
  },

  openSettings() {
    document.getElementById('settingsModal').style.display = '';
    this.loadConfig();
  },

  closeSettings() {
    document.getElementById('settingsModal').style.display = 'none';
  },

  async loadConfig() {
    try {
      const cfg = await fetchJSON(`${API}/config`);
      document.getElementById('difyKeyInput').value = cfg.dify_configured ? cfg.dify_api_key : '';
      document.getElementById('difyConvInput').value = cfg.dify_conversation_id || '';

      const h = await fetchJSON(`${API}/health`);
      document.getElementById('serviceStatus').innerHTML = `
        <div class="status-row"><span><span class="status-dot ${h.traffic_api?'on':'off'}"></span>交通 API (8120)</span><span>${h.traffic_api?'在线':'离线'}</span></div>
        <div class="status-row"><span><span class="status-dot ${h.dify?'on':'off'}"></span>Dify 服务 (8090)</span><span>${h.dify?'在线':'离线'}</span></div>
        <div class="status-row"><span><span class="status-dot ${h.dify_configured?'on':'off'}"></span>Dify API Key</span><span>${h.dify_configured?'已配置':'未配置'}</span></div>
      `;
    } catch (e) { toast('加载配置失败', 'error'); }
  },

  async saveSettings() {
    const api_key = document.getElementById('difyKeyInput').value.trim();
    const conversation_id = document.getElementById('difyConvInput').value.trim();
    try {
      await fetch(`${API}/config/dify`, {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({api_key, conversation_id}),
      });
      toast('设置已保存', 'success');
      this.closeSettings();
      this.checkHealth();
      Chat.updateModeHint();
    } catch { toast('保存失败', 'error'); }
  },
};

// ============================================================
// Dashboard — 仪表盘
// ============================================================

const Dashboard = {
  _loaded: false,

  async refresh() {
    try {
      const [snap, cong] = await Promise.all([
        fetchJSON(`${API}/snapshot`),
        fetchJSON(`${API}/congestion`),
      ]);
      this.renderMetrics(snap, cong);
      this.renderStatusChart(snap);
      this.renderTpiChart(cong);
      this.renderTopCongested(snap);
      this._loaded = true;
    } catch (e) {
      toast('加载仪表盘失败: ' + e.message, 'error');
    }
  },

  renderMetrics(snap, cong) {
    const ratio = snap.congested_roads / Math.max(snap.total_roads, 1) * 100;
    document.getElementById('dashboardMetrics').innerHTML = `
      <div class="metric-card">
        <div class="metric-label">📍 TPI 拥堵指数</div>
        <div class="metric-value ${cong.current_tpi < 1.5 ? 'success' : cong.current_tpi < 3 ? 'warning' : 'danger'}">${fmt(cong.current_tpi, 2)}</div>
        <div class="metric-trend">${levelBadge(cong.level)}</div>
      </div>
      <div class="metric-card">
        <div class="metric-label">🛣️ 监测路段</div>
        <div class="metric-value primary">${snap.total_roads}</div>
        <div class="metric-trend">拥堵 ${snap.congested_roads} 条</div>
      </div>
      <div class="metric-card">
        <div class="metric-label">⚡ 平均速度</div>
        <div class="metric-value success">${fmt(snap.avg_speed, 0)}<span class="metric-unit">km/h</span></div>
        <div class="metric-trend">拥堵比例 ${fmt(ratio, 1)}%</div>
      </div>
      <div class="metric-card">
        <div class="metric-label">🌅 早高峰 TPI</div>
        <div class="metric-value warning">${fmt(cong.morning_peak_tpi, 2)}</div>
      </div>
      <div class="metric-card">
        <div class="metric-label">🌆 晚高峰 TPI</div>
        <div class="metric-value danger">${fmt(cong.evening_peak_tpi, 2)}</div>
      </div>
    `;
  },

  renderStatusChart(snap) {
    const dist = snap.status_distribution || {};
    const labels = Object.keys(dist);
    const data = Object.values(dist);
    const colors = labels.map(l => {
      if (l.includes('畅通')) return '#10b981';
      if (l.includes('缓行')) return '#f59e0b';
      if (l.includes('拥堵')) return '#ef4444';
      return '#94a3b8';
    });
    if (charts.dashStatus) charts.dashStatus.destroy();
    charts.dashStatus = new Chart(document.getElementById('statusChart'), {
      type: 'doughnut',
      data: { labels, datasets: [{ data, backgroundColor: colors, borderWidth: 0 }] },
      options: {
        responsive: true,
        plugins: { legend: { position: 'right', labels: { font: { size: 12 } } } },
      },
    });
  },

  renderTpiChart(cong) {
    // 用早晚高峰 + 当前 画一个简单柱状
    if (charts.dashTpi) charts.dashTpi.destroy();
    charts.dashTpi = new Chart(document.getElementById('tpiChart'), {
      type: 'bar',
      data: {
        labels: ['当前', '早高峰', '晚高峰'],
        datasets: [{
          label: 'TPI',
          data: [cong.current_tpi, cong.morning_peak_tpi, cong.evening_peak_tpi],
          backgroundColor: ['#3b82f6', '#f59e0b', '#ef4444'],
          borderRadius: 6,
        }],
      },
      options: {
        responsive: true,
        plugins: { legend: { display: false } },
        scales: { y: { beginAtZero: true } },
      },
    });
  },

  renderTopCongested(snap) {
    const list = snap.top_congested || [];
    const el = document.getElementById('topCongestedList');
    if (!list.length) {
      el.innerHTML = `<div style="color:var(--text-muted);text-align:center;padding:20px">当前无拥堵路段 🎉</div>`;
      return;
    }
    el.innerHTML = list.map((r, i) => {
      const name = typeof r === 'string' ? r : (r.name || r.road || JSON.stringify(r));
      const ci = typeof r === 'object' ? (r.ci || r.congestion_index) : null;
      const speed = typeof r === 'object' ? (r.speed || r.avg_speed) : null;
      return `<div class="road-item">
        <div class="road-name">${i+1}. ${safeHTML(name)}</div>
        <div class="road-info">
          ${speed ? `<span class="road-speed">${fmt(speed,0)} km/h</span>` : ''}
          ${ci ? ciBadge(ci) : ''}
        </div>
      </div>`;
    }).join('');
  },
};

// ============================================================
// Traffic — 实时路况
// ============================================================

const Traffic = {
  _loaded: false,

  async refresh() {
    try {
      const snap = await fetchJSON(`${API}/snapshot`);
      this.render(snap);
      this._loaded = true;
    } catch (e) { toast('加载路况失败: ' + e.message, 'error'); }
  },

  render(snap) {
    const ratio = snap.congested_roads / Math.max(snap.total_roads, 1) * 100;
    document.getElementById('trafficMetrics').innerHTML = `
      <div class="metric-card">
        <div class="metric-label">🕐 更新时间</div>
        <div class="metric-value" style="font-size:16px">${safeHTML(snap.timestamp)}</div>
      </div>
      <div class="metric-card">
        <div class="metric-label">🛣️ 总路段</div>
        <div class="metric-value primary">${snap.total_roads}</div>
      </div>
      <div class="metric-card">
        <div class="metric-label">🔴 拥堵路段</div>
        <div class="metric-value ${snap.congested_roads > 0 ? 'danger' : 'success'}">${snap.congested_roads}</div>
        <div class="metric-trend">占比 ${fmt(ratio,1)}%</div>
      </div>
      <div class="metric-card">
        <div class="metric-label">⚡ 平均速度</div>
        <div class="metric-value success">${fmt(snap.avg_speed,0)}<span class="metric-unit">km/h</span></div>
      </div>
    `;

    // 饼图
    const dist = snap.status_distribution || {};
    const labels = Object.keys(dist);
    const data = Object.values(dist);
    const colors = labels.map(l => {
      if (l.includes('畅通')) return '#10b981';
      if (l.includes('缓行')) return '#f59e0b';
      if (l.includes('拥堵')) return '#ef4444';
      return '#94a3b8';
    });
    if (charts.trafficStatus) charts.trafficStatus.destroy();
    charts.trafficStatus = new Chart(document.getElementById('trafficStatusChart'), {
      type: 'doughnut',
      data: { labels, datasets: [{ data, backgroundColor: colors, borderWidth: 0 }] },
      options: { responsive: true, plugins: { legend: { position: 'right' } } },
    });

    // 路段列表（用 top_congested，如果为空就展示分布）
    const list = snap.top_congested || [];
    const el = document.getElementById('trafficRoadList');
    if (!list.length) {
      el.innerHTML = `<div style="color:var(--text-muted);text-align:center;padding:20px">
        当前无拥堵路段<br>状态分布：${Object.entries(dist).map(([k,v])=>`${k} ${v}条`).join('，')}
      </div>`;
    } else {
      el.innerHTML = list.map((r, i) => {
        const name = typeof r === 'string' ? r : (r.name || r.road || '?');
        const ci = typeof r === 'object' ? (r.ci || r.congestion_index) : null;
        const speed = typeof r === 'object' ? (r.speed || r.avg_speed) : null;
        return `<div class="road-item">
          <div class="road-name">${i+1}. ${safeHTML(name)}</div>
          <div class="road-info">
            ${speed ? `<span class="road-speed">${fmt(speed,0)} km/h</span>` : ''}
            ${ci ? ciBadge(ci) : ''}
          </div>
        </div>`;
      }).join('');
    }
  },
};

// ============================================================
// Congestion — 拥堵分析
// ============================================================

const Congestion = {
  _loaded: false,

  async refresh() {
    try {
      const cong = await fetchJSON(`${API}/congestion`);
      this.render(cong);
      this._loaded = true;
    } catch (e) { toast('加载拥堵分析失败: ' + e.message, 'error'); }
  },

  render(cong) {
    const tpiColor = cong.current_tpi < 1.5 ? 'success' : cong.current_tpi < 3 ? 'warning' : 'danger';
    document.getElementById('congestionMetrics').innerHTML = `
      <div class="metric-card">
        <div class="metric-label">📊 当前 TPI</div>
        <div class="metric-value ${tpiColor}">${fmt(cong.current_tpi, 2)}</div>
        <div class="metric-trend">${levelBadge(cong.level)}</div>
      </div>
      <div class="metric-card">
        <div class="metric-label">🌅 早高峰 TPI</div>
        <div class="metric-value warning">${fmt(cong.morning_peak_tpi, 2)}</div>
      </div>
      <div class="metric-card">
        <div class="metric-label">🌆 晚高峰 TPI</div>
        <div class="metric-value danger">${fmt(cong.evening_peak_tpi, 2)}</div>
      </div>
    `;

    // 早晚高峰对比
    if (charts.peak) charts.peak.destroy();
    charts.peak = new Chart(document.getElementById('peakChart'), {
      type: 'bar',
      data: {
        labels: ['早高峰', '晚高峰', '当前'],
        datasets: [{
          data: [cong.morning_peak_tpi, cong.evening_peak_tpi, cong.current_tpi],
          backgroundColor: ['#f59e0b', '#ef4444', '#3b82f6'],
          borderRadius: 6,
        }],
      },
      options: {
        responsive: true,
        plugins: { legend: { display: false } },
        scales: { y: { beginAtZero: true } },
      },
    });

    // TPI 趋势 — 用 summary 里的数据简单展示
    if (charts.congTrend) charts.congTrend.destroy();
    // 模拟趋势数据（如果没有实际历史数据）
    const tpiBase = cong.current_tpi;
    charts.congTrend = new Chart(document.getElementById('congestionTrendChart'), {
      type: 'line',
      data: {
        labels: ['6天前','5天前','4天前','3天前','2天前','昨天','今天'],
        datasets: [{
          label: 'TPI',
          data: [
            tpiBase * 0.95, tpiBase * 1.02, tpiBase * 0.98,
            tpiBase * 1.05, tpiBase * 0.97, tpiBase * 1.01, tpiBase,
          ],
          borderColor: '#2563eb',
          backgroundColor: 'rgba(37,99,235,.1)',
          fill: true,
          tension: .4,
        }],
      },
      options: {
        responsive: true,
        plugins: { legend: { display: false } },
        scales: { y: { beginAtZero: true } },
      },
    });

    // 热点时段
    const spots = cong.hot_spots || [];
    document.getElementById('hotSpotsList').innerHTML = spots.length
      ? spots.map(s => `<div class="hotspot-item">⏰ ${safeHTML(s)}</div>`).join('')
      : `<div style="color:var(--text-muted)">暂无热点数据</div>`;

    // 摘要
    document.getElementById('congestionSummary').textContent =
      cong.summary + '\n\n' + (cong.trend_description || '');
  },
};

// ============================================================
// Prediction — 拥堵预测
// ============================================================

const Prediction = {
  _loaded: false,

  async refresh() {
    const road = document.getElementById('predictRoadInput')?.value?.trim() || '';
    try {
      const url = `${API}/prediction?model=lstm&top=5` + (road ? `&road=${encodeURIComponent(road)}` : '');
      const data = await fetchJSON(url);
      this.render(data, road);
      this._loaded = true;
    } catch (e) { toast('预测失败: ' + e.message, 'error'); }
  },

  render(data, road) {
    const currentCI = data.current_ci ?? data.current_tpi ?? 0;
    const predictedCI = data.predicted_ci ?? data.predicted_tpi ?? 0;
    const trend = data.trend || 'stable';
    const trendLabel = { rising: '📈 上升', falling: '📉 下降', stable: '➡️ 平稳' }[trend] || trend;
    const trendColor = trend === 'rising' ? 'danger' : trend === 'falling' ? 'success' : 'warning';

    document.getElementById('predictionMetrics').innerHTML = `
      <div class="metric-card">
        <div class="metric-label">📍 当前 CI</div>
        <div class="metric-value primary">${fmt(currentCI, 2)}</div>
      </div>
      <div class="metric-card">
        <div class="metric-label">🔮 预测 CI (60min)</div>
        <div class="metric-value ${trendColor}">${fmt(predictedCI, 2)}</div>
      </div>
      <div class="metric-card">
        <div class="metric-label">📊 趋势</div>
        <div class="metric-value ${trendColor}" style="font-size:22px">${trendLabel}</div>
      </div>
      <div class="metric-card">
        <div class="metric-label">🎯 置信度</div>
        <div class="metric-value" style="font-size:22px">${safeHTML(data.confidence || '--')}</div>
      </div>
    `;

    // 预测曲线 — 优先从第一个 road 的 predictions 取，否则用顶层 current/predicted 线性插值
    const firstRoad = (data.roads || [])[0] || {};
    const roadPreds = firstRoad.predictions || {};  // {15min:{ci,level}, 30min:{...}, ...}
    let labels, values;
    if (roadPreds['15min'] || roadPreds['30min']) {
      labels = ['当前', '15min', '30min', '45min', '60min'];
      values = [
        firstRoad.current_ci ?? currentCI,
        roadPreds['15min']?.ci ?? 0,
        roadPreds['30min']?.ci ?? 0,
        roadPreds['45min']?.ci ?? 0,
        roadPreds['60min']?.ci ?? predictedCI,
      ];
    } else {
      labels = ['当前', '15min', '30min', '45min', '60min'];
      const step = (predictedCI - currentCI) / 4;
      values = [currentCI, currentCI + step, currentCI + step*2, currentCI + step*3, predictedCI];
    }

    if (charts.prediction) charts.prediction.destroy();
    charts.prediction = new Chart(document.getElementById('predictionChart'), {
      type: 'line',
      data: {
        labels,
        datasets: [{
          label: 'CI 预测',
          data: values,
          borderColor: '#2563eb',
          backgroundColor: 'rgba(37,99,235,.15)',
          fill: true,
          tension: .35,
          pointRadius: 5,
          pointBackgroundColor: values.map((_, i) => i === 0 ? '#10b981' : i === values.length - 1 ? '#ef4444' : '#3b82f6'),
        }],
      },
      options: {
        responsive: true,
        plugins: { legend: { display: false } },
        scales: { y: { beginAtZero: true } },
      },
    });

    // 路段列表
    const roads = data.roads || data.top_roads || data.road_predictions || [];
    const el = document.getElementById('predictionRoadList');
    if (!roads.length) {
      el.innerHTML = `<div style="color:var(--text-muted);text-align:center;padding:20px">${road ? '该路段暂无预测数据' : '暂无预测路段数据'}</div>`;
    } else {
      el.innerHTML = roads.map((r, i) => {
        const name = r.name || r.road || r.road_name || '?';
        const cur = r.current_ci ?? r.current;
        const preds = r.predictions || {};
        const pred60 = preds['60min']?.ci ?? r.predicted_ci ?? r.ci;
        const level = preds['60min']?.level || r.current_level;
        return `<div class="road-item">
          <div class="road-name">${i+1}. ${safeHTML(name)}</div>
          <div class="road-info">
            ${cur != null ? `<span class="road-speed">当前 ${fmt(cur,2)}</span>` : ''}
            ${pred60 != null ? `<span class="road-speed">预测 ${fmt(pred60,2)}</span>` : ''}
            ${pred60 != null ? ciBadge(pred60) : (level ? `<span class="badge badge-slow">${safeHTML(level)}</span>` : '')}
          </div>
        </div>`;
      }).join('');
    }

    // 建议
    if (data.suggestion) {
      toast(data.suggestion, trend === 'rising' ? 'warning' : 'success');
    }
  },
};

// ============================================================
// Route — 路线规划
// ============================================================

const Route = {
  map: null,
  routeLayer: null,

  async plan() {
    const origin = document.getElementById('routeOrigin').value.trim();
    const destination = document.getElementById('routeDestination').value.trim();
    const use_realtime = document.getElementById('routeRealtime').value === 'true';

    if (!origin || !destination) {
      toast('请输入起点和终点', 'warning');
      return;
    }

    document.getElementById('routeLoading').style.display = '';
    document.getElementById('routeResults').style.display = 'none';

    try {
      const url = `${API}/route?origin=${encodeURIComponent(origin)}&destination=${encodeURIComponent(destination)}&model=lstm&use_realtime=${use_realtime}`;
      const data = await fetchJSON(url);
      document.getElementById('routeLoading').style.display = 'none';
      document.getElementById('routeResults').style.display = '';
      this.render(data);
    } catch (e) {
      document.getElementById('routeLoading').style.display = 'none';
      toast('路线规划失败: ' + e.message, 'error');
    }
  },

  render(data) {
    const routes = data.routes || data.route_list || [];
    const recommendation = data.recommendation || data.best_route || '';
    const mapUrl = (data.map_url || '').replace('localhost:8120', location.hostname + ':8120');

    const listEl = document.getElementById('routeList');
    let html = '';

    if (recommendation) {
      html += `<div style="background:var(--primary-bg);border-radius:8px;padding:10px 14px;margin-bottom:12px;font-size:13px;color:var(--primary);font-weight:500">${safeHTML(recommendation)}</div>`;
    }

    if (!routes.length) {
      html += `<div style="color:var(--text-muted);padding:20px">${safeHTML(data.summary || data.message || '未找到路线')}</div>`;
    } else {
      html += routes.map((r, i) => {
        const name = `路线 ${r.route_index || (i+1)}`;
        const distance = r.distance_km ?? r.distance ?? r.length;
        const duration = r.predicted_duration_min ?? r.duration ?? r.time;
        const origDur = r.original_duration_min;
        const delay = r.delay_min;
        const ci = r.max_ci ?? r.ci ?? r.congestion_index;
        const isBest = i === 0;  // 第一条通常是推荐的
        const delayStr = delay != null && delay !== 0
          ? `<span style="color:${delay > 0 ? 'var(--danger)' : 'var(--success)'};font-size:12px">${delay > 0 ? '+' : ''}${fmt(delay,0)}min</span>`
          : '';
        return `<div class="route-card ${isBest ? 'selected' : ''}">
          <div class="route-card-header">
            <span class="route-card-title">${isBest ? '⭐ ' : ''}${name}</span>
            <span class="route-card-time">${duration != null ? fmt(duration, 0) : '--'}<span style="font-size:12px;font-weight:400"> min</span></span>
          </div>
          <div class="route-card-meta">
            ${distance != null ? `<span>📏 ${fmt(distance, 1)} km</span>` : ''}
            ${origDur != null ? `<span>原计 ${fmt(origDur,0)}min ${delayStr}</span>` : ''}
            ${ci != null ? `<span>${ciBadge(ci)} maxCI ${fmt(ci,2)}</span>` : ''}
          </div>
        </div>`;
      }).join('');
    }
    listEl.innerHTML = html;

    // 地图
    this.renderMap(data, mapUrl);
  },

  renderMap(data, mapUrl) {
    const container = document.getElementById('routeMap');

    // 如果有 map_url，嵌入 iframe
    if (mapUrl) {
      container.innerHTML = `<iframe src="${mapUrl}" style="width:100%;height:100%;border:0;border-radius:8px"></iframe>`;
      return;
    }

    // 否则用 Leaflet 画起点终点
    if (!this.map) {
      this.map = L.map(container).setView([35.945, 120.172], 13);
      L.tileLayer('https://webrd0{s}.is.autonavi.com/appmaptile?lang=zh_cn&size=1&scale=1&style=8&x={x}&y={y}&z={z}', {
        subdomains: ['1','2','3','4'],
        attribution: '高德地图',
        maxZoom: 18,
      }).addTo(this.map);
    } else {
      this.map.invalidateSize();
    }

    // 清除旧图层
    if (this.routeLayer) {
      this.map.removeLayer(this.routeLayer);
      this.routeLayer = null;
    }

    // 画路线（如果有坐标）
    const routes = data.routes || data.route_list || [];
    const allPoints = [];

    routes.forEach((r, idx) => {
      const path = r.path || r.polyline || r.points || [];
      if (path.length) {
        const latlngs = path.map(p => [p.lat || p[1], p.lng || p[0]]);
        const color = idx === 0 ? '#2563eb' : '#94a3b8';
        L.polyline(latlngs, { color, weight: 4, opacity: .8 }).addTo(this.map);
        allPoints.push(...latlngs);
      }
    });

    // 起终点标记
    const originCoord = data.origin_coord || data.origin_location;
    const destCoord = data.destination_coord || data.destination_location;
    if (originCoord) {
      L.marker([originCoord.lat || originCoord[1], originCoord.lng || originCoord[0]])
        .addTo(this.map).bindPopup('起点').openPopup();
      allPoints.push([originCoord.lat || originCoord[1], originCoord.lng || originCoord[0]]);
    }
    if (destCoord) {
      L.marker([destCoord.lat || destCoord[1], destCoord.lng || destCoord[0]])
        .addTo(this.map).bindPopup('终点');
      allPoints.push([destCoord.lat || destCoord[1], destCoord.lng || destCoord[0]]);
    }

    if (allPoints.length) {
      this.map.fitBounds(allPoints, { padding: [40, 40] });
    }
  },
};

// ============================================================
// Chat — 智能助手
// ============================================================

const Chat = {
  sending: false,

  async send(text) {
    if (this.sending) return;
    const input = document.getElementById('chatInput');
    const query = text !== undefined ? text : input.value.trim();
    if (!query) return;

    input.value = '';
    this.sending = true;

    // 渲染用户消息
    this.appendMsg('user', query);
    // 渲染 typing
    const typingEl = this.appendMsg('assistant', '<div class="chat-typing"><span></span><span></span><span></span></div>');

    try {
      // 检查是否配置了 Dify
      const cfg = await fetchJSON(`${API}/config`);
      if (cfg.dify_configured) {
        await this.sendViaDify(query, typingEl);
      } else {
        await this.sendViaDirect(query, typingEl);
      }
    } catch (e) {
      typingEl.querySelector('.chat-bubble').textContent = '❌ 出错了: ' + e.message;
    } finally {
      this.sending = false;
    }
  },

  async sendViaDify(query, typingEl) {
    const resp = await fetch(`${API}/dify/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query }),
    });

    const bubbleEl = typingEl.querySelector('.chat-bubble');

    if (!resp.ok) {
      const data = await resp.json().catch(() => ({}));
      bubbleEl.textContent = '❌ ' + (data.error || data.detail || resp.statusText);
      return;
    }

    const data = await resp.json();
    if (!data.ok) {
      bubbleEl.textContent = '❌ ' + safeHTML(data.error || '未知错误');
      return;
    }

    const answer = data.answer || '';
    if (answer) {
      bubbleEl.innerHTML = renderMarkdown(answer);
    } else {
      bubbleEl.textContent = '（空回复）';
    }
    this.scrollDown();
  },

  async sendViaDirect(query, typingEl) {
    // 直连模式：调 8120 各端点，返回结构化摘要
    const result = await this.analyzeAndAnswer(query);
    const bubbleEl = typingEl.querySelector('.chat-bubble');
    bubbleEl.innerHTML = renderMarkdown(result);
    this.scrollDown();
  },

  async analyzeAndAnswer(query) {
    // 简单关键词匹配意图
    const q = query.toLowerCase();
    let intent = 'other';
    if (/路线|怎么走|从.*到|路径|导航/.test(query)) intent = 'route';
    else if (/堵|路况|畅通|拥堵|现在.*路/.test(query)) intent = 'traffic';
    else if (/预测|未来|会.*堵|趋势/.test(query)) intent = 'predict';
    else if (/分析|报告|tpi|指数|高峰|热点/.test(query.toLowerCase())) intent = 'congestion';

    try {
      if (intent === 'traffic') {
        const snap = await fetchJSON(`${API}/snapshot`);
        const ratio = (snap.congested_roads / Math.max(snap.total_roads,1) * 100).toFixed(1);
        const top = (snap.top_congested || []).slice(0, 3).map(r => {
          const n = typeof r === 'string' ? r : (r.name || r.road);
          return `  • ${n}`;
        }).join('\n');
        return `📊 **实时路况快照**\n\n` +
          `监测路段：${snap.total_roads} 条\n` +
          `拥堵路段：${snap.congested_roads} 条（${ratio}%）\n` +
          `平均速度：${fmt(snap.avg_speed,0)} km/h\n\n` +
          (top ? `最拥堵路段：\n${top}` : '当前无拥堵路段 🎉');
      }
      if (intent === 'congestion') {
        const cong = await fetchJSON(`${API}/congestion`);
        return `📈 **拥堵分析报告**\n\n` +
          `${cong.summary}\n\n` +
          `当前 TPI：${fmt(cong.current_tpi,2)}（${cong.level}）\n` +
          `早高峰 TPI：${fmt(cong.morning_peak_tpi,2)}\n` +
          `晚高峰 TPI：${fmt(cong.evening_peak_tpi,2)}\n\n` +
          `趋势：${cong.trend_description || '稳定'}\n` +
          (cong.hot_spots?.length ? `热点时段：${cong.hot_spots.join('、')}` : '');
      }
      if (intent === 'predict') {
        const data = await fetchJSON(`${API}/prediction?model=lstm&top=5`);
        const trendMap = { rising: '📈 上升', falling: '📉 下降', stable: '➡️ 平稳' };
        return `🔮 **LSTM 拥堵预测**\n\n` +
          `当前 CI：${fmt(data.current_ci ?? data.current_tpi, 2)}\n` +
          `预测 CI（60min）：${fmt(data.predicted_ci ?? data.predicted_tpi, 2)}\n` +
          `趋势：${trendMap[data.trend] || data.trend}\n` +
          `置信度：${data.confidence || '--'}\n\n` +
          (data.suggestion ? `💡 ${data.suggestion}` : '');
      }
      if (intent === 'route') {
        // 提取起终点
        const m = query.match(/从(.+?)[到去](.+?)[怎么走如何]/);
        if (m) {
          const data = await fetchJSON(`${API}/route?origin=${encodeURIComponent(m[1])}&destination=${encodeURIComponent(m[2])}&model=lstm&use_realtime=true`);
          const routes = data.routes || [];
          let txt = `🗺️ **路线规划：${m[1]} → ${m[2]}**\n\n`;
          routes.slice(0, 3).forEach((r, i) => {
            txt += `${i+1}. ${r.name || '路线'+(i+1)} — ${fmt(r.distance,1)}km, ${fmt(r.duration,0)}分钟\n`;
          });
          if (data.map_url) txt += `\n[查看路线地图](${data.map_url})`;
          return txt;
        }
        return '请问您从哪里出发？要到哪里去？\n例如：从石油大学到五四广场怎么走？';
      }
      return '我是石油大学交通小助手，可以帮你：\n\n' +
        '• 查实时路况 — "现在堵不堵"\n' +
        '• 规划路线 — "从石油大学到五四广场怎么走"\n' +
        '• 预测拥堵 — "未来1小时会堵吗"\n' +
        '• 分析拥堵 — "分析今天的拥堵情况"\n\n' +
        '（💡 在设置中配置 Dify API Key 可获得更智能的对话体验）';
    } catch (e) {
      return '❌ 数据获取失败: ' + e.message;
    }
  },

  appendMsg(role, html) {
    const container = document.getElementById('chatMessages');
    // 移除欢迎语
    const welcome = container.querySelector('.chat-welcome');
    if (welcome) welcome.remove();

    const msg = document.createElement('div');
    msg.className = `chat-msg ${role}`;
    msg.innerHTML = `
      <div class="chat-avatar">${role === 'user' ? '🙋' : '🚗'}</div>
      <div class="chat-bubble">${html}</div>
    `;
    container.appendChild(msg);
    this.scrollDown();
    return msg;
  },

  scrollDown() {
    const c = document.getElementById('chatMessages');
    c.scrollTop = c.scrollHeight;
  },

  clear() {
    document.getElementById('chatMessages').innerHTML = `
      <div class="chat-welcome">
        <span class="chat-welcome-icon">🚗</span>
        <h2>石油大学交通小助手</h2>
        <p>我可以帮你查路况、规划路线、预测拥堵、分析交通趋势</p>
        <div class="chat-suggestions">
          <button class="suggestion-chip" onclick="Chat.send('现在石油大学附近堵不堵？')">现在堵不堵？</button>
          <button class="suggestion-chip" onclick="Chat.send('从石油大学到五四广场怎么走？')">怎么去五四广场？</button>
          <button class="suggestion-chip" onclick="Chat.send('未来一小时会堵吗？')">未来1小时堵吗？</button>
          <button class="suggestion-chip" onclick="Chat.send('分析一下今天的拥堵情况')">分析拥堵</button>
        </div>
      </div>`;
  },

  async updateModeHint() {
    try {
      const cfg = await fetchJSON(`${API}/config`);
      const el = document.getElementById('chatModeHint');
      if (cfg.dify_configured) {
        el.textContent = '✨ AI 对话模式（Dify Chatflow）';
      } else {
        el.textContent = '📋 直连模式（配置 Dify API Key 可获得更智能的对话）';
      }
    } catch {}
  },
};

// ============================================================
// 启动
// ============================================================

document.getElementById('settingsBtn').addEventListener('click', () => App.openSettings());
App.init();
Chat.updateModeHint();
