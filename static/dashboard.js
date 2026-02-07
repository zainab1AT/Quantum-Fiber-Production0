/**
 * FiberLab Dashboard — Two-screen layout
 * Screen 1: Input form
 * Screen 2: Results (3 scenarios)
 */

const API = '';
const $ = (s) => document.querySelector(s);
const $$ = (s) => document.querySelectorAll(s);

let currentData = null;

// ─────────── Init ───────────
function init() {
  initBtnGroups();
  initSliders();
  initButtons();
  checkHealth();
}

// ─────────── Screen switching ───────────
function showScreen(id) {
  $$('.screen').forEach(s => s.classList.remove('screen--active'));
  const screen = $(`#${id}`);
  if (screen) {
    screen.classList.add('screen--active');
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }
}

// ─────────── Button Groups ───────────
function initBtnGroups() {
  $$('.btn-group').forEach(group => {
    group.querySelectorAll('.btn-opt').forEach(btn => {
      btn.addEventListener('click', () => {
        group.querySelectorAll('.btn-opt').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        updateSmartHint();
      });
    });
  });
}

function getGroupValue(name) {
  const group = $(`.btn-group[data-name="${name}"]`);
  if (!group) return '';
  const active = group.querySelector('.btn-opt.active');
  return active ? active.dataset.value : '';
}

// ─────────── Sliders ───────────
function initSliders() {
  const jift = $('#jiftRatio');
  const jiftVal = $('#jiftVal');
  if (jift && jiftVal) {
    jift.addEventListener('input', () => {
      jiftVal.textContent = jift.value + '%';
      updateSmartHint();
    });
  }

  const budget = $('#budget');
  const budgetVal = $('#budgetVal');
  if (budget && budgetVal) {
    budget.addEventListener('input', () => {
      budgetVal.textContent = '$' + budget.value;
    });
  }

  const jiftAmount = $('#jiftAmount');
  const jiftAmtVal = $('#jiftAmtVal');
  if (jiftAmount && jiftAmtVal) {
    const updateAmt = () => {
      const v = parseFloat(jiftAmount.value || '0');
      jiftAmtVal.textContent = (isFinite(v) ? v : 0) + ' kg';
    };
    jiftAmount.addEventListener('input', updateAmt);
    updateAmt();
  }

  const moist = $('#jiftMoisture');
  const moistVal = $('#moistureVal');
  if (moist && moistVal) {
    moist.addEventListener('input', () => {
      moistVal.textContent = moist.value + '%';
    });
  }
}

// ─────────── Smart Hint ───────────
function updateSmartHint() {
  const hint = $('#smartHint');
  if (!hint) return;

  const softness = getGroupValue('softness');
  const yarnType = getGroupValue('yarnType');
  const jift = parseInt($('#jiftRatio')?.value || 55);
  const spin = $('#spinMethod')?.value || 'ring';

  const tips = [];

  if (softness === 'high' && jift > 50) {
    tips.push('High softness + high jift ratio: system will reduce jift and increase cotton blend.');
  }
  if (spin === 'ring' && jift > 55) {
    tips.push('Ring spinning works best with jift below 55%. Consider Rotor for higher ratios.');
  }
  if (yarnType === 'fine' && jift > 45) {
    tips.push('Fine yarn needs longer fibers. Jift ratio will be adjusted down automatically.');
  }
  if (yarnType === 'coarse') {
    tips.push('Coarse yarn is more tolerant of higher jift ratios.');
  }

  if (tips.length === 0) {
    hint.textContent = 'System will generate 3 optimized scenarios based on your parameters.';
  } else {
    hint.innerHTML = tips.map(t => '<div style="margin-bottom:4px">\u2192 ' + t + '</div>').join('');
  }
}

// ─────────── API ───────────
async function api(endpoint, method, body) {
  const opts = { method: method || 'GET', headers: { 'Content-Type': 'application/json' } };
  if (body) opts.body = JSON.stringify(body);
  const res = await fetch(API + endpoint, opts);
  if (!res.ok) {
    const err = await res.text();
    throw new Error('Error ' + res.status + ': ' + err);
  }
  return res.json();
}

// ─────────── Buttons ───────────
function initButtons() {
  $('#btnRun')?.addEventListener('click', runScenarios);

  $('#btnBack')?.addEventListener('click', function () {
    showScreen('screenInput');
  });

  $('#btnHealth')?.addEventListener('click', async function () {
    try {
      const data = await api('/api/health');
      alert(
        'System OK\n\n' +
        'Engine: Ready\n' +
        'Dataset: ' + (data.ai?.n_samples || '-') + ' samples\n' +
        'Model trained: ' + (data.ai?.trained ? 'Yes' : 'No')
      );
    } catch (e) {
      alert('System not reachable: ' + e.message);
    }
  });
}

// ─────────── Run Scenarios ───────────
async function runScenarios() {
  const btn = $('#btnRun');
  btn.classList.add('loading');
  btn.disabled = true;
  btn.textContent = 'Calculating...';

  const body = {
    yarn_type: getGroupValue('yarnType') || 'medium',
    tensile_target: getGroupValue('tensileTarget') || 'medium',
    softness: getGroupValue('softness') || 'medium',
    spinning_method: $('#spinMethod')?.value || 'ring',
    jift_ratio: parseFloat($('#jiftRatio')?.value || 55),
    budget_per_kg: parseFloat($('#budget')?.value || 4),
    bleaching_allowed: getGroupValue('bleaching') === 'yes',
    jift_amount_kg: parseFloat($('#jiftAmount')?.value || 0),
    jift_moisture_pct: parseFloat($('#jiftMoisture')?.value || 55),
  };

  try {
    const data = await api('/api/scenarios', 'POST', body);
    currentData = data;

    // Build summary chips
    renderInputSummary(body);
    renderCelluloseExtraction(data);

    // Switch to results screen
    showScreen('screenResults');

    // Render results
    renderScenarios(data);
    renderCharts(data);
    renderAltSources(data);
  } catch (err) {
    alert('Error: ' + err.message);
  } finally {
    btn.classList.remove('loading');
    btn.disabled = false;
    btn.textContent = 'Find Best Recipes';
  }
}

// ─────────── Input Summary Chips ───────────
function renderInputSummary(body) {
  const el = $('#inputSummary');
  if (!el) return;

  const labels = {
    yarn_type: 'Yarn',
    spinning_method: 'Spinning',
    softness: 'Softness',
    tensile_target: 'Strength',
  };
  const capitalize = s => s.charAt(0).toUpperCase() + s.slice(1);

  let html = '';
  html += '<span class="summary-chip">Jift: <strong>' + body.jift_ratio + '%</strong></span>';
  if ((body.jift_amount_kg || 0) > 0) {
    html += '<span class="summary-chip">Jift Amount: <strong>' + body.jift_amount_kg + ' kg</strong></span>';
    html += '<span class="summary-chip">Moisture: <strong>' + body.jift_moisture_pct + '%</strong></span>';
  }
  html += '<span class="summary-chip">Yarn: <strong>' + capitalize(body.yarn_type) + '</strong></span>';
  html += '<span class="summary-chip">Spinning: <strong>' + capitalize(body.spinning_method) + '</strong></span>';
  html += '<span class="summary-chip">Softness: <strong>' + capitalize(body.softness) + '</strong></span>';
  html += '<span class="summary-chip">Budget: <strong>$' + body.budget_per_kg + '/kg</strong></span>';
  html += '<span class="summary-chip">Bleach: <strong>' + (body.bleaching_allowed ? 'Yes' : 'No') + '</strong></span>';
  el.innerHTML = html;
}

// ─────────── Cellulose extraction panel ───────────
function renderCelluloseExtraction(data) {
  const panel = $('#cellulosePanel');
  if (!panel) return;

  const c = data?.cellulose_extraction;
  if (!c) {
    panel.style.display = 'none';
    panel.innerHTML = '';
    return;
  }

  const range = (arr) => Array.isArray(arr) && arr.length === 2 ? arr : [null, null];
  const [celMin, celMax] = range(c.cellulose_extractable_kg_range);
  const [celPctMin, celPctMax] = range(c.cellulose_in_dry_pct_range);
  const [effMin, effMax] = range(c.extraction_efficiency_pct_range);

  panel.style.display = '';
  panel.innerHTML =
    '<h2 class="panel__title">Cellulose from your Jift</h2>' +
    '<div class="cellulose-grid">' +
      '<div class="cellulose-kpi"><div class="cellulose-kpi__label">Raw jift</div><div class="cellulose-kpi__val">' + (c.raw_jift_kg || 0) + ' kg</div><div class="cellulose-kpi__sub">As received</div></div>' +
      '<div class="cellulose-kpi"><div class="cellulose-kpi__label">Moisture</div><div class="cellulose-kpi__val">' + (c.moisture_pct ?? '-') + '%</div><div class="cellulose-kpi__sub">Assumption</div></div>' +
      '<div class="cellulose-kpi"><div class="cellulose-kpi__label">Dry matter</div><div class="cellulose-kpi__val">' + (c.dry_matter_kg ?? '-') + ' kg</div><div class="cellulose-kpi__sub">' + (c.dry_matter_pct ?? '-') + '% solids</div></div>' +
      '<div class="cellulose-kpi"><div class="cellulose-kpi__label">Extractable cellulose</div><div class="cellulose-kpi__val">' + (c.cellulose_extractable_kg_mid ?? '-') + ' kg</div><div class="cellulose-kpi__sub">Range: ' + (celMin ?? '-') + '–' + (celMax ?? '-') + ' kg</div></div>' +
    '</div>' +
    '<div style="margin-top:10px;font-size:12px;color:var(--text-secondary);line-height:1.6">' +
      '<strong>Assumptions (dry basis):</strong> cellulose ' + (c.cellulose_in_dry_pct_mid ?? '-') + '% (range ' + (celPctMin ?? '-') + '–' + (celPctMax ?? '-') + '%), ' +
      'recovery ' + (c.extraction_efficiency_pct_mid ?? '-') + '% (range ' + (effMin ?? '-') + '–' + (effMax ?? '-') + '%). ' +
      '<span style="color:var(--muted)">Mid yield ≈ ' + (c.yield_pct_mid ?? '-') + '% of raw jift.</span>' +
    '</div>';
}

// ─────────── Render Scenarios ───────────
function renderScenarios(data) {
  const scenarios = data.scenarios || [];
  const el = $('#resultContent');

  let html = '<div class="scenarios-grid">';
  scenarios.forEach(function (s, i) {
    var letter = ['A', 'B', 'C'][i];
    var colorClass = 'scenario-card--' + s.color;
    html += '<div class="scenario-card ' + colorClass + '" onclick="showDetail(' + i + ')">' +
      '<div class="scenario-card__header">' +
        '<div class="scenario-card__badge">' + letter + '</div>' +
        '<div class="scenario-card__title">' + s.label + '</div>' +
        '<div class="scenario-card__score">' + s.quality_score + 'pts</div>' +
      '</div>' +
      '<div class="scenario-card__body">' +
        renderBlendBars(s.blend) +
        '<div class="metrics-grid">' +
          '<div class="metric"><div class="metric__label">Strength</div><div class="metric__val ' + metricClass(s.predictions.tensile_strength_mpa, 20, 30) + '">' + s.predictions.tenacity_cn_tex + ' cN/tex</div></div>' +
          '<div class="metric"><div class="metric__label">Elongation</div><div class="metric__val ' + metricClass(s.predictions.elongation_pct, 8, 14) + '">' + round(s.predictions.elongation_pct, 1) + '%</div></div>' +
          '<div class="metric"><div class="metric__label">Processing Cost</div><div class="metric__val">$' + round(s.predictions.cost_per_kg, 2) + '/kg</div></div>' +
        '</div>' +
        '<div style="text-align:center;margin-top:12px;font-size:11.5px;color:var(--muted);font-weight:600">Click for details</div>' +
      '</div>' +
    '</div>';
  });
  html += '</div>';
  html += '<div id="scenarioDetail"></div>';
  el.innerHTML = html;
}

function renderBlendBars(blend) {
  return '<div class="blend-bars">' +
    '<div class="blend-bar">' +
      '<span class="blend-bar__label">Jift</span>' +
      '<div class="blend-bar__track"><div class="blend-bar__fill blend-bar__fill--jift" style="width:' + blend.jift_pct + '%"></div></div>' +
      '<span class="blend-bar__val">' + blend.jift_pct + '%</span>' +
    '</div>' +
    '<div class="blend-bar">' +
      '<span class="blend-bar__label">Cotton</span>' +
      '<div class="blend-bar__track"><div class="blend-bar__fill blend-bar__fill--cotton" style="width:' + blend.cotton_pct + '%"></div></div>' +
      '<span class="blend-bar__val">' + blend.cotton_pct + '%</span>' +
    '</div>' +
    '<div class="blend-bar">' +
      '<span class="blend-bar__label">' + blend.secondary_fiber + '</span>' +
      '<div class="blend-bar__track"><div class="blend-bar__fill blend-bar__fill--other" style="width:' + blend.secondary_pct + '%"></div></div>' +
      '<span class="blend-bar__val">' + blend.secondary_pct + '%</span>' +
    '</div>' +
  '</div>';
}

function metricClass(val, bad, good) {
  if (val >= good) return 'metric__val--good';
  if (val >= bad) return 'metric__val--warn';
  return 'metric__val--bad';
}

function round(v, d) {
  return Number(v).toFixed(d);
}

// ─────────── Show Detail ───────────
function showDetail(idx) {
  if (!currentData) return;
  var s = currentData.scenarios[idx];
  var letter = ['A', 'B', 'C'][idx];
  var el = $('#scenarioDetail');
  var badgeColor = s.color === 'blue' ? 'var(--blue)' : s.color === 'green' ? 'var(--green)' : 'var(--amber)';

  var stepsHtml = '';
  s.processing.steps.forEach(function (st) {
    stepsHtml += '<li class="step-item"><div class="step-num">' + st.step + '</div><div class="step-info"><div class="step-name">' + st.name + '</div><div class="step-detail">' + st.detail + '</div></div></li>';
  });

  var risksHtml = '';
  s.risks.forEach(function (r) {
    risksHtml += '<li class="risk-item"><div class="risk-item__title">' + r.risk + '</div><div class="risk-item__fix">' + r.mitigation + '</div></li>';
  });

  var html = '<div class="scenario-detail">' +
    '<div class="scenario-detail__header">' +
      '<div class="scenario-card__badge" style="background:' + badgeColor + '">' + letter + '</div>' +
      '<strong>' + s.label + '</strong>' +
      '<span style="color:var(--muted);font-size:13px">Detailed View</span>' +
      '<button class="scenario-detail__close" onclick="closeDetail()">&#10005;</button>' +
    '</div>' +
    '<div class="scenario-detail__body">' +
      '<div class="detail-grid">' +
        '<div>' +
          '<h3 class="panel__subtitle">Processing Steps</h3>' +
          '<ul class="steps-list">' + stepsHtml + '</ul>' +
          '<h3 class="panel__subtitle">Process Parameters</h3>' +
          '<table style="width:100%;font-size:13px;border-collapse:collapse">' +
            '<tr><td style="padding:6px 0;color:var(--text-secondary)">Temperature</td><td style="font-weight:700;text-align:right">' + s.processing.temperature_c + '°C</td></tr>' +
            '<tr><td style="padding:6px 0;color:var(--text-secondary)">NaOH</td><td style="font-weight:700;text-align:right">' + s.processing.naoh_pct + '%</td></tr>' +
            '<tr><td style="padding:6px 0;color:var(--text-secondary)">Spinning</td><td style="font-weight:700;text-align:right">' + s.processing.spinning_method + '</td></tr>' +
            '<tr><td style="padding:6px 0;color:var(--text-secondary)">Draw Ratio</td><td style="font-weight:700;text-align:right">' + s.processing.draw_ratio + '</td></tr>' +
            '<tr><td style="padding:6px 0;color:var(--text-secondary)">Tension</td><td style="font-weight:700;text-align:right">' + s.processing.tension_n + ' N</td></tr>' +
            '<tr><td style="padding:6px 0;color:var(--text-secondary)">Bleaching</td><td style="font-weight:700;text-align:right">' + (s.processing.bleaching ? 'Yes' : 'No') + '</td></tr>' +
          '</table>' +
        '</div>' +
        '<div>' +
          '<h3 class="panel__subtitle">Quality Predictions</h3>' +
          '<div class="metrics-grid" style="margin-bottom:16px">' +
            '<div class="metric"><div class="metric__label">Tenacity</div><div class="metric__val">' + s.predictions.tenacity_cn_tex + ' cN/tex</div></div>' +
            '<div class="metric"><div class="metric__label">Elongation</div><div class="metric__val">' + round(s.predictions.elongation_pct, 1) + '%</div></div>' +
            '<div class="metric"><div class="metric__label">Uniformity CV</div><div class="metric__val">' + s.predictions.uniformity_cv_pct + '%</div></div>' +
            '<div class="metric"><div class="metric__label">Spinnability</div><div class="metric__val ' + (s.predictions.spinnability === 'High' ? 'metric__val--good' : s.predictions.spinnability === 'Medium' ? 'metric__val--warn' : 'metric__val--bad') + '">' + s.predictions.spinnability + '</div></div>' +
            '<div class="metric"><div class="metric__label">Processing Cost</div><div class="metric__val">$' + round(s.predictions.cost_per_kg, 2) + '/kg</div></div>' +
            '<div class="metric"><div class="metric__label">Sustainability</div><div class="metric__val metric__val--good">' + round(s.predictions.sustainability_score, 0) + '/100</div></div>' +
          '</div>' +
          '<h3 class="panel__subtitle">Risks & Mitigations</h3>' +
          '<ul class="risks-list">' + risksHtml + '</ul>' +
          '<div style="margin-top:16px;font-size:12px;color:var(--muted);padding:10px;background:#f9fafb;border-radius:8px">' +
            'Confidence: <strong>' + s.confidence + '</strong> &middot; Quality Score: <strong>' + s.quality_score + '</strong>/100' +
          '</div>' +
        '</div>' +
      '</div>' +
    '</div>' +
  '</div>';

  el.innerHTML = html;
  el.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

function closeDetail() {
  var el = $('#scenarioDetail');
  if (el) el.innerHTML = '';
}

// ─────────── Charts ───────────
var radarChart = null;
var barChart = null;

function renderCharts(data) {
  var row = $('#chartsRow');
  if (!row) return;
  row.style.display = '';

  var scenarios = data.scenarios || [];
  var labels = scenarios.map(function (s) { return s.label; });
  var colors = scenarios.map(function (s) {
    return s.color === 'blue' ? '#2563eb' : s.color === 'green' ? '#16a34a' : '#d97706';
  });
  var bgColors = scenarios.map(function (s) {
    return s.color === 'blue' ? 'rgba(37,99,235,.15)' : s.color === 'green' ? 'rgba(22,163,74,.15)' : 'rgba(217,119,6,.15)';
  });

  Chart.defaults.color = '#6b7280';
  Chart.defaults.borderColor = '#e5e7eb';

  var radarCtx = $('#radarChart');
  if (radarChart) radarChart.destroy();
  radarChart = new Chart(radarCtx, {
    type: 'radar',
    data: {
      labels: ['Strength', 'Elongation', 'Uniformity', 'Cost Eff.', 'Sustainability'],
      datasets: scenarios.map(function (s, i) {
        return {
          label: s.label,
          data: [
            Math.min(100, s.predictions.tenacity_cn_tex * 3),
            Math.min(100, s.predictions.elongation_pct * 5),
            Math.min(100, (100 - s.predictions.uniformity_cv_pct) * 1.1),
            Math.max(0, 100 - s.predictions.cost_per_kg * 15),
            s.predictions.sustainability_score,
          ],
          borderColor: colors[i],
          backgroundColor: bgColors[i],
          pointBackgroundColor: colors[i],
          borderWidth: 2,
        };
      }),
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: { r: { min: 0, max: 100, ticks: { stepSize: 25, display: false } } },
      plugins: { legend: { position: 'bottom', labels: { boxWidth: 12, font: { size: 11 } } } },
    },
  });

  var barCtx = $('#barChart');
  if (barChart) barChart.destroy();
  barChart = new Chart(barCtx, {
    type: 'bar',
    data: {
      labels: labels,
      datasets: [
        {
          label: 'Quality Score',
          data: scenarios.map(function (s) { return s.quality_score; }),
          backgroundColor: colors.map(function (c) { return c + '33'; }),
          borderColor: colors,
          borderWidth: 2,
          yAxisID: 'y',
        },
        {
          label: 'Proc. Cost ($/kg)',
          data: scenarios.map(function (s) { return s.predictions.cost_per_kg; }),
          backgroundColor: 'rgba(156,163,175,.15)',
          borderColor: '#9ca3af',
          borderWidth: 2,
          yAxisID: 'y1',
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        y: { position: 'left', title: { display: true, text: 'Quality Score' }, min: 0 },
        y1: { position: 'right', title: { display: true, text: 'Cost ($/kg)' }, min: 0, grid: { drawOnChartArea: false } },
      },
      plugins: { legend: { position: 'bottom', labels: { boxWidth: 12, font: { size: 11 } } } },
    },
  });
}

// ─────────── Alt Sources ───────────
function renderAltSources(data) {
  var panel = $('#altPanel');
  var grid = $('#altGrid');
  if (!panel || !grid) return;

  var sources = data.alternative_sources || [];
  if (sources.length === 0) { panel.style.display = 'none'; return; }

  panel.style.display = '';
  grid.innerHTML = sources.map(function (s) {
    return '<div class="alt-card"><div class="alt-card__name">' + s.name + '</div><div class="alt-card__note">' + s.note + '</div></div>';
  }).join('');
}

// ─────────── Health ───────────
async function checkHealth() {
  var status = $('#footerStatus');
  try {
    var data = await api('/api/health');
    status.textContent = 'Ready \u00B7 ' + (data.ai?.n_samples || '-') + ' data points';
    status.style.color = '#16a34a';
  } catch (e) {
    status.textContent = 'Connecting...';
    status.style.color = '#d97706';
    setTimeout(checkHealth, 3000);
  }
}

document.addEventListener('DOMContentLoaded', init);

