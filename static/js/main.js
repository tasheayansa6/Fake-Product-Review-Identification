/* ============================================================
   ReviewGuard AI — main.js
   ============================================================ */

'use strict';

// ── Real model metrics from training ──────────────────────────────────────────
const MODEL_METRICS = {
  logistic_regression: { accuracy: 89.69, precision: 88.02, recall: 91.88, f1: 89.91 },
  svm:                 { accuracy: 89.38, precision: 87.95, recall: 91.25, f1: 89.57 },
  naive_bayes:         { accuracy: 87.81, precision: 84.97, recall: 91.88, f1: 88.29 },
  random_forest:       { accuracy: 84.38, precision: 85.71, recall: 82.50, f1: 84.08 },
};

// ── State ─────────────────────────────────────────────────────────────────────
let currentSection = 'dashboard';
let selectedModel  = 'logistic_regression';
let analyticsReady = false;
let recentCount    = 0;

// ── DOM helpers ───────────────────────────────────────────────────────────────
const $  = id  => document.getElementById(id);
const $$ = sel => document.querySelectorAll(sel);

// ── Navigation ────────────────────────────────────────────────────────────────
function showSection(id) {
  $$('.content-section').forEach(s => s.classList.add('section-hidden'));
  const target = $(id + 'Section');
  if (!target) return;
  target.classList.remove('section-hidden');
  target.classList.add('fade-in');
  setTimeout(() => target.classList.remove('fade-in'), 600);
  currentSection = id;

  // Sidebar active
  $$('.nav-item').forEach(el => {
    el.classList.remove('active');
    if (el.dataset.nav === id) el.classList.add('active');
  });

  // Lazy-init analytics charts
  if (id === 'analytics' && !analyticsReady) {
    initAnalyticsCharts();
    analyticsReady = true;
  }

  window.scrollTo({ top: 0, behavior: 'smooth' });
}

// Wire all nav triggers (sidebar, top bar, footer)
document.addEventListener('click', e => {
  const el = e.target.closest('[data-section],[data-nav]');
  if (!el) return;
  e.preventDefault();
  const id = el.dataset.section || el.dataset.nav;
  if (id) showSection(id);
});

// Mobile menu
$('mobileMenuBtn').addEventListener('click', () => {
  $('mobileMenu').classList.toggle('hidden');
});

// ── Dark mode ─────────────────────────────────────────────────────────────────
let isDark = localStorage.getItem('rg-theme') === 'dark';

function applyTheme() {
  document.documentElement.classList.toggle('dark', isDark);
  $('themeIcon').className = isDark ? 'fas fa-sun' : 'fas fa-moon';
}
applyTheme();

$('themeToggle').addEventListener('click', () => {
  isDark = !isDark;
  localStorage.setItem('rg-theme', isDark ? 'dark' : 'light');
  applyTheme();
});

// ── Model selector ────────────────────────────────────────────────────────────
$$('.model-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    $$('.model-btn').forEach(b => b.classList.remove('selected'));
    btn.classList.add('selected');
    selectedModel = btn.dataset.model;
  });
});

// ── Char counter ──────────────────────────────────────────────────────────────
$('reviewInput').addEventListener('input', () => {
  const len = $('reviewInput').value.length;
  $('charCount').textContent = len + ' chars';
  $('charCount').style.color = len > 1000 ? '#ef4444' : '#9ca3af';
});

// ── Example reviews ───────────────────────────────────────────────────────────
window.setExample = function(type) {
  const examples = {
    fake: 'This hotel is absolutely AMAZING!!! The best experience of my entire life!!! Perfect location, incredible service, wonderful staff, fantastic rooms!!! I cannot wait to come back!!! Highly recommend to everyone!!!',
    real: 'The hotel was nice overall but had a few issues worth mentioning. The location is excellent — walking distance to the main attractions. However, the room was smaller than the photos suggested and the air conditioning was a bit noisy at night. Staff were friendly and check-in was smooth. Breakfast was decent but nothing special. Would probably stay again for the price point.',
  };
  $('reviewInput').value = examples[type] || '';
  $('charCount').textContent = $('reviewInput').value.length + ' chars';
  $('resultCard').classList.add('section-hidden');
};

window.clearInput = function() {
  $('reviewInput').value = '';
  $('charCount').textContent = '0 chars';
  $('resultCard').classList.add('section-hidden');
};

// ── Prediction ────────────────────────────────────────────────────────────────
async function predictReview() {
  const text = $('reviewInput').value.trim();
  if (!text) { showToast('Please enter a review to analyse.', 'warning'); return; }

  const btn     = $('predictBtn');
  const loading = $('loadingIndicator');
  const result  = $('resultCard');

  btn.disabled = true;
  loading.classList.remove('section-hidden');
  result.classList.add('section-hidden');

  try {
    const res = await fetch('/predict', {
      method:  'POST',
      headers: { 'Content-Type': 'application/json' },
      body:    JSON.stringify({ review: text, model: selectedModel }),
    });
    if (!res.ok) { const e = await res.json(); throw new Error(e.error || 'Server error'); }
    const data = await res.json();
    renderResult(data, text);
    addToFeed(text, data);
  } catch (err) {
    showToast('Error: ' + err.message, 'error');
  } finally {
    btn.disabled = false;
    loading.classList.add('section-hidden');
  }
}

$('predictBtn').addEventListener('click', predictReview);

// ── Render result ─────────────────────────────────────────────────────────────
function renderResult(data, text) {
  const isFake   = data.prediction === 1;
  const conf     = data.confidence;
  const pFake    = data.prob_fake;
  const pReal    = data.prob_genuine;
  const mLabel   = data.model_label;
  const circ     = 2 * Math.PI * 26;
  const offset   = circ * (1 - conf / 100);

  const card = $('resultCard');
  card.className = 'scale-in rounded-2xl overflow-hidden ' + (isFake ? 'result-fake' : 'result-genuine');

  card.innerHTML = `
    <div class="p-6">
      <!-- Header row -->
      <div class="flex items-start justify-between gap-4 mb-6">
        <div class="flex items-center gap-4">
          <div class="w-14 h-14 rounded-2xl flex items-center justify-center flex-shrink-0
            ${isFake ? 'bg-red-100' : 'bg-green-100'}">
            <i class="fas ${isFake ? 'fa-exclamation-triangle text-red-500' : 'fa-check-circle text-green-500'} text-2xl"></i>
          </div>
          <div>
            <h3 class="text-xl font-bold ${isFake ? 'text-red-700' : 'text-green-700'}">
              ${isFake ? '⚠️ Fake Review Detected' : '✅ Genuine Review'}
            </h3>
            <p class="text-sm text-gray-500 mt-0.5">
              Analysed by <strong>${mLabel}</strong>
            </p>
          </div>
        </div>
        <!-- Confidence ring -->
        <div class="relative w-16 h-16 flex-shrink-0">
          <svg class="w-16 h-16" style="transform:rotate(-90deg)" viewBox="0 0 64 64">
            <circle class="ring-track" cx="32" cy="32" r="26" fill="none" stroke-width="6"/>
            <circle class="ring-fill ${isFake ? 'stroke-red-500' : 'stroke-green-500'}"
              cx="32" cy="32" r="26" fill="none" stroke-width="6"
              stroke-dasharray="${circ.toFixed(2)}"
              stroke-dashoffset="${offset.toFixed(2)}"/>
          </svg>
          <span class="absolute inset-0 flex items-center justify-center text-xs font-bold
            ${isFake ? 'text-red-600' : 'text-green-600'}">${conf}%</span>
        </div>
      </div>

      <!-- Probability bars -->
      <div class="space-y-3 mb-5">
        <div>
          <div class="flex justify-between text-sm mb-1.5">
            <span class="font-medium text-gray-600">Genuine probability</span>
            <span class="font-bold text-green-600">${pReal}%</span>
          </div>
          <div class="progress-track">
            <div class="progress-fill bg-green-500 bar-fill" style="width:${pReal}%"></div>
          </div>
        </div>
        <div>
          <div class="flex justify-between text-sm mb-1.5">
            <span class="font-medium text-gray-600">Fake probability</span>
            <span class="font-bold text-red-500">${pFake}%</span>
          </div>
          <div class="progress-track">
            <div class="progress-fill bg-red-500 bar-fill" style="width:${pFake}%"></div>
          </div>
        </div>
      </div>

      <!-- Verdict badge -->
      <div class="flex items-center gap-3 p-3 rounded-xl
        ${isFake ? 'bg-red-100' : 'bg-green-100'}">
        <span class="badge ${isFake ? 'bg-red-500 text-white' : 'bg-green-500 text-white'}">
          ${isFake ? 'DECEPTIVE' : 'TRUTHFUL'}
        </span>
        <p class="text-sm ${isFake ? 'text-red-700' : 'text-green-700'}">
          ${isFake
            ? 'This review shows linguistic patterns commonly found in deceptive content.'
            : 'This review shows linguistic patterns consistent with genuine user feedback.'}
        </p>
      </div>

      <!-- Review snippet -->
      <div class="mt-4 p-3 bg-white/70 rounded-xl border border-gray-200 text-sm text-gray-500 italic leading-relaxed">
        "${text.length > 160 ? text.substring(0, 160) + '…' : text}"
      </div>
    </div>
  `;

  card.classList.remove('section-hidden');
  card.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

// ── Recent predictions feed ───────────────────────────────────────────────────
function addToFeed(text, data) {
  const isFake = data.prediction === 1;
  const feed   = $('recentPredictions');
  const item   = document.createElement('div');
  item.className = 'flex items-center justify-between p-3 bg-gray-50 rounded-xl fade-in-up';
  item.innerHTML = `
    <div class="flex items-center gap-3 min-w-0">
      <div class="w-2 h-2 rounded-full flex-shrink-0 ${isFake ? 'bg-red-500' : 'bg-green-500'}"></div>
      <span class="text-sm text-gray-700 truncate">"${text.substring(0, 60)}…"</span>
    </div>
    <span class="text-xs font-semibold ml-3 flex-shrink-0 ${isFake ? 'text-red-600' : 'text-green-600'}">
      ${isFake ? 'Fake' : 'Genuine'}
    </span>`;
  feed.insertBefore(item, feed.firstChild);
  if (feed.children.length > 6) feed.removeChild(feed.lastChild);
  recentCount++;
}

// ── Toast ─────────────────────────────────────────────────────────────────────
function showToast(msg, type = 'info') {
  const colors = { info: '#4f46e5', warning: '#d97706', error: '#dc2626', success: '#16a34a' };
  const t = document.createElement('div');
  t.className = 'toast';
  t.style.background = colors[type] || colors.info;
  t.innerHTML = `<i class="fas ${type === 'error' ? 'fa-circle-xmark' : type === 'warning' ? 'fa-triangle-exclamation' : 'fa-circle-check'} mr-2"></i>${msg}`;
  document.body.appendChild(t);
  setTimeout(() => { t.style.opacity = '0'; t.style.transition = 'opacity .3s'; setTimeout(() => t.remove(), 300); }, 3200);
}

// ── Dashboard Charts ──────────────────────────────────────────────────────────
function initDashboardCharts() {
  // Doughnut — class distribution
  new Chart($('classChart').getContext('2d'), {
    type: 'doughnut',
    data: {
      labels: ['Fake Reviews', 'Genuine Reviews'],
      datasets: [{
        data: [800, 800],
        backgroundColor: ['#ef4444', '#10b981'],
        borderWidth: 0,
        hoverOffset: 8,
      }],
    },
    options: {
      responsive: true,
      cutout: '68%',
      plugins: {
        legend: { position: 'bottom', labels: { padding: 18, font: { size: 12, family: 'Inter' } } },
        tooltip: { callbacks: { label: ctx => ` ${ctx.label}: ${ctx.raw} (50%)` } },
      },
    },
  });

  // Grouped bar — model comparison
  const labels  = ['Logistic Reg.', 'SVM', 'Naive Bayes', 'Random Forest'];
  const metrics = Object.values(MODEL_METRICS);
  new Chart($('metricsChart').getContext('2d'), {
    type: 'bar',
    data: {
      labels,
      datasets: [
        { label: 'Accuracy',  data: metrics.map(m => m.accuracy),  backgroundColor: 'rgba(102,126,234,.85)', borderRadius: 5 },
        { label: 'Precision', data: metrics.map(m => m.precision), backgroundColor: 'rgba(118,75,162,.70)',  borderRadius: 5 },
        { label: 'Recall',    data: metrics.map(m => m.recall),    backgroundColor: 'rgba(16,185,129,.70)',  borderRadius: 5 },
        { label: 'F1-Score',  data: metrics.map(m => m.f1),        backgroundColor: 'rgba(245,158,11,.70)',  borderRadius: 5 },
      ],
    },
    options: {
      responsive: true,
      scales: {
        y: { min: 75, max: 95, ticks: { callback: v => v + '%', font: { size: 11 } }, grid: { color: '#f1f5f9' } },
        x: { ticks: { font: { size: 11 } }, grid: { display: false } },
      },
      plugins: { legend: { position: 'bottom', labels: { padding: 14, font: { size: 11 } } } },
    },
  });
}

// ── Analytics Charts (lazy) ───────────────────────────────────────────────────
function initAnalyticsCharts() {
  const labels  = ['Logistic Reg.', 'SVM', 'Naive Bayes', 'Random Forest'];
  const metrics = Object.values(MODEL_METRICS);

  // Accuracy vs F1
  new Chart($('analyticsChart1').getContext('2d'), {
    type: 'bar',
    data: {
      labels,
      datasets: [
        { label: 'Accuracy', data: metrics.map(m => m.accuracy), backgroundColor: 'rgba(102,126,234,.85)', borderRadius: 6 },
        { label: 'F1-Score', data: metrics.map(m => m.f1),       backgroundColor: 'rgba(118,75,162,.70)',  borderRadius: 6 },
      ],
    },
    options: {
      responsive: true,
      scales: {
        y: { min: 75, max: 95, ticks: { callback: v => v + '%' }, grid: { color: '#f1f5f9' } },
        x: { grid: { display: false } },
      },
      plugins: { legend: { position: 'bottom' } },
    },
  });

  // Radar — all metrics
  new Chart($('analyticsChart2').getContext('2d'), {
    type: 'radar',
    data: {
      labels: ['Accuracy', 'Precision', 'Recall', 'F1-Score'],
      datasets: [
        { label: 'Logistic Reg.', data: [89.69, 88.02, 91.88, 89.91], borderColor: '#667eea', backgroundColor: 'rgba(102,126,234,.12)', pointBackgroundColor: '#667eea', pointRadius: 4 },
        { label: 'SVM',           data: [89.38, 87.95, 91.25, 89.57], borderColor: '#764ba2', backgroundColor: 'rgba(118,75,162,.12)',  pointBackgroundColor: '#764ba2', pointRadius: 4 },
        { label: 'Naive Bayes',   data: [87.81, 84.97, 91.88, 88.29], borderColor: '#10b981', backgroundColor: 'rgba(16,185,129,.12)',  pointBackgroundColor: '#10b981', pointRadius: 4 },
        { label: 'Random Forest', data: [84.38, 85.71, 82.50, 84.08], borderColor: '#f59e0b', backgroundColor: 'rgba(245,158,11,.12)',  pointBackgroundColor: '#f59e0b', pointRadius: 4 },
      ],
    },
    options: {
      responsive: true,
      scales: { r: { min: 75, max: 95, ticks: { stepSize: 5, font: { size: 10 } }, pointLabels: { font: { size: 11 } } } },
      plugins: { legend: { position: 'bottom', labels: { padding: 14, font: { size: 11 } } } },
    },
  });
}

// ── Init ──────────────────────────────────────────────────────────────────────
initDashboardCharts();
showSection('dashboard');
