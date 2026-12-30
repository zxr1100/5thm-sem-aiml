/**
 * Lightweight and robust charting utilities for GPAR Dashboard.
 * Integrates Chart.js when available, or renders crisp native canvas charts.
 */

const GPARCharts = {
  createLineChart(canvasId, labels, datasets, options = {}) {
    const canvas = document.getElementById(canvasId);
    if (!canvas) return null;

    if (window.Chart) {
      if (canvas._chartInstance) {
        canvas._chartInstance.destroy();
      }

      const chart = new Chart(canvas, {
        type: 'line',
        data: {
          labels: labels,
          datasets: datasets.map(ds => ({
            label: ds.label,
            data: ds.data,
            borderColor: ds.color || '#38bdf8',
            backgroundColor: ds.fillColor || 'transparent',
            borderWidth: ds.borderWidth || 2,
            tension: 0.3,
            pointRadius: ds.pointRadius || 0,
            fill: !!ds.fillColor,
            borderDash: ds.borderDash || []
          }))
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          animation: { duration: options.animate === false ? 0 : 400 },
          scales: {
            x: {
              grid: { color: 'rgba(51, 65, 85, 0.25)' },
              ticks: { color: '#94a3b8', font: { family: 'JetBrains Mono', size: 10 } }
            },
            y: {
              grid: { color: 'rgba(51, 65, 85, 0.25)' },
              ticks: { color: '#94a3b8', font: { family: 'JetBrains Mono', size: 10 } },
              title: {
                display: !!options.yTitle,
                text: options.yTitle || '',
                color: '#94a3b8',
                font: { size: 11 }
              }
            }
          },
          plugins: {
            legend: {
              labels: { color: '#f8fafc', font: { size: 11 } }
            },
            tooltip: {
              backgroundColor: '#0f172a',
              borderColor: '#334155',
              borderWidth: 1,
              titleColor: '#38bdf8',
              bodyColor: '#f8fafc'
            }
          }
        }
      });
      canvas._chartInstance = chart;
      return chart;
    } else {
      // Fallback simple native canvas line chart
      this.renderNativeLineChart(canvas, labels, datasets, options);
      return null;
    }
  },

  createBarChart(canvasId, labels, datasets, options = {}) {
    const canvas = document.getElementById(canvasId);
    if (!canvas) return null;

    if (window.Chart) {
      if (canvas._chartInstance) {
        canvas._chartInstance.destroy();
      }

      const chart = new Chart(canvas, {
        type: 'bar',
        data: {
          labels: labels,
          datasets: datasets.map(ds => ({
            label: ds.label,
            data: ds.data,
            backgroundColor: ds.backgroundColor || '#38bdf8',
            borderColor: ds.borderColor || '#0284c7',
            borderWidth: 1,
            borderRadius: 4
          }))
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          scales: {
            x: {
              grid: { display: false },
              ticks: { color: '#94a3b8', font: { size: 11 } }
            },
            y: {
              grid: { color: 'rgba(51, 65, 85, 0.25)' },
              ticks: { color: '#94a3b8', font: { family: 'JetBrains Mono', size: 10 } },
              title: {
                display: !!options.yTitle,
                text: options.yTitle || '',
                color: '#94a3b8',
                font: { size: 11 }
              }
            }
          },
          plugins: {
            legend: {
              labels: { color: '#f8fafc', font: { size: 11 } }
            }
          }
        }
      });
      canvas._chartInstance = chart;
      return chart;
    }
  },

  renderNativeLineChart(canvas, labels, datasets, options) {
    const ctx = canvas.getContext('2d');
    const w = canvas.width = canvas.parentElement.clientWidth;
    const h = canvas.height = canvas.parentElement.clientHeight || 240;

    ctx.clearRect(0, 0, w, h);
    ctx.strokeStyle = "rgba(51, 65, 85, 0.4)";
    ctx.lineWidth = 1;
    ctx.strokeRect(30, 20, w - 50, h - 50);

    datasets.forEach((ds, idx) => {
      ctx.strokeStyle = ds.color || '#38bdf8';
      ctx.lineWidth = 2;
      ctx.beginPath();
      const n = ds.data.length;
      if (n === 0) return;

      const maxVal = Math.max(...ds.data, 1.0);
      ds.data.forEach((val, i) => {
        const x = 30 + (i / Math.max(1, n - 1)) * (w - 60);
        const y = h - 30 - (val / maxVal) * (h - 60);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
    });
  }
};

