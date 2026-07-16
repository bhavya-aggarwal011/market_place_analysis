// Shared behaviour: live ticker tape + mobile nav toggle
document.addEventListener("DOMContentLoaded", () => {
  const toggle = document.getElementById("navToggle");
  const links = document.getElementById("navLinks");
  if (toggle) {
    toggle.addEventListener("click", () => links.classList.toggle("open"));
  }
  loadTicker();
});

async function loadTicker() {
  const track = document.getElementById("ticker-track");
  try {
    const res = await fetch("/api/overview");
    const data = await res.json();
    const items = data.ticker.map(renderTickerItem).join("");
    // duplicate the list once so the CSS marquee loop is seamless
    track.innerHTML = items + items;
  } catch (e) {
    track.innerHTML = '<span class="ticker-item mono">Live ticker unavailable</span>';
  }
}

function renderTickerItem(t) {
  const dir = t.change_pct >= 0 ? "ticker-up" : "ticker-down";
  const arrow = t.change_pct >= 0 ? "▲" : "▼";
  const sign = t.change_pct >= 0 ? "+" : "";
  return `<span class="ticker-item">${t.label} <b>${t.price.toLocaleString()}</b>
    <span class="${dir}">${arrow} ${sign}${t.change_pct}%</span></span>`;
}