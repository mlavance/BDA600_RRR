// ---------------------------------------------------------------- tabs ----
const tabs = document.querySelectorAll(".tab");
const panels = document.querySelectorAll(".panel");
const nav = document.querySelector(".tabs");
const menuBtn = document.querySelector(".menu-toggle");

function showTab() {
  const id = (location.hash || "#home").slice(1);
  const target = document.getElementById("tab-" + id) ? id : "home";
  panels.forEach(p => p.classList.toggle("active", p.id === "tab-" + target));
  tabs.forEach(t => t.classList.toggle("active", t.dataset.tab === target));
  nav.classList.remove("open");
  menuBtn.setAttribute("aria-expanded", "false");
  requestAnimationFrame(() => window.scrollTo({ top: 0 }));
}
window.addEventListener("hashchange", showTab);
menuBtn.addEventListener("click", () => {
  const open = nav.classList.toggle("open");
  menuBtn.setAttribute("aria-expanded", String(open));
});
showTab();

// ------------------------------------------------------ Data tab bars ----
function drawBars(id, data, { fmt = v => v.toLocaleString(), max = null, highlight = [] } = {}) {
  const top = max ?? Math.max(...Object.values(data));
  document.getElementById(id).innerHTML = Object.entries(data).map(([k, v]) => `
    <div class="bar-row">
      <span>${k}★</span>
      <div class="bar-track"><div class="bar-fill${highlight.includes(Number(k)) ? " hi" : ""}"
           style="width:${(v / top) * 100}%"></div></div>
      <span class="val">${fmt(v)}</span>
    </div>`).join("");
}
// Share of reviews labeled fake, by star rating (labeled fake-review dataset)
drawBars("fake-stars", { 1: 79, 2: 50, 3: 38, 4: 41, 5: 55 }, { fmt: v => v + "%", max: 100, highlight: [1, 5] });
// Star distribution of the 400K sentiment training sample
drawBars("data-stars", { 1: 47928, 2: 31674, 3: 43854, 4: 96120, 5: 180424 });

// ------------------------------- Try Our Models: optional embedded app ----
// Only loads when clicked, so visiting this site doesn't wake the Streamlit app.
const STREAMLIT_URL = "https://bda600rrr.streamlit.app/";
document.getElementById("embed-btn").addEventListener("click", () => {
  const wrap = document.getElementById("embed-wrap");
  if (!wrap.firstChild) {
    wrap.innerHTML = `<iframe src="${STREAMLIT_URL}?embed=true" title="RRR live tool" loading="lazy"></iframe>`;
  }
  wrap.classList.toggle("hidden");
  document.getElementById("embed-btn").textContent =
    wrap.classList.contains("hidden") ? "Or open the tool right here" : "Hide the embedded tool";
});
