const body = document.getElementById("catalogBody");
const count = document.getElementById("catalogCount");
const search = document.getElementById("catalogSearch");
const domain = document.getElementById("catalogDomain");
const split = document.getElementById("catalogSplit");
let rows = [];

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function render() {
  const q = search.value.trim().toLowerCase();
  const shown = rows.filter((row) => {
    const hay = `${row.id} ${row.title} ${row.domain} ${row.failure_category_label}`.toLowerCase();
    return (!q || hay.includes(q))
      && (!domain.value || row.domain === domain.value)
      && (!split.value || row.split === split.value);
  });
  body.innerHTML = shown.map((row) => (
    `<tr><td>${escapeHtml(row.id)}</td><td>${escapeHtml(row.title)}</td><td>${escapeHtml(row.domain)}</td><td>${escapeHtml(row.split)}</td><td>${escapeHtml(row.information_regime)}</td></tr>`
  )).join("");
  count.textContent = `${shown.length} of ${rows.length} cases`;
}

fetch("/api/cases").then((res) => res.json()).then((cases) => {
  rows = cases;
  const domains = [...new Set(cases.map((row) => row.domain))].sort();
  domain.innerHTML += domains.map((name) => `<option value="${escapeHtml(name)}">${escapeHtml(name)}</option>`).join("");
  render();
}).catch(() => {
  count.textContent = "The catalog could not be loaded.";
});
search.addEventListener("input", render);
domain.addEventListener("change", render);
split.addEventListener("change", render);
