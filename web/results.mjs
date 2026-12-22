import { formatTime, names, rounds, standings } from "./measure.mjs";

const sourcePaths = {
  c: "c",
  direct: "direct",
  adaptive: "adaptive",
  gpu: "webgpu",
};
const ms = (n) => formatTime(n) + " ms";

function renderPodium(rows) {
  const podium = document.getElementById("podium");
  const places = rows.filter((row) => row.rank <= 3);
  podium.replaceChildren();
  podium.dataset.count = places.length;
  for (const { id, rank, median } of places) {
    const step = document
      .getElementById("step-" + rank)
      .content.cloneNode(true);
    step.querySelector(".entrant").textContent = names[id];
    step.querySelector(".median").textContent = ms(median);
    podium.append(step);
  }
}

function renderTable(rows) {
  const table = document.querySelector("#results tbody");
  const repo = document.getElementById("sources").href;
  table.replaceChildren();
  for (const row of rows) {
    const tr = table.insertRow();
    const link = document.getElementById("engine-link").content.cloneNode(true);
    const anchor = link.querySelector("a");
    anchor.href = repo + "/tree/main/engines/" + sourcePaths[row.id];
    anchor.setAttribute("aria-label", "Code source de " + names[row.id]);
    const name = names[row.id],
      cut = name.lastIndexOf(" ") + 1;
    anchor.prepend(name.slice(0, cut));
    anchor.querySelector(".last-word").prepend(name.slice(cut));
    tr.insertCell().append(link);
    for (const time of [row.first, row.median, row.p90]) {
      tr.insertCell().textContent = formatTime(time);
    }
  }
}

export function showStandings(rows, verdict) {
  const ranked = standings(rows);
  renderPodium(ranked);
  renderTable(ranked);
  return [
    "Food-101 · Classement sur cet appareil",
    ...ranked.map(
      (row) => row.rank + ". " + names[row.id] + " · " + ms(row.median),
    ),
    "Médiane sur " + rounds + " passages par moteur",
    "Duel · " + verdict,
    location.origin + "/",
  ].join("\n");
}
