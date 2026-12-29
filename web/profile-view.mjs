import { color, groupStages } from "./profile-data.mjs";
import { formatTime } from "./measure.mjs";
const pct = new Intl.NumberFormat("fr-FR", {
  style: "percent",
  maximumFractionDigits: 1,
}).format;
const duration = (ms) => (ms < 0.01 ? "< 0,01 ms" : formatTime(ms) + " ms");
function el(tag, cls, text) {
  const node = document.createElement(tag);
  node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
}
function mapView({ side, pixels }) {
  const canvas = el("canvas", "feature-map");
  canvas.width = canvas.height = side;
  canvas.setAttribute("aria-hidden", "true");
  const ctx = canvas.getContext("2d");
  const image = ctx.createImageData(side, side);
  pixels.forEach((value, i) => image.data.set([...color(value), 255], 4 * i));
  ctx.putImageData(image, 0, 0);
  return canvas;
}
function meter(ratio) {
  const bar = el("span", "op-meter");
  bar.style.setProperty("--amount", 100 * ratio + "%");
  bar.setAttribute("aria-hidden", "true");
  return bar;
}
function showStage(target, stage, returnToStage) {
  const heading = el("div", "profile-heading");
  heading.append(
    el("h3", "", stage.name),
    el(
      "span",
      "portion",
      stage.layers.length + " opérations · " + duration(stage.ms),
    ),
  );
  const title = heading.querySelector("h3");
  title.tabIndex = -1;
  const back = el("button", "stage-return", "Retour aux étapes");
  back.onclick = returnToStage;
  heading.append(back);
  const list = el("ol", "op-list");
  let previous;
  const max = Math.max(...stage.layers.map((layer) => layer.ms));
  for (const layer of stage.layers) {
    const item = el("li", "op-line");
    if (layer.block && previous !== layer.block)
      item.append(el("h4", "", layer.block));
    previous = layer.block;
    const label = el("div", "op-label");
    const description = el("div", "op-description");
    description.append(
      el("span", "", layer.name),
      el("small", "", layer.shape),
    );
    if (layer.image) label.append(mapView(layer.image));
    label.append(description);
    const time = el("span", "op-time", duration(layer.ms));
    if (layer.ms < 0.01)
      time.setAttribute("aria-label", "Moins de 10 microsecondes");
    item.append(
      el("span", "op-index", String(layer.index + 1).padStart(2, "0")),
      label,
      meter(max ? layer.ms / max : 0),
      time,
    );
    list.append(item);
  }
  target.replaceChildren(heading, list);
  return title;
}
export function displayProfile(root, { rows, rounds }) {
  const stages = groupStages(rows);
  const total = stages.reduce((sum, g) => sum + g.ms, 0);
  const peak = Math.max(...stages.map((g) => g.ms));
  const lead = stages.find((g) => g.ms === peak);
  const summary = el("div", "profile-heading");
  summary.append(
    el("h3", "", stages.length + " étapes · " + rows.length + " opérations"),
    el("span", "portion", "Total moyen · " + duration(total)),
  );
  const grid = el("div", "stage-grid");
  const detail = el("div", "stage-detail");
  detail.id = "stage-detail";
  const instruction = el(
    "p",
    "profile-guide",
    "Sélectionnez une étape pour voir ses couches et leurs temps de calcul.",
  );
  function select(index) {
    [...grid.children].forEach((button, j) =>
      button.setAttribute("aria-pressed", j === index),
    );
    return showStage(detail, stages[index], () => {
      grid.children[index].focus({ preventScroll: true });
      grid.scrollIntoView({ block: "center" });
    });
  }
  for (const [index, stage] of stages.entries()) {
    const btn = el("button", "stage");
    btn.setAttribute("aria-controls", detail.id);
    btn.append(
      mapView(stage.preview),
      el(
        "span",
        "stage-name",
        stage.name === "Classification" ? "Sortie" : stage.name,
      ),
      el("span", "stage-time", duration(stage.ms)),
      meter(stage.ms / peak),
    );
    btn.onclick = () => {
      const title = select(index);
      if (detail.getBoundingClientRect().top > innerHeight - 140) {
        title.focus({ preventScroll: true });
        detail.scrollIntoView({ block: "start" });
      }
    };
    grid.append(btn);
  }
  select(stages.indexOf(lead));
  const legend = el(
    "p",
    "map-key",
    "Intensité des activations, du bleu au jaune. Chaque carte a sa propre échelle.",
  );
  const report = el("p", "profile-report");
  report.append(
    "Temps maximal · ",
    el("strong", "", lead.name),
    " · " + pct(peak / total) + " du temps mesuré",
  );
  const context = el(
    "p",
    "profile-guide",
    "CPU · WASM direct · " +
      rounds +
      " passages après échauffement. Les chronos incluent les appels de mesure et excluent le filtre final. Ce test est indépendant du podium.",
  );
  const info = el("details", "profile-help");
  info.append(
    el("summary", "", "Comment lire ces résultats ?"),
    context,
    el(
      "p",
      "profile-guide",
      "La vue d’ensemble montre la dernière sortie spatiale de chaque étape. Le détail montre aussi les cartes de chaque opération spatiale. La couleur indique la moyenne des valeurs absolues des canaux à chaque position, pas l’importance des pixels pour la décision. Les dimensions indiquent hauteur, largeur et canaux, ou la taille du vecteur. Les barres comparent les étapes entre elles, puis les opérations de l’étape sélectionnée.",
    ),
  );
  root.replaceChildren(
    summary,
    instruction,
    grid,
    legend,
    report,
    info,
    detail,
  );
}
