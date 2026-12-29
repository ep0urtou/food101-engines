import { setupProfile } from "./profile.mjs";
import { showStandings } from "./results.mjs";
import { duel, formatTime as fmt, rounds } from "./measure.mjs";
import { photoControls, pixels } from "./input.mjs";
const $ = (id) => document.getElementById(id);
const ms = (n) => fmt(n) + " ms";
const engines = {
  run: "SIMD",
  run2: "SIMD × 2",
  run4: "SIMD × 4",
  fast: "SIMD relâché",
};
let worker,
  deadline,
  session = 0,
  summary = "";
const profile = setupProfile();
function lane(id, title, tech, value = "", progress = 0, win = false) {
  const root = $(id);
  root.querySelector("h2").textContent = title;
  root.querySelector(".lane-title span").textContent = tech;
  root.querySelector(".time").textContent = value;
  root.style.setProperty("--progress", progress);
  root.classList.toggle("winner", win);
}
function state(mode, label) {
  profile.setBusy(mode === "busy");
  document.body.className = mode;
  $("action").textContent = label;
  for (const id of ["photo", "import", "reset"])
    $(id).disabled = mode === "busy";
  $("go").setAttribute(
    "aria-label",
    mode === "busy" ? "Arrêter la course" : label,
  );
}
function release() {
  session++;
  clearTimeout(deadline);
  worker?.terminate();
  worker = null;
}
function reset() {
  release();
  profile.reset();
  lane("cpu", "CPU", "WebAssembly");
  lane("gpu", "GPU", "WebGPU");
  for (const id of ["error", "dish", "results"]) $(id).hidden = true;
  $("verdict").textContent = "";
  $("copy").querySelector("span").textContent = "Copier les résultats";
  state("", "Lancer la course");
}
function fail(message) {
  reset();
  $("error").hidden = false;
  $("error").textContent = message;
}
function finish({ rows, dish, reason }) {
  release();
  const { cpu, rival, ratio, win } = duel(rows),
    hasGpu = rival.id === "gpu";
  const a = hasGpu ? "CPU" : "Adaptatif",
    b = hasGpu ? "GPU" : "C compilé";
  const position = (id) => (!win || id === win ? 1 : 1 / ratio);
  lane(
    "cpu",
    a,
    hasGpu ? "WebAssembly" : "CPU",
    ms(cpu.median),
    position(cpu.id),
    win === cpu.id,
  );
  lane(
    "gpu",
    b,
    hasGpu ? "WebGPU" : "CPU",
    ms(rival.median),
    position(rival.id),
    win === rival.id,
  );
  const winner = win === cpu.id ? a : b;
  const verdict = win
    ? winner + " en tête · " + fmt(ratio) + "× plus rapide"
    : "Écart inférieur à 5 % · égalité";
  $("verdict").textContent =
    "Duel · " + verdict + (reason ? " · " + reason : "");
  $("dish").textContent = dish;
  $("dish").hidden = false;
  summary = showStandings(rows, verdict);
  $("kernel").textContent =
    "CPU adaptatif · " +
    engines[cpu.entry] +
    (hasGpu
      ? "   /   GPU · " + rival.entry + " pixels par calcul"
      : ". " + reason + ". Comparaison sur CPU uniquement.");
  $("results").hidden = false;
  state("done", "Relancer la course");
}
function update({ data }) {
  if (data.failure)
    return fail(
      data.failure === "Prédictions différentes"
        ? "Les prédictions divergent. Course interrompue."
        : "Mesure impossible. Rechargez la page dans un navigateur récent.",
    );
  if (data.rows) return finish(data);
  if (data.dish) {
    $("dish").hidden = false;
    $("dish").textContent = data.dish;
  }
  if (data.fallback) {
    lane("cpu", "Adaptatif", "CPU");
    lane("gpu", "C compilé", "CPU");
    $("verdict").textContent = data.fallback + " · course sur CPU";
  }
  if (data.round)
    for (const id of ["cpu", "gpu"])
      $(id).style.setProperty("--progress", (data.round / rounds) * 0.73);
  $("action").textContent = data.label;
}
async function start() {
  if (document.body.classList.contains("busy")) return reset();
  reset();
  const token = session;
  state("busy", "Préparation de la course");
  deadline = setTimeout(
    () =>
      fail(
        "La mesure prend trop de temps. Fermez les autres onglets et réessayez.",
      ),
    60000,
  );
  try {
    const data = await pixels();
    if (session !== token) return;
    worker = new Worker(new URL("./bench.mjs", import.meta.url), {
      type: "module",
    });
    worker.onmessage = (e) => {
      if (token === session) update(e);
    };
    worker.onerror = () => {
      if (token === session)
        fail("Ce navigateur ne permet pas de lancer le test.");
    };
    worker.postMessage(data, [data.buffer]);
  } catch {
    if (token === session)
      fail("Impossible de lancer le test avec cette image.");
  }
}
$("howto").onclick = () => $("method").showModal();
$("go").onclick = start;
$("copy").onclick = async () => {
  try {
    await navigator.clipboard.writeText(summary);
    $("copy").querySelector("span").textContent = "Résultats copiés";
  } catch {
    const range = document.createRange();
    range.selectNodeContents($("results"));
    const selection = getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    $("copy").querySelector("span").textContent = "Texte sélectionné";
  }
};
photoControls(reset, fail);
document.addEventListener("visibilitychange", () => {
  if (document.hidden && document.body.classList.contains("busy"))
    fail("Course interrompue. Gardez cet onglet visible pendant le test.");
});
addEventListener("pagehide", reset);
