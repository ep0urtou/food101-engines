import { pixels } from "./input.mjs";
import { displayProfile } from "./profile-view.mjs";

export function setupProfile() {
  const section = document.getElementById("profile"),
    action = document.getElementById("profile-action");
  const label = action.querySelector("span"),
    result = document.getElementById("profile-result"),
    feedback = document.getElementById("profile-status");
  let worker,
    deadline,
    session = 0;
  function stop() {
    session++;
    clearTimeout(deadline);
    worker?.terminate();
    worker = null;
    result.setAttribute("aria-busy", "false");
  }
  function reset() {
    stop();
    result.hidden = true;
    result.replaceChildren();
    feedback.textContent = "";
    label.textContent = "Mesurer les couches";
    action.setAttribute("aria-expanded", "false");
  }
  function fail() {
    reset();
    feedback.textContent =
      "Analyse interrompue. Gardez cet onglet ouvert et réessayez.";
    label.textContent = "Réessayer";
  }
  async function start() {
    if (!result.hidden) return reset();
    const token = ++session;
    label.textContent = "Fermer";
    feedback.textContent = "Préparation des mesures CPU";
    action.setAttribute("aria-expanded", "true");
    result.setAttribute("aria-busy", "true");
    result.append(
      document.getElementById("profile-loading").content.cloneNode(true),
    );
    result.hidden = false;
    section.scrollIntoView({ block: "start" });
    deadline = setTimeout(fail, 60000);
    try {
      const data = await pixels();
      if (token !== session) return;
      worker = new Worker(new URL("./profile-worker.mjs", import.meta.url), {
        type: "module",
      });
      worker.onerror = () => {
        if (token === session) fail();
      };
      worker.onmessage = ({ data }) => {
        if (token !== session) return;
        if (data.failure) return fail();
        if (data.progress) {
          feedback.textContent =
            "Mesure sur le processeur · " +
            Math.round(data.progress * 100) +
            " %";
          return;
        }
        try {
          displayProfile(result, data);
          stop();
          feedback.textContent =
            "CPU · WASM direct · Moyenne sur " + data.rounds + " passages";
        } catch {
          fail();
        }
      };
      worker.postMessage(data, [data.buffer]);
    } catch {
      if (token === session) fail();
    }
  }
  action.onclick = start;
  document.addEventListener("visibilitychange", () => {
    if (document.hidden && result.getAttribute("aria-busy") === "true") fail();
  });
  return {
    reset,
    setBusy(busy) {
      action.disabled = busy;
    },
  };
}
