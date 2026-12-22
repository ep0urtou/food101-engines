// Alternate kernels on real frames. Only the warm-ups repeat an image.
// Never keep an image or a device profile between calls.
function equivalent(ref, result, relaxed) {
  if (
    !Number.isFinite(result.margin) ||
    result.scores.length !== ref.scores.length
  )
    return false;
  if (!relaxed)
    return (
      Object.is(result.margin, ref.margin) &&
      result.scores.every(
        (v, i) => Number.isFinite(v) && Object.is(v, ref.scores[i]),
      )
    );
  const top = (s) =>
    Array.from(s.keys())
      .sort((i, j) => s[j] - s[i])
      .slice(0, 5)
      .join();
  return (
    Math.abs(result.margin - ref.margin) < 0.0005 &&
    ref.margin >= 0 === result.margin >= 0 &&
    result.scores.every((v, i) => Math.abs(v - ref.scores[i]) < 0.0005) &&
    top(result.scores) === top(ref.scores)
  );
}

export function cpuTuner(run, now = () => performance.now()) {
  const [base, ...other] = run.entries ?? ["run"];
  let selected = base,
    probes = [],
    next = 0,
    pending = other.slice(),
    started = false;
  const median = (ms) => ms.slice().sort((a, b) => a - b)[1];
  function stop() {
    selected = base;
    pending = other.slice();
    next = 0;
    started = false;
    probes = [];
  }
  function predict(frame) {
    if (!started) {
      started = true;
      probes = [{ name: base, ms: [] }];
      return run(frame, base);
    }
    if (pending.length) {
      const start = now(),
        ref = run(frame, base);
      // Avoid doubling a slow frame on constrained devices.
      if (now() - start > 16) {
        pending = [];
        return ref;
      }
      const name = pending.shift();
      try {
        const result = run(frame, name);
        if (equivalent(ref, result, name === "fast")) {
          probes.push({ name, ms: [] });
        }
      } catch {
        /* Keep the validated entry. */
      }
      return ref;
    }
    if (probes.length < 2) return run(frame, selected);
    const item = probes[next++ % probes.length];
    const start = now(),
      result = run(frame, item.name);
    item.ms.push(now() - start);
    if (next === 3 * probes.length) {
      const fastest = probes.reduce((a, b) =>
        median(a.ms) <= median(b.ms) ? a : b,
      );
      if (median(fastest.ms) < 0.95 * median(probes[0].ms))
        selected = fastest.name;
      probes = [];
    }
    return result;
  }
  return Object.assign(predict, {
    stop,
    selected: () => selected,
    tuning: () => pending.length > 0 || probes.length > 1,
  });
}
