import { test } from "node:test";
import assert from "node:assert/strict";
import { duel, stats, agree, order, standings } from "../web/measure.mjs";
test("twenty alternating timings, median and P90", () => {
  assert.deepEqual(stats(Array.from({ length: 20 }, (_, i) => 20 - i)), {
    median: 10.5,
    p90: 18,
  });
  assert.throws(() => stats([1, 2]));
  assert.throws(() => stats(Array(20).fill(NaN)));
  assert.deepEqual(order(["a", "b", "c"], 5), ["c", "a", "b"]);
});
test("fallback and small margins do not award an invented GPU result", () => {
  const rows = [
    { id: "adaptive", median: 6 },
    { id: "direct", median: 9 },
    { id: "c", median: 7 },
  ];
  assert.equal(duel(rows).rival.id, "c");
  assert.equal(duel(rows).win, "adaptive");
  assert.equal(duel([...rows, { id: "gpu", median: 6.1 }]).win, null);
  assert.equal(duel([...rows, { id: "gpu", median: 3 }]).win, "gpu");
});
test("a different label or refusal cannot win the race", () => {
  const a = {
    scores: Float32Array.from({ length: 101 }, (_, i) => (i === 1 ? 0.001 : 0)),
    margin: 0.0001,
  };
  assert.ok(agree(a, a));
  assert.ok(!agree(a, { ...a, margin: -0.0001 }));
  assert.ok(!agree(a, { ...a, scores: a.scores.slice().reverse() }));
});

test("the fastest of all validated engines can be outside the duel", () => {
  const rows = [
    { id: "adaptive", median: 6.24 },
    { id: "gpu", median: 7.15 },
    { id: "c", median: 8.66 },
    { id: "direct", median: 5 },
  ];
  const ranked = standings(rows);
  assert.deepEqual(
    ranked.map((x) => x.id),
    ["direct", "adaptive", "gpu", "c"],
  );
  assert.equal(duel(rows).win, "adaptive");
  assert.equal(rows[0].id, "adaptive");
  assert.deepEqual(
    standings(rows.filter((r) => r.id !== "gpu")).map((x) => x.rank),
    [1, 2, 3],
  );
});
test("shared hundredths are tied independently of the duel tolerance", () => {
  const rows = [6.244, 6.241, 6.35, 6.351].map((median) => ({ median }));
  assert.deepEqual(
    standings(rows).map((x) => x.rank),
    [1, 1, 3, 3],
  );
  assert.deepEqual(
    standings([{ median: 8 }, { median: 6 }, { median: 7 }]).map((x) => x.rank),
    [1, 2, 3],
  );
});
