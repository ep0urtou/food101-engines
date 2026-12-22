/** Reject a flat frame (covered lens, solid background) even if the classifier is confident. */
export function hasDetail(rgba) {
  const sums = [0, 0, 0],
    squares = [0, 0, 0];
  const n = rgba.length / 4;
  for (let i = 0; i < rgba.length; i += 4)
    for (let c = 0; c < 3; c++) {
      const v = rgba[i + c];
      sums[c] += v;
      squares[c] += v * v;
    }
  return detailFromMoments(sums, squares, n);
}

export function detailFromMoments(sums, squares, n) {
  return sums.some((sum, c) => squares[c] / n - (sum / n) ** 2 >= 16);
}

/** One rejected frame clears the answer. Require three matching readings to name a dish in video. */
export function createDecision() {
  let last = -1,
    consecutive = 0;
  return {
    reset() {
      last = -1;
      consecutive = 0;
    },
    accept({ margin, detailed, top }, live) {
      if (!Number.isFinite(margin) || margin < 0 || !detailed) {
        last = -1;
        consecutive = 0;
        return false;
      }
      const id = top[0].id;
      consecutive = id === last ? consecutive + 1 : 1;
      last = id;
      return !live || consecutive >= 3;
    },
  };
}
