const size = 224;
const area = size * size;

// RGBA camera data is 8-bit. Round exactly once as in the original Float32 input.
const lookup = (mean, std) =>
  Float32Array.from({ length: 256 }, (_, i) => (i / 255 - mean) / std);
export const red = lookup(0.485, 0.229),
  green = lookup(0.456, 0.224),
  blue = lookup(0.406, 0.225);

export function normalize(pixels) {
  const values = new Float32Array(3 * area);
  for (let i = 0, j = 0; i < area; i++, j += 4) {
    values[i] = red[pixels[j]];
    values[i + area] = green[pixels[j + 1]];
    values[i + 2 * area] = blue[pixels[j + 2]];
  }
  return values;
}
