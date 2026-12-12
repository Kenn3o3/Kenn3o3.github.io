// Shared by the offline point sampler and the WebGL renderer.
export const magic = 0x3150574b; // KWP1
export const maxJoints = 48;
export const fps = 30;

// Store small differences between adjacent indices or consecutive poses.
// Integer typed arrays wrap on overflow in both directions.
export function differences(values, stride = 1) {
  for (let i = values.length - 1; i >= stride; i--) values[i] -= values[i - stride];
  return values;
}
export function restore(values, stride = 1) {
  for (let i = stride; i < values.length; i++) values[i] += values[i - stride];
  return values;
}

export function sequence(seed) {
  function random() {
    seed ^= seed << 13; seed ^= seed >>> 17; seed ^= seed << 5;
    return (seed >>> 0) / 4294967296;
  }
  random.state = () => seed;
  return random;
}

export function vertexIds({ index }, face) {
  const start = 3 * face;
  return index ? [index.getX(start), index.getX(start + 1), index.getX(start + 2)] : [start, start + 1, start + 2];
}

export function barycentric(random) {
  const u = Math.sqrt(random()), v = random();
  return [1 - u, u * (1 - v), u * v];
}
