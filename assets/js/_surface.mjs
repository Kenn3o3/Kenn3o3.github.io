// The build selects samples. The renderer reuses the same triangle coordinates
// and random sequence to recover exact positions, normals and skin weights.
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
