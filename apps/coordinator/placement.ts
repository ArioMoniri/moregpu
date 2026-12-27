// Pure placement + routing decisions, kept free of I/O so they are unit-tested directly (tests/unit/placement.test.ts).
// server.ts imports this by relative path, which also resolves when the server is run from its raw URL.

/**
 * Split `nLayer` decoder layers into contiguous stages proportional to each node's free memory (the idea behind exo's
 * memory-weighted pipeline placement). Every stage gets at least one layer; at most `nLayer` stages are used. A node
 * that reports no memory counts as an average one, so an all-unreported fleet falls back to an even split.
 */
export function splitLayersByMemory(nLayer: number, memMB: (number | undefined)[]): number[] {
  if (!(Number.isInteger(nLayer) && nLayer >= 1)) throw new Error(`nLayer must be a positive integer (got ${nLayer})`);
  if (memMB.length === 0) throw new Error('no workers to place layers on');
  const mems = memMB.slice(0, nLayer);
  const known = mems.filter((m): m is number => m !== undefined && Number.isFinite(m) && m > 0);
  const avg = known.length ? known.reduce((a, b) => a + b, 0) / known.length : 1;
  const weights = mems.map((m) => (m !== undefined && Number.isFinite(m) && m > 0 ? m : avg));
  const total = weights.reduce((a, b) => a + b, 0);
  const ideal = weights.map((w) => (w / total) * nLayer);
  const out = ideal.map((x) => Math.max(1, Math.floor(x)));
  // Hand out (or claw back) the rounding difference one layer at a time, always to the stage furthest from its ideal.
  for (let diff = nLayer - out.reduce((a, b) => a + b, 0); diff !== 0; diff -= Math.sign(diff)) {
    let best = -1;
    for (let i = 0; i < out.length; i++) {
      if (diff < 0 && out[i]! <= 1) continue;
      if (best < 0 || (ideal[i]! - out[i]!) * Math.sign(diff) > (ideal[best]! - out[best]!) * Math.sign(diff)) best = i;
    }
    out[best]! += Math.sign(diff);
  }
  return out;
}

/** Tracks which prompt prefixes each worker is likely to still hold, as chained hashes of fixed-size blocks. */
export class PrefixIndex {
  private readonly held = new Map<string, Map<string, number[][]>>(); // worker → model → recent prompts' block hashes
  constructor(private readonly blockSize = 16, private readonly maxPrompts = 4) {}

  /** Each hash covers its block AND everything before it, so equal hashes mean equal prefixes. */
  private hashes(tokens: ArrayLike<number>): number[] {
    const out: number[] = [];
    let a = 0x811c9dc5, b = 0x9e3779b9;
    for (let i = 0; i + this.blockSize <= tokens.length; i += this.blockSize) {
      for (let j = i; j < i + this.blockSize; j++) {
        a = Math.imul(a ^ tokens[j]!, 0x01000193) >>> 0;
        b = Math.imul(b ^ (tokens[j]! + 0x7f4a7c15), 0x85ebca6b) >>> 0;
      }
      out.push((a & 0x1fffff) * 0x100000000 + b); // 53 bits
    }
    return out;
  }

  blocks(length: number): number { return Math.ceil(length / this.blockSize); }

  record(worker: string, model: string, tokens: ArrayLike<number>, keeps = this.maxPrompts): void {
    const models = this.held.get(worker) ?? new Map<string, number[][]>();
    this.held.set(worker, models);
    const prompts = models.get(model) ?? [];
    models.set(model, prompts);
    prompts.push(this.hashes(tokens));
    while (prompts.length > keeps) prompts.shift();
  }

  /** Number of leading blocks of `tokens` this worker should have cached. */
  overlap(worker: string, model: string, tokens: ArrayLike<number>): number {
    const prompts = this.held.get(worker)?.get(model);
    if (!prompts?.length) return 0;
    const want = this.hashes(tokens);
    let best = 0;
    for (const p of prompts) {
      let n = 0;
      while (n < want.length && n < p.length && want[n] === p[n]) n++;
      best = Math.max(best, n);
    }
    return best;
  }

  drop(worker: string, model?: string): void {
    if (model === undefined) this.held.delete(worker);
    else this.held.get(worker)?.delete(model);
  }
}

export interface ReplicaLoad { id: string; overlap: number; active: number; served?: number }

/**
 * Choose the replica with the lowest cost = overlapWeight × (prompt blocks it must still prefill) + requests in flight.
 * Same shape as NVIDIA Dynamo's KV router; ties go to the replica that has served least, then to the first listed.
 */
export function pickReplica(replicas: ReplicaLoad[], promptBlocks: number, overlapWeight = 1): string | undefined {
  let best: ReplicaLoad | undefined, bestCost = Infinity;
  for (const r of replicas) {
    const cost = overlapWeight * Math.max(0, promptBlocks - r.overlap) + r.active;
    if (cost < bestCost || (cost === bestCost && (r.served ?? 0) < (best?.served ?? 0))) { best = r; bestCost = cost; }
  }
  return best?.id;
}
