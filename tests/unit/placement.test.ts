import { describe, expect, it } from 'vitest';
import { PrefixIndex, pickReplica, splitLayersByMemory } from '../../apps/coordinator/placement.ts';

describe('splitLayersByMemory (exo-style memory-weighted pipeline split)', () => {
  it('gives equal nodes an even split', () => {
    expect(splitLayersByMemory(12, [8000, 8000, 8000])).toEqual([4, 4, 4]);
  });
  it('weights a heterogeneous fleet by free memory', () => {
    expect(splitLayersByMemory(32, [24_000, 8_000])).toEqual([24, 8]);
  });
  it('always sums to nLayer and never starves a stage', () => {
    for (const mems of [[100_000, 1, 1], [3, 5, 7, 11], [1, 1, 1, 1, 1]]) {
      for (const n of [5, 7, 12, 61]) {
        const s = splitLayersByMemory(n, mems);
        expect(s.reduce((a, b) => a + b, 0)).toBe(n);
        expect(Math.min(...s)).toBeGreaterThanOrEqual(1);
      }
    }
  });
  it('uses at most nLayer stages', () => {
    expect(splitLayersByMemory(2, [10, 10, 10])).toEqual([1, 1]);
  });
  it('treats an unreported node as an average one, and all-unreported as even', () => {
    expect(splitLayersByMemory(12, [6000, undefined, 6000])).toEqual([4, 4, 4]);
    expect(splitLayersByMemory(9, [undefined, 0, undefined])).toEqual([3, 3, 3]);
  });
  it('rejects a model with no layers or an empty fleet', () => {
    expect(() => splitLayersByMemory(0, [1])).toThrow();
    expect(() => splitLayersByMemory(4, [])).toThrow();
  });
});

const seq = (n: number, from = 0) => Array.from({ length: n }, (_, i) => i + from);

describe('PrefixIndex', () => {
  it('remembers as many prompts as the worker says it keeps', () => {
    const ix = new PrefixIndex(1, 1);
    for (const t of [1, 2, 3]) ix.record('w', 'm', [t], 2);
    expect([1, 2, 3].map((t) => ix.overlap('w', 'm', [t]))).toEqual([0, 1, 1]);
  });
  it('matches only whole leading blocks', () => {
    const ix = new PrefixIndex(4);
    ix.record('w1', 'm', seq(10)); // blocks [0..3][4..7]; the partial tail is not indexed
    expect(ix.overlap('w1', 'm', seq(10))).toBe(2);
    expect(ix.overlap('w1', 'm', [...seq(4), 99, 99, 99, 99])).toBe(1);
    expect(ix.overlap('w1', 'm', seq(8, 1))).toBe(0);
  });
  it('isolates workers and models', () => {
    const ix = new PrefixIndex(4);
    ix.record('w1', 'm', seq(8));
    expect(ix.overlap('w2', 'm', seq(8))).toBe(0);
    expect(ix.overlap('w1', 'other', seq(8))).toBe(0);
  });
  it('remembers as many prompts as the worker caches, and no more', () => {
    const ix = new PrefixIndex(4, 1);
    ix.record('w1', 'm', seq(8));
    ix.record('w1', 'm', seq(8, 100));
    expect(ix.overlap('w1', 'm', seq(8))).toBe(0);
    expect(ix.overlap('w1', 'm', seq(8, 100))).toBe(2);
  });
  it('forgets a departed worker and an unloaded model', () => {
    const ix = new PrefixIndex(4);
    ix.record('w1', 'a', seq(8)); ix.record('w1', 'b', seq(8)); ix.record('w2', 'a', seq(8));
    ix.drop('w1', 'a');
    expect(ix.overlap('w1', 'a', seq(8))).toBe(0);
    expect(ix.overlap('w1', 'b', seq(8))).toBe(2);
    ix.drop('w1');
    expect(ix.overlap('w1', 'b', seq(8))).toBe(0);
    expect(ix.overlap('w2', 'a', seq(8))).toBe(2);
  });
});

describe('pickReplica (Dynamo-style cost: weight * uncached prefill blocks + active load)', () => {
  it('prefers the replica that already holds the prefix', () => {
    expect(pickReplica([{ id: 'a', overlap: 0, active: 0 }, { id: 'b', overlap: 6, active: 0 }], 8)).toBe('b');
  });
  it('spills to an idle replica once load outweighs the cache hit', () => {
    expect(pickReplica([{ id: 'a', overlap: 2, active: 5 }, { id: 'b', overlap: 0, active: 0 }], 8)).toBe('b');
  });
  it('balances by load when nothing is cached, breaking ties by least served', () => {
    expect(pickReplica([{ id: 'a', overlap: 0, active: 2 }, { id: 'b', overlap: 0, active: 1 }], 4)).toBe('b');
    expect(pickReplica([{ id: 'a', overlap: 0, active: 0, served: 3 }, { id: 'b', overlap: 0, active: 0, served: 1 }], 4)).toBe('b');
  });
  it('weight 0 ignores the cache entirely', () => {
    expect(pickReplica([{ id: 'a', overlap: 8, active: 1 }, { id: 'b', overlap: 0, active: 0 }], 8, 0)).toBe('b');
  });
  it('returns undefined with no replicas', () => { expect(pickReplica([], 3)).toBeUndefined(); });
});
