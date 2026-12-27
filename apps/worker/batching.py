"""
batching.py — continuous batching for text requests (MOREGPU_BATCH=N).

One Engine per resident model. Its running requests share a left-padded key/value cache and advance one token per step; a new
request is prefilled and joins between two steps, and a finished one leaves at once. The worker calls `run()` in short turns, so
other work on the compute thread (a tensor program, speech, another model) gets in between.

Greedy requests get the tokens they would get alone, up to floating-point rounding: in half precision a near-tie between two
tokens can fall the other way in a batch.
"""
from __future__ import annotations
import time

import torch
import torch.nn.functional as F

FAMILIES = ("gpt2", "llama", "mistral", "qwen2", "qwen3")
GROUP_PREFILL = 512  # prompts up to this length are prefilled together; longer ones alone, so padding cannot blow up memory


def supports(model) -> bool:
    """Only plain full-attention caches can be padded, joined and cut at any token (no sliding window, no recurrent state)."""
    c = model.config
    if getattr(c, "model_type", "") not in FAMILIES: return False
    if getattr(c, "sliding_window", None) and getattr(c, "use_sliding_window", True): return False
    return set(getattr(c, "layer_types", None) or ["full_attention"]) == {"full_attention"}


def stop_ids(model) -> set:
    eos = getattr(model.generation_config, "eos_token_id", None)
    if eos is None: eos = getattr(model.config, "eos_token_id", None)
    return set(eos if isinstance(eos, (list, tuple)) else [] if eos is None else [eos])


def cache_tensors(cache) -> list:
    return [(l.keys, l.values) for l in cache.layers]


def cache_from(kvs):
    """A cache over these tensors. Extending it allocates new ones, so the originals may be shared."""
    from transformers import DynamicCache
    c = DynamicCache()
    for i, (k, v) in enumerate(kvs): c.update(k, v, i)
    return c


# generation_config settings the engine does not implement; a chat with a model that uses one goes through generate()
_PLAIN = {"num_beams": (None, 1), "no_repeat_ngram_size": (None, 0), "min_length": (None, 0), "min_new_tokens": (None, 0), "suppress_tokens": (None, []),
          "begin_suppress_tokens": (None, []), "bad_words_ids": (None, []), "forced_bos_token_id": (None,), "forced_eos_token_id": (None,), "min_p": (None, 0.0),
          "typical_p": (None, 1.0), "epsilon_cutoff": (None, 0.0), "eta_cutoff": (None, 0.0), "exponential_decay_length_penalty": (None,), "sequence_bias": (None,),
          "guidance_scale": (None, 1.0), "penalty_alpha": (None, 0.0), "encoder_repetition_penalty": (None, 1.0)}


def plain_generation(model) -> bool:
    return all(getattr(model.generation_config, k, None) in ok for k, ok in _PLAIN.items())


def processors(model, sample: bool, temperature: float, top_p: float) -> list:
    """What generate() would apply to the scores of a chat with this checkpoint, in the same order."""
    from transformers import RepetitionPenaltyLogitsProcessor, TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper
    g, out = model.generation_config, []
    pen = getattr(g, "repetition_penalty", None)
    if pen not in (None, 1.0): out.append(RepetitionPenaltyLogitsProcessor(float(pen)))
    if sample:
        k = getattr(g, "top_k", None); k = 50 if k is None else int(k)
        if temperature != 1.0: out.append(TemperatureLogitsWarper(temperature))
        if k > 0: out.append(TopKLogitsWarper(k))
        if top_p < 1.0: out.append(TopPLogitsWarper(top_p))
    return out


class Row:
    """One request. `done(result)` or `fail(exception)` is called exactly once; `on_tokens(ids)` after every new token."""

    def __init__(self, ids: list, n: int, done, fail, procs=(), sample=False, on_tokens=None):
        self.ids, self.n, self.done, self.fail, self.procs, self.sample, self.on_tokens = list(ids), n, done, fail, list(procs), sample, on_tokens
        self.toks: list = []; self.reused = 0; self.batched = 1; self.t0 = time.perf_counter()

    @property
    def held(self) -> int:
        """Tokens of this request in the cache (the newest token has not been fed yet)."""
        return len(self.ids) + len(self.toks) - 1


class Engine:
    def __init__(self, model, dev: str, size: int, prefix_take=None, prefix_keep=None):
        self.model, self.dev, self.size = model, dev, size
        self.take, self.keep = prefix_take, prefix_keep
        self.stops = stop_ids(model)
        self.rows: list[Row] = []; self.cache = None; self.mask = None

    # -- the public turn
    @torch.no_grad()
    def run(self, seconds: float, more) -> None:
        """Admit what `more(free_places)` returns and decode, until nothing is left or the turn is over."""
        end = time.perf_counter() + seconds
        while True:
            new = more(self.size - len(self.rows)) if len(self.rows) < self.size else []
            if new: self._admit(new)
            if not self.rows: return
            self._step()
            if time.perf_counter() >= end: return

    @torch.no_grad()
    def finish(self) -> None:
        """Complete the running requests without taking new ones (before the model is evicted or unloaded)."""
        try:
            while self.rows: self._step()
        except Exception as e: self.abort(e)

    def abort(self, e: BaseException) -> None:
        rows, self.rows, self.cache, self.mask = self.rows, [], None, None
        for r in rows: r.fail(e)

    # -- internals
    def _forward(self, ids, mask, pos, cache):
        o = self.model(input_ids=ids, attention_mask=mask, position_ids=pos, past_key_values=cache, use_cache=True, logits_to_keep=1)
        return o.logits[:, -1].float(), o.past_key_values

    def _admit(self, new: list) -> None:
        together = []
        self.rows.extend(new)  # from here on, abort() reaches them
        joined = self.rows[:len(self.rows) - len(new)]
        for r in new:
            hit, r.reused = self.take(r.ids) if self.take else (None, 0)
            if hit is None and len(r.ids) <= GROUP_PREFILL: together.append((r, None))
            else: joined = self._prefill([(r, hit)], joined)
        if together: joined = self._prefill(together, joined)
        self.rows = joined
        self._retire()

    def _prefill(self, group: list, joined: list) -> list:
        from transformers import DynamicCache
        rows = [r for r, _ in group]; hit, skip = group[0][1], rows[0].reused  # a hit always comes alone
        width = max(len(r.ids) for r in rows)
        ids = torch.tensor([[0] * (width - len(r.ids)) + r.ids[skip:] for r in rows], device=self.dev)
        mask = torch.tensor([[0] * (width - len(r.ids)) + [1] * len(r.ids) for r in rows], device=self.dev)
        pos = (mask.cumsum(-1) - 1).clamp(min=0)[:, skip:]
        logits, cache = self._forward(ids, mask, pos, hit if hit is not None else DynamicCache())
        if joined:
            old, new = cache_tensors(self.cache), cache_tensors(cache); a, b = self.mask.shape[1], width; L = max(a, b)
            pad = lambda t, n: F.pad(t, (0, 0, L - n, 0)) if L > n else t
            self.cache = cache_from([(torch.cat([pad(k, a), pad(K, b)]), torch.cat([pad(v, a), pad(V, b)])) for (k, v), (K, V) in zip(old, new)])
            self.mask = torch.cat([F.pad(self.mask, (L - a, 0)), F.pad(mask, (L - b, 0))])
        else: self.cache, self.mask = cache, mask
        joined = joined + rows
        self._pick(rows, logits)
        for r in joined: r.batched = max(r.batched, len(joined))
        if self.keep:  # requests that share a long beginning arrive together: let the next one reuse it already
            L = self.mask.shape[1]; first = len(joined) - len(rows)
            for i, r in enumerate(rows): self._remember(first + i, r.ids, L)
        return joined

    def _remember(self, i: int, toks: list, L: int) -> None:
        self.keep(toks, [(k[i:i + 1, :, L - len(toks):].clone(), v[i:i + 1, :, L - len(toks):].clone()) for k, v in cache_tensors(self.cache)])

    def _pick(self, rows: list, logits) -> None:
        best = logits.argmax(-1).tolist()
        for i, r in enumerate(rows):
            tok = best[i]
            if r.procs:
                s, seen = logits[i:i + 1], torch.tensor([r.ids + r.toks], device=self.dev)
                for p in r.procs: s = p(seen, s)
                tok = int(torch.multinomial(s.softmax(-1), 1) if r.sample else s.argmax())
            elif r.sample: tok = int(torch.multinomial(logits[i].softmax(-1), 1))
            r.toks.append(tok)
            if r.on_tokens: r.on_tokens(r.toks)

    def _step(self) -> None:
        ids = torch.tensor([[r.toks[-1]] for r in self.rows], device=self.dev)
        pos = torch.tensor([[r.held] for r in self.rows], device=self.dev)
        self.mask = F.pad(self.mask, (0, 1), value=1)
        logits, self.cache = self._forward(ids, self.mask, pos, self.cache)
        self._pick(self.rows, logits)
        self._retire()

    def _retire(self) -> None:
        over = [len(r.toks) >= r.n or r.toks[-1] in self.stops for r in self.rows]
        if not any(over): return
        L = self.mask.shape[1]
        gone = [r for r, o in zip(self.rows, over) if o]
        if self.keep:
            for i, r in enumerate(self.rows):
                if over[i]: self._remember(i, (r.ids + r.toks)[:r.held], L)
        stay = [i for i, o in enumerate(over) if not o]
        self.rows = [self.rows[i] for i in stay]
        if not stay: self.cache = self.mask = None
        else:
            cut = L - max(r.held for r in self.rows); at = torch.tensor(stay, device=self.dev)  # drop padding nobody needs any more
            self.cache = cache_from([(k.index_select(0, at)[:, :, cut:], v.index_select(0, at)[:, :, cut:]) for k, v in cache_tensors(self.cache)])
            self.mask = self.mask.index_select(0, at)[:, cut:]
        for r in gone: r.done(r)
