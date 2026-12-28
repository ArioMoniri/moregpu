# Tensor maths and any Transformers model

Both need a native torch worker (`apps/worker/worker_torch.py`) with `tensor_ops.py`, `modalities.py` and `batching.py` next to it, as in the
worker image. For speech and world models see [SPEECH_AND_WORLD_MODELS.md](SPEECH_AND_WORLD_MODELS.md).

## Tensor programs

```python
from moregpu import MoreGPU
pool = MoreGPU("https://ADMIN:8787", "<admin-token>")

t = pool.torch()
x, w = t(x_numpy), t(w_numpy)
p = t.F.softmax(x @ w, dim=-1)          # recorded, not run
p.numpy()                               # runs on one worker, one round trip

u, s, vh = t.linalg.svd(x, n=3)         # n = how many tensors an operation returns
a, b = t.run(u, s)                      # several results from one run

loss = t.F.cross_entropy(x @ w, labels)
value, (dw,) = loss.backward(w)         # gradients

w = t(w_numpy).keep()                   # stays on the worker after the first run
(t(x1) @ w).numpy(); (t(x2) @ w).numpy()  # w is sent once
w.free()

y = pool.torch().map(lambda t, part: t.softmax(part @ t(w_numpy), dim=-1), big_x)   # big_x in pieces, on all workers at once
```

Over HTTP it is plain data (`$` names a tensor):

```bash
curl -s $BASE/tensor -H "authorization: Bearer $TOKEN" -H "content-type: application/json" -d '{
  "steps": [{"op": "arange", "args": [6], "out": "a"}, {"op": "sum", "args": [{"$": "a"}], "out": "s"}], "outputs": ["s"]}'
```

- **One program runs on one worker.** Programs sent at the same time spread over the workers. `map` splits arrays along their first
  dimension, sends one program per piece and joins the results, so it fits work where the rows do not depend on each other.
- Inputs travel each time unless you `keep()` them. A program that uses a kept tensor goes to the worker that holds it. If that worker
  leaves, or needed the room, the SDK sends or computes the tensor again. A worker keeps at most 2 GiB
  (`MOREGPU_TENSOR_KEEP_BYTES`); the least recently used go first. Over HTTP: `"keep": ["w"]` returns `kept: {"w": "<handle>"}`,
  `{"kept": "<handle>"}` is an input, `"free": ["<handle>"]` releases it, and a handle that is gone gives status 410.
- A program may hold at most 4 GiB of tensors at once (`MOREGPU_TENSOR_MAX_BYTES` on the worker); sizes are checked before allocating.
- Only the operations below run. They are data, never code. In-place operations and `out=` are not offered.
- `seed` makes random operations repeatable on the same kind of device; a CPU and a GPU draw different numbers.
- Indices are checked first, because on CUDA a bad index would destroy the worker's GPU context. A few operations with other such
  traps (`F.ctc_loss`, `F.embedding_bag`, `multinomial`, `bernoulli`, `F.max_unpool*`…) run on the worker's CPU instead.
- An operation the GPU has no kernel for, such as an integer matrix product on CUDA, runs on the worker's CPU.
- dtypes: float16, bfloat16, float32, float64, complex64, complex128, int8–int64, uint8, bool. bfloat16 reaches numpy as float32.

## Any Transformers model

```python
pool.model_load("google-bert/bert-base-uncased", id="bert", task="infer", arch="BertForMaskedLM")
pool.infer("bert", text="The capital of France is [MASK].", top_k=3)["top"]
```

The class is the one the checkpoint's `config.json` names, or `arch`. It must be part of Transformers itself: `trust_remote_code`
is never used. `replicas`, `push`, `dtype` (`f32`, `f16`, `bf16`) and failover work as for any other model.

| Input | |
|---|---|
| `text`, `text_pair` | a string or a list (padded into one batch) |
| `images` | PNG/JPEG bytes or an H×W×3 uint8 array, or a list |
| `audio` | WAV bytes |
| `tensors` | numpy arrays passed to the model by name |

| Option | Gives |
|---|---|
| none | every tensor the model returns; `return` picks some by name |
| `top_k` | labels with scores (classifiers, token classifiers, masked words) |
| `pool`: `mean`, `cls`, `last` | one unit-length embedding per text; also `POST /v1/embeddings` |
| `detect`: threshold | objects with label, score and box |
| `generate`: `{max_new_tokens, num_beams, do_sample, …}` | text from encoder-decoder and image+text models |

`tests/live/wide_live.py` runs real checkpoints of eleven families and checks that each answer is right.

## Batching text requests

With `MOREGPU_BATCH=16` on a worker, up to 16 `/model/generate` and `/model/chat` requests per model decode together. A new request
joins the running batch at the next token, and a finished one leaves at once, so a short question does not wait for a long answer.
Batches decode in turns of about 0.25 s, and other work gets the worker in between. It is off by default and on in the Kubernetes
manifests. In fp32 the answers are the ones each request would get alone; in half precision a near-tie between two words can fall the
other way. The prefix cache works for batched requests too.

Joining needs a plain attention cache: GPT-2, Llama, Mistral, Qwen2 and Qwen3 without a sliding window. For other models, `generate`
requests that are waiting at the same moment are decoded as one batch, and chats run one at a time.

`/model/chat` with `"stream": true` answers with server-sent events: `{"delta": "…"}` while the text is written, then
`{"done": true, "text": …}`, or `{"error": …}`. In the SDK: `pool.chat("Hello", on_text=print)`. If a worker is lost, a greedy answer
continues from another replica; a sampled one that has begun ends with an error, because it could not be repeated.

## Measured

One AWS `g6e.2xlarge` (NVIDIA L40S, 48 GB) with six worker pods sharing the GPU, `WIDE=--large REPLICAS=6 bash scripts/aws_gpu_test.sh run`:

| | |
|---|---|
| Qwen2.5-7B, bf16, one request at a time | 23 tokens/s |
| The same, 16 at once with `MOREGPU_BATCH=16` | 141 tokens/s; 3 of 4 compared answers identical to running alone |
| Qwen2.5-3B, fp16, sharded over the six pods | same 12 tokens as the whole model |
| Whisper large-v3-turbo, a 6 s clip | 0.30 s, no word errors |
| A pod deleted under 24 clients | 411 of 411 requests answered, same tokens |

The six pods share one GPU, so this shows that sharding is correct, not that it is fast. Machines with several GPUs were not tested.
The workers' default 60% duty ceiling was on. These numbers are from before requests could join a running batch.

Joining batches, kept tensors and streaming, December 2026, `tests/live/wide_live.py` with Qwen2.5-0.5B in fp32 and the default 60%
duty ceiling. A10G: an AWS `g5.xlarge` whose two worker pods share the GPU. CPU: a 4-core cloud container.

| | A10G | CPU |
|---|---|---|
| One request at a time | 25 tokens/s | 9 tokens/s |
| 8 at once | 115 tokens/s | 24 tokens/s |
| 16 at once | 193 tokens/s | 31 tokens/s |
| A 4-token request sent while a 192-token one is being written | 0.2 s; the long one took 7.7 s | 0.6 s; 18 s |
| A 1,500-token prompt computed / from the prefix cache / after it moved to main memory | 131 / 59 / 60 ms | 3.0 s / 0.13 s / 0.13 s |
| A 1024×1024 matrix product, matrix sent / kept on the worker | 0.18 / 0.01 s | 0.7 / 0.005 s |
| One tensor program split over two workers | 1.3 times as fast (both share one GPU) | 1.8 times as fast |
| First words of a streamed transcript (Whisper tiny.en, 6 s clip) | 0.05 s | 0.15 s |

On both, 4 of 4 compared batched answers were identical to running alone. Reloading an evicted shard was tested on CPU only.

## Operations

**`t.` (torch)** abs acos acosh add addbmm addcdiv addcmul addmm addmv addr all allclose amax amin aminmax angle any arange argmax
argmin argsort argwhere asin asinh atan atan2 atanh atleast_1d atleast_2d atleast_3d baddbmm bartlett_window bernoulli bincount
bitwise_and bitwise_left_shift bitwise_not bitwise_or bitwise_right_shift bitwise_xor blackman_window block_diag bmm
broadcast_tensors broadcast_to bucketize cartesian_prod cat cdist ceil channel_shuffle cholesky_inverse cholesky_solve chunk clamp
clamp_max clamp_min clone column_stack combinations complex concat conj conj_physical copysign corrcoef cos cosh count_nonzero cov
cross cummax cummin cumprod cumsum cumulative_trapezoid deg2rad diag diag_embed diagflat diagonal diagonal_scatter diff digamma
dist div dot dsplit dstack einsum eq equal erf erfc erfinv exp exp2 expm1 eye fix flatten flip fliplr flipud float_power floor
floor_divide fmax fmin fmod frac frexp full full_like gather gcd ge geqrf gradient gt hamming_window hann_window heaviside histc
histogram hsplit hstack hypot i0 igamma igammac imag index_add index_copy index_fill index_put index_reduce index_select inner
isclose isfinite isin isinf isnan isneginf isposinf isreal istft kaiser_window kron kthvalue lcm ldexp le lerp lgamma linspace log
log10 log1p log2 log_softmax logaddexp logaddexp2 logcumsumexp logdet logical_and logical_not logical_or logical_xor logit
logspace logsumexp lt lu_solve lu_unpack masked_fill masked_scatter masked_select matmul matrix_exp max maximum mean median
meshgrid min minimum mm mode moveaxis movedim msort mul multinomial mv mvlgamma nan_to_num nanmean nanmedian nanquantile nansum
narrow ne neg nextafter nonzero norm normal ones ones_like ormqr outer pca_lowrank permute pinverse pixel_shuffle pixel_unshuffle
polar polygamma positive pow prod put quantile rad2deg rand rand_like randint randint_like randn randn_like randperm ravel real
reciprocal relu remainder renorm repeat_interleave reshape resolve_conj resolve_neg roll rot90 round rsqrt rsub scatter
scatter_add scatter_reduce searchsorted select select_scatter sgn sigmoid sign signbit sin sinc sinh slice_scatter softmax sort
split sqrt square squeeze stack std std_mean stft sub sum svd svd_lowrank swapaxes swapdims t take take_along_dim tan tanh
tensor_split tensordot tile topk trace transpose trapezoid trapz triangular_solve tril tril_indices triu triu_indices true_divide
trunc unbind unflatten unique unique_consecutive unravel_index unsqueeze vander var var_mean vdot view_as_complex view_as_real
vsplit vstack where xlogy zeros zeros_like

**`t.F.` (torch.nn.functional)** adaptive_avg_pool1d adaptive_avg_pool2d adaptive_avg_pool3d adaptive_max_pool1d
adaptive_max_pool2d adaptive_max_pool3d affine_grid alpha_dropout avg_pool1d avg_pool2d avg_pool3d batch_norm bilinear
binary_cross_entropy binary_cross_entropy_with_logits celu conv1d conv2d conv3d conv_transpose1d conv_transpose2d conv_transpose3d
cosine_embedding_loss cosine_similarity cross_entropy ctc_loss dropout dropout2d dropout3d elu embedding embedding_bag
feature_alpha_dropout fold gaussian_nll_loss gelu glu grid_sample group_norm gumbel_softmax hardshrink hardsigmoid hardswish
hardtanh hinge_embedding_loss huber_loss instance_norm interpolate kl_div l1_loss layer_norm leaky_relu linear local_response_norm
log_softmax logsigmoid margin_ranking_loss max_pool1d max_pool2d max_pool3d max_unpool1d max_unpool2d max_unpool3d mish mse_loss
multi_margin_loss multilabel_margin_loss multilabel_soft_margin_loss nll_loss normalize one_hot pad pairwise_distance pdist
pixel_shuffle pixel_unshuffle poisson_nll_loss prelu relu relu6 rms_norm rrelu scaled_dot_product_attention selu sigmoid silu
smooth_l1_loss soft_margin_loss softmax softmin softplus softshrink softsign tanh tanhshrink threshold triplet_margin_loss unfold

**`t.linalg.`** cholesky cholesky_ex cond cross det diagonal eig eigh eigvals eigvalsh householder_product inv inv_ex ldl_factor
ldl_factor_ex ldl_solve lstsq lu lu_factor lu_factor_ex lu_solve matrix_exp matrix_norm matrix_power matrix_rank multi_dot norm
pinv qr slogdet solve solve_ex solve_triangular svd svdvals tensorinv tensorsolve vander vecdot vector_norm

**`t.fft.`** fft fft2 fftfreq fftn fftshift hfft hfft2 hfftn ifft ifft2 ifftn ifftshift ihfft ihfft2 ihfftn irfft irfft2 irfftn
rfft rfft2 rfftfreq rfftn

**`t.special.`** airy_ai bessel_j0 bessel_j1 bessel_y0 bessel_y1 entr erfcx expit gammainc gammaincc gammaln i0 i0e i1 i1e
log_ndtr logsumexp modified_bessel_i0 modified_bessel_i1 modified_bessel_k0 modified_bessel_k1 multigammaln ndtr ndtri polygamma
psi scaled_modified_bessel_k0 scaled_modified_bessel_k1 spherical_bessel_j0 xlog1py zeta

**`t.signal.windows.`** bartlett blackman cosine exponential gaussian general_cosine general_hamming hamming hann kaiser nuttall

**Methods, `x.view(…)`** as_strided bfloat16 bool byte cdouble cfloat char contiguous double expand expand_as float half int long
mH mT new_full new_ones new_zeros repeat reshape_as short sum_to_size to type_as unfold view view_as
