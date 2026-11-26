# State-aware block selection: desk gates

Pre-registered: the gates and thresholds below were fixed before any pilot. A pilot runs only if all three gates pass.

## Idea

Choose the blocks that a sparse attention layer keeps by their predicted impact on the recurrent input of the downstream recurrent layers, instead of by attention mass. The existing selection (PinPoint and the small-model harness) keeps, per query head, the top-n blocks by block-max exact score (a mass proxy), plus sink and recent blocks.

## Gate 1: proof sketch (the objective is derived and the new rule minimises it)

Notation. A recurrent layer (Gated DeltaNet) has per-head state S with step `S' = g (I - b k k^T) S + b k v^T`, `g = exp(log-decay)` in (0, 1), `b` in (0, 1), `||k|| = 1` (Mamba-2: `S' = exp(dt A) S + dt x B^T`, J scalar). An upstream error `eps_t` from sparse attention changes the layer inputs; to first order the state error obeys `dS_{t+1} = J_t dS_t + B_t eps_t`, so `dS_T = sum_t Phi_{T,t} B_t eps_t` with `Phi_{T,t} = J_{T-1} ... J_{t+1}`. Since `||I - b k k^T||_2 <= 1`, `||Phi_{T,t}|| <= rho_{T,t} = prod_u g_u` (the retention of the head), hence `||dS_T|| <= sum_t rho_{T,t} ||B_t eps_t||`, with `||B_t eps|| ~ b ||W_v A eps||` (value path; key and gate paths add smaller terms). Define the linear map `T = sum over heads of sqrt(rho_h b_h) W_v^h A` (A = downstream normalisation and residual path). The measurable parts (homogeneous propagation J and retention) are tested in the small-model experiment (H7a, H7b).

Attention error of a block selection. With block masses `m_b` (sum 1), block outputs `o_b`, kept set K and kept-renormalised output `o~`: `eps = o~ - o = sum_{b not in K} m_b (o~ - o_b)` (exact). By the triangle inequality, `||T eps|| <= sum_{b not in K} m_b ||T(o~ - o_b)||`.

Result. The bound is separable over dropped blocks, so for a fixed number of kept blocks it is minimised by keeping the blocks with the largest `s_b = m_b ||T(o~ - o_b)||` (greedy is optimal for a separable cardinality-constrained bound; `o~` is approximated by the sink + recent + kept output). Mass selection keeps the largest `m_b`, i.e. it minimises the same bound with `||T(o~ - o_b)||` replaced by a constant; the two rules coincide iff that factor is constant over blocks, and otherwise the new rule has a strictly smaller bound by construction. Not shown: first order only; T taken from the nearest downstream recurrent layer; the bound can be loose; whether a smaller bound gives a smaller measured error is exactly the pilot question.

## Gate 2: cost

Extra state per layer: for each block and query head one r-dimensional vector `u_b = T W_o^h vbar_b` (r = 32 <= head dim 128; `vbar_b` = block mean value), i.e. `Hq * r` floats per block against `2 * Hkv * D * 128` floats of KV per block: Qwen3.5-0.8B (Hq 8, Hkv 2, D 256): 256 / 131,072 = 0.20%; Nemotron-H (32, 8, 128): 1,024 / 262,144 = 0.39%. Extra compute per selection: `nb * r` multiply-adds per query head (nb = 32 blocks at 4K) against `nb * D` for block scoring, at most 25% of the scoring cost; in PinPoint the selection is pinned (done once after warm-up), so it is paid once per answer. Threshold fixed in advance: memory <= 2%, compute <= 1x scoring.

## Gate 3: documented math difference from existing selection

(a) Analytic. Mass and Quest-type scores depend on q.k only. VATP (Guo et al., EMNLP 2024, arXiv 2406.12335) multiplies the attention score by the l1 norm of the value vector (token level, context-free). The proposed score `s_b = m_b ||T(o~ - o_b)||` differs in two ways: it uses the deviation of the block output from the kept output (a block whose values equal the kept output costs nothing to drop, whatever its norm), and it measures it in the metric T induced by the downstream recurrent input and retention. Novelty against the literature is not asserted; the claim is only a difference in math from the selection used here.

(b) Empirical, pre-registered, measured before any pilot (CPU, Qwen3.5-0.8B-Base, 3 of the 16 prompts, decode step 32, all attention layers and query heads, equal number of kept blocks, anchors excluded for both rules): mean Jaccard overlap of the kept block sets (mass versus new) and the bound value `B(K) = sum_{b not in K} m_b ||T(o~ - o_b)||` for both. **Gate 3 passes only if mean overlap <= 0.90 AND the mean relative reduction of B is >= 10%.** T uses the typical retention of each downstream head (g at zero input, b = 0.5) and the value rows of the next recurrent layer after its input-norm weight.

## Measured outcome

3 prompts x 4 attention layers x 8 query heads = 120 cells, equal n = 2 blocks. Mean Jaccard overlap 0.78 (67.5% of cells select identical blocks); mean bound B: mass 0.1174, state-aware 0.1151, a reduction of 2.0% (median per-cell reduction 0.0); exact `||T eps||`: 0.0919 versus 0.0889, a reduction of 3.2%. Threshold was overlap <= 0.90 AND reduction >= 10%: overlap passes, reduction fails.

**Gate 3: FAIL. Gates 1 and 2 passed; the pilot is NOT run**, as pre-registered. Reading: the rules differ in the blocks they pick in about a third of the cells, but the picks that differ carry nearly the same T-weighted error, so the idea has no room to help at this sparsity on this model. The paper stays diagnostic on this point. Caveats: 3 prompts, one decode step, T approximated from the nearest downstream recurrent layer with typical retention (attention output gate ignored).
