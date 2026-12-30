# Phase 11.9 agent D — sampled MTP policy changes

## Measured / replay analysis

- Phase 11.9 `ref_d2_rt_s42` / `h1_pinned2_d2_rt_s42`, fixed D2 sampled, 1253 measured rounds:
  round mean 10.14 / 10.04 ms (median 9.98 / 9.89 ms); draft 1.119 ms;
  accepted histogram 0:535, 1:293, 2:425, i.e. `q1=0.578`, `q2=0.600`,
  `E[committed]=1.925`, 190.6 tok/s in-round.
- Phase 11.8 controlled verify/draft: D1..D5 round ~8.5/9.8/11.5/12.6/13.8 ms greedy,
  sampled D2 adds ~0.33 ms. Existing greedy direct prior `1.10 + 0.20*depth`
  relative to loaded off (~6.8 ms) matches this slope; generic `1 + 0.4*depth`
  overstates D2-D5 sampled cost and distorts startup selection.
- Current controller in closed-loop CPU simulation on a measured-histogram D2 trace
  (`q=[.578,.6,.55,.5,.45]`, costs 8.9/10.1/11.5/12.8/14.0, off 6.8 ms, 12 seeds x 6000 rounds):
  rate 0.1794 tok/ms, 26.5% off rounds, 3.3% backoff rounds, 6.3% D1.
  After changes: 0.1856 tok/ms, 0.1% off, 0% backoff, D2 80.4%, D1 17.5%, D3 2.0%.
  Best fixed D2 is 0.1906. High-acceptance trace (`q=.70`) 0.2083 -> 0.2136;
  strong trace (`q=.78,.75,.72,.68,.62`) 0.2291 -> 0.2331; low traces stay ~off
  (0.1460 vs off 0.1471). Simulation is synthetic; GPU numbers still needed.

## Exact changes in `nc_mtp_policy.hpp`

1. `estimate_ms`: sampled neural short-context (`source==1, depth>0, regime==0, mode==1`)
   uses the measured-calibration prior `base * (1.10 + 0.20*depth)`, same as the
   direct-verify greedy prior; generic `1+0.4*depth` stays for long contexts/suffix.
   Startup after warmup off (observed ~6.8 ms) selects D2 directly.
2. `observe`: removed `zero_accept_streak_ >= 3` hard loss (and member). Loss/backoff
   is driven only by posterior expected committed tokens/ms vs loaded-off rate with
   `kLossMargin`; a 3-round zero streak (~7.5% likely on D2 at p0=.42) no longer causes
   cooldown=2 + 8-round neural probe blockade.
3. `choose` hysteresis: immediate downshift now only for dropping to Off; switching
   between speculative actions/depths requires the `kHysteresis` margin, preventing
   noisy posterior D2->D1 flapping. D1 vs D2 still selected by posterior expected
   tokens/ms, so genuinely low conditional survival falls back to D1/off.

## Tests in `hip/nc_mtp_policy_test.cpp`

- Added `test_sampled_prior_and_posterior_backoff`: sampled warmup then startup chooses
  Neural D2; calibrated prior monotone; three zero-accept D2 rounds do not trigger
  loss/cooldown; sustained rejection eventually triggers posterior loss + off/cooldown.
- Updated high-to-low and suffix backoff loops to allow posterior confirmation
  (120/240 rounds) instead of forcing a 3-round streak loss; accepted economic
  abandonment as suffix backoff. All tests pass with local CPU g++ (no CUDA/ninja).

## Predicted impact and risks

- Expected aggregate gain on sampled Krater write workload: primarily recovery of
  ~20-25% off-round waste from spurious backoffs and removal of D1 startup/probe
  detours, moving AUTO5 from 179.78 toward/above fixed D2 189.35; exact result depends
  on real per-task q3..q5 and tail probing.
- Risks: sampled prior calibration is for TP2 profile C short context; other configs
  may have different intercept/slope. Posterior loss reacts slower than old streak
  trigger on abrupt changepoints after long high-accept history (by design; avoids
  false backoffs), and suffix can be economically abandoned before a hard loss round.
- Still needs GPU validation by lead: rebuild, CPU ctest, fixed-seed sampled AUTO5
  aggregate vs fixed D2 and held-out prompts, plus policy trace of backoffs/off/depth mix.
