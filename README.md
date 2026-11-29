# Vibration Trend Classification and Onset Estimation

![main](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)
![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/picusoi466-bit/vibration-trend/rank.svg)
![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/picusoi466-bit/vibration-trend/reward.svg)

Classifies a vibration series' baseline trend and estimates when the
change starts. Standard library only, deterministic, no network, no clock.

## Labels

- `sustained_rise` — the baseline keeps rising through the end (linear,
  accelerating, two-stage, or slowing but still rising).
- `step_stable` — the baseline moves to a persistent higher plateau
  (abruptly, across an inactive period, or along a finite ramp).
- `spike_recovery` — a genuine multi-reading, multi-day elevation peaks
  and then recovers fully or mostly toward the earlier baseline.
- `no_change` — the baseline stays essentially unchanged, including
  negligible drift; temporary effects alone do not count.
- `insufficient_data` — fewer than 15 active readings, an active span
  under 14 days, or a clear upward departure only at the very end with
  2–5 elevated readings (rules A/B/C).

## Method

1. Split active from inactive (floor) readings: in log space the floor
   sits below the operating level, separated by a multiplicative gap.
2. Rules A/B first, then remove isolated glitches for baseline work.
3. Bin the clean active readings (at most 5 days wide) and smooth with
   a ±3 day rolling median.
4. Classify: a single mid-series peak that recovers is a spike; an end
   level clearly above the start level is a change. Rise vs step is
   decided by how much better a line fits the post-split region than a
   constant, plus a significant fitted rise.
5. Onset: a flat-plus-quadratic breakpoint for a rise; for a step, the
   two-mean split refined on the raw readings, or a ramp-aware fit when
   the jump at the split is small, with a gap midpoint when the
   transition falls in a sampling gap; the rising-edge crossing for a
   spike.
6. Confirmation: a change needs ≥ 6 readings spanning ≥ 10 days before
   onset and ≥ 7 readings spanning ≥ 14 days after it.

## Usage

`main.py` reads one UTF-8 JSON line per `.in` file in
`MAKEFUN_INPUT_DIR` (default `/input`) and writes one UTF-8 JSON line
per matching `.out` file in `MAKEFUN_OUTPUT_DIR` (default `/output`).
Each case runs in well under the 1.2 s cap (0.007 s on the public
examples, 0.22 s on a 30,000-reading / 3,650-day series).

## Validation

- All 8 public examples pass with the kit's official checker.
- 19/20 synthetic cases pass (gaps, floor readings, glitches, restart
  transients, cycles, heavy-tailed noise, boundary rules B and C). The
  one miss is a deliberately pathological accelerating rise whose slope
  is zero at its onset, so the rise stays below the noise floor for
  ~5 days after the true onset.
- Two runs over all examples produce byte-identical output.
