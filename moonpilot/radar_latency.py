"""A radar lead's sensor latency, learned online from near-rest leads.

`radard` composes `vLead = vRel + v_ego_hist[0]`, where the ego speed is taken `CP.radarDelay`
older than "now" so it lines up with when the radar actually measured the range rate. On a car
whose `radarDelay` is 0 — Toyota, and every car without an override — that composition uses the
*current* `vEgo` against a measurement that is `τ` seconds stale, so a stationary target reads
``vLead ≈ aEgo · τ``. Over the 429 near-rest radar samples on route 000003d2 where the ego was
braking or accelerating past 0.6 m/s², the ratio was 0.136 s either way; aligning the ego speed
by 0.16 s cut the stationary target's median |vLead| from 0.20 to 0.07 m/s. The gap (`dRel`) is
stale by the same `τ`, which is the closing the stopping floor then owed at the end — so the
planner adds `applied()` to a *radar* lead's age in `_lead_age`.

On a car whose `radarDelay` already matches the sensor (`0.1` Honda, `0.06` Ford), the same
computation reads `τ ≈ 0`: the residual is what is left after radard's own alignment, so a
learned ~0 is correct and there is no double-count. That is why the old fingerprint dict
(`MOONPILOT_RADAR_LATENCY = {"TOYOTA_RAV4_TSS2": 0.15}`) is unnecessary: the capability is
observable on every radar car, not keyed by name.

Estimation is a signed same-track regression. For one radar track the true speed `v` is constant over a few seconds, so
``vLead = v + aEgo · τ``, and `τ` is the within-track slope of `vLead` on `aEgo`: per `radarTrackId` the samples are
centered on that track's own means, and the centered sums are pooled across tracks (a fixed-effects slope,
``Σ(a - ā)(v - v̄) / Σ(a - ā)²``). A lead's own constant speed — a creeping car, a mis-set stationary target — drops out
with the track mean instead of reading as latency, and zero-mean noise averages to zero instead of being rectified into
a positive one by a one-sided acceptance window. The estimate is signed; only the *applied* value is clamped.

Admission gates, none of which select on the response beyond a wide plausibility band:

- the lead is present and radar (a vision lead has no sensor latency of this kind);
- ``|aEgo| ≥ 0.6`` — the excitation floor the 429-sample measurement used (selecting on the regressor does not bias a slope);
- ``|vLead| ≤ 1.5`` m/s — near rest, so the target's own acceleration is small over the track; wider than
  ``MAX · |aEgo|`` at the strongest braking so the band does not truncate the response it measures;
- everything finite. The same `radarTrackId` in both slots of one frame is one observation, not two.

A track's first admitted sample only sets its mean and carries no slope information, so it is not counted.
Tracks that do not appear in a frame are forgotten (their centered sums stay pooled).

`applied()` is 0.0 until `MIN_SAMPLES` carry slope information *and* the pooled ``Σ(a - ā)²`` reaches `MIN_EXCITATION`
(a slope fitted over a constant acceleration is not identified) — pass-through, i.e. the planner this fork had before —
and clamped to ``[0, MAX]`` after. The pooled sums and count persist atomically in `MoonpilotRadarLatencyEvidence`, so
partial drives retain their actual excitation. Older scalar/count stores contain no excitation and cannot seed the new
regression; the scalar and count are still written as summaries.
"""

import math
from typing import Any


MOONPILOT_RADAR_LATENCY_KEY = "MoonpilotRadarLatency"  # the param the learned value persists in, as FLOAT
MOONPILOT_RADAR_LATENCY_SAMPLES_KEY = "MoonpilotRadarLatencySamples"  # its evidence, as INT
MOONPILOT_RADAR_LATENCY_EVIDENCE_KEY = "MoonpilotRadarLatencyEvidence"  # atomic regression sums and sample count, as JSON
MOONPILOT_RADAR_LATENCY_MAX = 0.3  # s; one-sided ceiling on the *applied* value — past this the projection is longer than
# the window the stopping floor makes decisions over, and a
# wrong high value is the direction that shortens the gap
# at the end of a stop
MOONPILOT_RADAR_LATENCY_MIN_SAMPLES = 50  # slope-carrying frames before the estimate is applied; the RAV4 route
# alone carried 429, so one drive of stop-and-go clears it
MOONPILOT_RADAR_LATENCY_MIN_AEGO = 0.6  # m/s^2; excitation floor, the same one the 429-sample
# measurement used
MOONPILOT_RADAR_LATENCY_NEAR_REST = 1.5  # m/s; |vLead| ceiling for a near-rest target
MOONPILOT_RADAR_LATENCY_MIN_EXCITATION = 18.0  # (m/s^2)^2; pooled within-track Σ(a - ā)² before the slope is trusted:
# at 0.1 m/s of range-rate noise that is a 0.024 s standard error on the slope




class RadarLatencyEstimator:
  """`vLead = v_track + aEgo · τ`, pooled across tracks as a within-track (fixed-effects) slope."""

  def __init__(self):
    self.samples = 0
    self.aa = 0.0  # pooled within-track Σ(a - ā)²
    self.av = 0.0  # pooled within-track Σ(a - ā)(v - v̄)
    self.tracks: dict[int, list[float]] = {}  # radarTrackId -> [n, mean a, mean v], tracks in the latest frame

  @property
  def estimate(self) -> float:
    """The signed pooled slope, s; 0 with no evidence."""
    return self.av / self.aa if self.aa > 0.0 else 0.0

  def seed(self, latency: float, samples: int) -> None:
    """Resume a persisted estimate and its count as pseudo-evidence, so the next boot plans with it from the first
    frame when the count says it was trusted."""
    self.samples = max(int(samples), 0)
    self.aa = float(min(self.samples, MOONPILOT_RADAR_LATENCY_MIN_SAMPLES))
    self.av = self.aa * min(max(float(latency), -MOONPILOT_RADAR_LATENCY_MAX), MOONPILOT_RADAR_LATENCY_MAX)
    self.tracks = {}

  def restore(self, params: Any) -> None:
    evidence = params.get(MOONPILOT_RADAR_LATENCY_EVIDENCE_KEY, return_default=True)
    if not isinstance(evidence, dict):
      return
    samples, aa, av = evidence.get("samples"), evidence.get("aa"), evidence.get("av")
    if isinstance(samples, int) and not isinstance(samples, bool) and samples >= 0 and \
       all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in (aa, av)) and \
       aa >= 0.0 and (aa > 0.0 or av == 0.0):
      self.samples, self.aa, self.av = samples, float(aa), float(av)
      self.tracks = {}

  def persist(self, params: Any) -> None:
    """Persist the actual evidence atomically; the scalar and count are summaries only."""
    if self.samples > 0:
      params.put(MOONPILOT_RADAR_LATENCY_EVIDENCE_KEY, {"samples": self.samples, "aa": self.aa, "av": self.av})
      params.put(MOONPILOT_RADAR_LATENCY_KEY, round(min(max(self.estimate, -MOONPILOT_RADAR_LATENCY_MAX), MOONPILOT_RADAR_LATENCY_MAX), 4))
      params.put(MOONPILOT_RADAR_LATENCY_SAMPLES_KEY, self.samples)

  @property
  def status(self) -> str:
    return "estimated" if self.samples >= MOONPILOT_RADAR_LATENCY_MIN_SAMPLES and self.aa >= MOONPILOT_RADAR_LATENCY_MIN_EXCITATION else "measuring"

  def applied(self) -> float:
    """What `_lead_age` adds to a radar lead's age. Zero until trusted, and bounded after."""
    if self.status != "estimated":
      return 0.0
    return min(max(self.estimate, 0.0), MOONPILOT_RADAR_LATENCY_MAX)

  def update(self, leads, a_ego: float) -> None:
    """One new radarState frame: its `(leadOne, leadTwo)` and the raw `carState.aEgo`. An absent, vision, unexcited or
    implausible lead teaches nothing; a track seen in both slots is one observation."""
    a_ego = float(a_ego)
    seen = {}
    for lead in leads:
      if lead.present and lead.radar:
        seen.setdefault(int(lead.radarTrackId), float(lead.vLead))
    self.tracks = {track: self.tracks[track] for track in seen if track in self.tracks}
    if not math.isfinite(a_ego) or abs(a_ego) < MOONPILOT_RADAR_LATENCY_MIN_AEGO:
      return
    for track, v in seen.items():
      if not math.isfinite(v) or abs(v) > MOONPILOT_RADAR_LATENCY_NEAR_REST:
        continue
      n, mean_a, mean_v = self.tracks.get(track, (0.0, 0.0, 0.0))
      n += 1.0
      delta_a = a_ego - mean_a
      mean_a += delta_a / n
      mean_v += (v - mean_v) / n
      self.tracks[track] = [n, mean_a, mean_v]
      if n > 1.0:  # the first sample only sets the means
        self.aa += delta_a * (a_ego - mean_a)
        self.av += delta_a * (v - mean_v)
        self.samples += 1
