# Loss-aware redesign: compensating for component ESR (v0.9.9)

## The problem
The closed-form L/Pi/T/Multi-L designs give lossless values. Real parts have
ESR, which Matchnet models with constant Q: R = |X|/Qu. Adding that ESR to
the ideal values detunes the network, so even with exact values Zin ≠ ZS* at
f₀. For example, a Pi network (loaded Q 3) built with Qu = 30 parts has only
18.3 dB return loss at f₀ instead of a perfect match.

## What was tried
All cases use ZS = 50 Ω, ZL = 10 − j15 Ω, f₀ = 100 MHz, exact values, and the
same Qu for the inductors and capacitors. Losses are total transducer loss at f₀.

| Design | Qu | Uncompensated: RL / loss | Match-compensated: loss | Max gain, values free |
|---|---|---|---|---|
| L | 30 | 22.5 dB / 0.767 dB | 0.773 dB | 0.741 dB (RL 21.6 dB) |
| L | 10 | 14.6 dB / 2.143 dB | 2.180 dB | 1.928 dB (RL 13.1 dB) |
| Pi, Q 3 | 30 | 18.3 dB / 1.250 dB | 1.287 dB | 0.741 dB, but collapses to an L |
| Pi, Q 8 | 30 | 10.3 dB / 3.277 dB | 3.865 dB | 0.741 dB, but collapses to an L |
| T, Q 3 | 30 | 19.2 dB / 1.306 dB | 1.327 dB | 0.741 dB, but collapses to an L |
| Multi-L (4) | 30 | 25.2 dB / 0.845 dB | 0.849 dB | ~0.73 dB, sections collapse |

1. **Match compensation:** re-solve the L and C values so the lossy network
   gives Zin = ZS* exactly at f₀. It works in every case, including absurdly
   low Q, and RL becomes perfect.
2. **Maximum gain (minimum total loss) with all values free:** for Pi, T and
   Multi-L the optimiser drives one element to zero, leaving the best
   L network. Lower loss here means a lower loaded Q, which is a topology and
   bandwidth decision, not a value correction.
3. **Maximum gain with the loaded Q held:** this was worse than the
   uncompensated design and is not useful.

## Conclusions
* **Fixed Q:** at a fixed loaded Q, the ideal values are already close to the
  lowest-loss choice. Dissipated loss is set by loaded Q ÷ part Qu, and value
  tweaks cannot remove it.
* **What compensation can fix:** the input match (RL/VSWR at the source).
  This matters for a PA's load line, a VSWR specification or a filter that
  follows. The cost in total loss is small at practical Q: +0.006 dB for the
  L network and +0.04 dB for Pi Q 3 at Qu = 30. It grows with loaded Q ÷ Qu.
* **Why the loss can rise slightly:** with lossy parts, a perfect input match
  is not exactly maximum power to the load. The ESR also changes what the
  load sees.
* **To cut loss, lower the loaded Q:** use an L network or a low-Q Pi/T, or
  run the band optimiser, which includes the part losses.

## What was implemented
* **Compensate values for ESR (exact match at f₀):** a check box in the
  Components box (`realise(..., compensate=True)`, `parts.compensate_esr`).
  * Unknowns are log(L) and log(C) of the lumped parts; lines and stubs are
    left alone.
  * Each step is the minimum-norm Gauss–Newton step from the ideal values, so
    Pi, T and Multi-L take the smallest relative change and keep the design's
    loaded Q. An L network (2 equations, 2 unknowns) is solved exactly.
  * Each step is limited to ×1.65, with backtracking so the match never gets
    worse.
* **E-series values:** with compensation on, standard values are bracketed
  around the compensated values and chosen for the best match, rather than
  the best gain. Example, Pi Q 3 with E24 parts at Qu = 30: |Γ| 0.108 → 0.050
  (RL 19.3 → 26.0 dB).
* **Info tab:** shows before/after RL and total loss. The Δ column is the
  change from the ideal value. A warning appears when a correction exceeds
  25 %, meaning the part Q is low for this loaded Q.
* **Response tab:** the uncompensated network is drawn dotted in both panels.
* **Fallback:** when the match can't be restored (for example a single
  lumped part beside a line), the ideal values are kept and the Info tab says
  so.
* **Manual mode:** not compensated, since its values are used as entered.

## Possible next steps
* Compensating lossy lines and stubs (θ, on a real substrate) and microstrip
  discontinuities in the same solver.
* A "minimum loss at this loaded Q" mode with a better-posed Q constraint,
  for example on the node Q of the lossless equivalent.
* Q(f) and self-resonance from vendor part models.
