# Matching Network Designer

A Python desktop app for designing lumped-element impedance matching networks.
You enter a source impedance and a load impedance, and the app shows them on a
Smith chart and works out every L, Pi or T network that conjugate-matches the
load to the source. Wideband, transmission-line and stub topologies, a band
optimiser, and a Manual mode for building your own networks are included.

## Single-file edition

`matchnet_designer.py` is the whole app in one file, generated from this
package by `python tools/build_single.py`. See [SINGLE_FILE.md](SINGLE_FILE.md).

## Running it

```bash
pip install -r requirements.txt
python main.py
```

To run the tests: `python -m pytest -q tests`

## Features

* **Inputs:** Z₀ (the chart's reference impedance), the design frequency with
  units, ZS = R + jX and ZL = R + jX. The design updates as soon as you change
  any input.
* **Topologies:**
  * **L:** gives up to 4 two-element solutions (series-then-shunt and
    shunt-then-series, each with both signs). Q is fixed by ZS and ZL.
  * **Pi** (shunt–series–shunt) and **T** (series–shunt–series): you set the
    loaded Q. The minimum Q you can use is shown, and a "Use minimum Q" option
    sets it for you. Each gives up to 4 solutions.
* **Solutions table:** each solution is labelled low-pass, high-pass or
  band-pass, with its component values (pH/nH/µH, pF/nF…) at f₀ and its Q.
* **Smith chart:**
  * The impedance grid, plus an optional admittance overlay.
  * Markers for ZS, ZL and the target ZS*.
  * The matching path for each element, drawn with arrows, and the
    intermediate node impedances.
  * The ±20 % frequency-sweep locus of Zin.
  * An option to show every solution at once.
  * A live hover readout in the status bar: Z, the equivalent L or C, Y, Γ
    and VSWR.
* **Schematic** of the selected network.
* **Frequency response:** return loss and mismatch loss over a sweep span you
  choose, plus the 10 dB return-loss bandwidth.
* **File menu:** export a text report, and save the chart and response plots
  as PNG, SVG or PDF.

### New in v0.2

* **Component losses:** each inductor and capacitor gets an unloaded Q.
  Loss is modelled as ESR = |X|/Q with Q constant over frequency, and
  "∞" means lossless. The app reports:
  * mismatch loss
  * power dissipated in the components
  * total transducer loss (P_load / P_available) and efficiency
* **Standard values:** inductors and capacitors can each be snapped to
  E6/E12/E24/E48/E96/E192. With *Optimise standard values* on, the app tries
  the standard value just below and just above every part (2ⁿ combinations)
  and keeps the set that delivers the most power to the load at f₀. That
  set is often not the nearest-value one.
* **Measured loads:** a one-port Touchstone (.s1p) file can be used as the
  load (File → Open, or `python main.py antenna.s1p`).
  * Formats: S, Z or Y parameters in MA, DB or RI, Touchstone v1 or v2.
  * The network is designed at ZL(f₀), and every sweep and plot uses the
    measured ZL(f), interpolated in Γ.
  * The load's locus is drawn on the Smith chart.
  * A sample file is in `examples/short_monopole.s1p`.
* **Ideal vs. as-built:** the Smith chart and the return-loss plot show the
  ideal and as-built networks together. The Info tab lists each part's
  deviation from its ideal value and its Qu.
* **Export Zin as .s1p:** the network's input impedance can be exported for
  use in other tools.

### New in v0.3: band optimiser

The closed-form designs are exact only at f₀. The **Band optimisation** panel
tunes every component value so the network performs best across a band you
choose. To use it, tick the panel, enter f_lo and f_hi, choose a goal and
click **Run optimiser**.

* **Goals:**
  * maximise worst-case efficiency, i.e. minimax total loss (the default)
  * maximise average efficiency
  * maximise worst-case return loss
* **What the optimiser accounts for:** component Q, the measured .s1p load
  across the band, and source mismatch, since it uses the same model as the
  plots. If standard values are selected, it ends with a discrete search
  over the two E-series values either side of each part (4ⁿ combinations).
* **Method:** Nelder–Mead on log(component values), started from every
  closed-form solution. For Pi and T it also starts from several loaded-Q
  values. Results are grouped by their L/C pattern and the best of each
  pattern is kept, best first.
* **Degenerate results are dropped:** a result is discarded if an element ran
  to its limit or contributes < 0.05 dB. Such a result is really a smaller
  topology.
* **Where results appear:**
  * The band is shaded on the response plots and Zin over the band is
    highlighted on the Smith chart.
  * The Info tab shows worst-case loss, average efficiency and
    worst-case RL over the band for any selected network, optimised or not.
  * The table's loss column switches to the worst loss in the band.
* Example: matching 10 − j15 Ω to 50 Ω over 80–120 MHz with Q = 40 inductors
  and E12/E24 parts. The best closed-form Pi network reaches 72 % worst-case
  efficiency. The optimised one reaches 94 % (≤ 0.29 dB loss) with a
  double-dip equal-ripple response.
* Changing any design input switches back to the f₀ designs. Run the
  optimiser again after changing inputs.

### New in v0.4: interactive editing

* **Drag on the Smith chart:**
  * You can drag **ZS**, **ZS\*** or **ZL** (ZL only when it is a fixed
    impedance, not a .s1p file). The cursor becomes a hand over a draggable
    point.
  * The impedance inputs, the designs, the chart and the schematic update
    live while you drag. The frequency response redraws when you release.
  * Dragging ZS\* sets ZS to its conjugate. A point within 5 px of the real
    axis snaps onto it, which makes a purely resistive source easy to set.
  * Dragging is turned off while a toolbar zoom or pan mode is active.
* **Tuning panel**, below the plots:
  * It has one slider per element of the selected solution, numbered from
    the source to the load as on the schematic.
  * With a standard series selected for that part type, the slider steps
    through E-series values. Otherwise it moves continuously, over ±10 %,
    ±25 %, ×/÷2 or ×/÷5.
  * Everything updates live, including the band metrics, so you can see
    each part's sensitivity or hand-trim a band-optimised network.
  * The tuned network appears as "… (tuned)" in the table. **Reset**
    restores it, and changing any design input discards the tuning.
* **Speed:** the Smith chart grid is now cached, and only the visible plot
  tab is redrawn, which keeps dragging and tuning responsive.

### New in v0.5: wideband and transmission-line matching

New topologies, all exact at f₀ for complex ZS and ZL:

| Topology | Structure | Options |
|---|---|---|
| **Multi-section L** | N cascaded lumped L sections through geometric resistance steps (lower Q per step → wider band) | sections 1–6, low-pass / high-pass / both |
| **Single stub** | series line + shunt open or short stub; the line length is solved numerically, so complex sources work | line Zc, stub Zc, open / short / both |
| **Quarter-wave transformer** | phasing line (ZL → real) + N × λ/4 sections + phasing line (real → ZS\*, dropped when ZS is real and equals the line Zc) | sections 1–6, binomial or Chebyshev taper (design bandwidth %), line Zc |

* **Line model:** lines and stubs are lossless TEM, with θ(f) = θ₀·f/f₀.
* **On the Smith chart:** lines rotate around the line-Zc point, and stubs
  move along constant-G circles.
* **In the schematic:** lines and stubs are drawn as shaded boxes, with
  stubs marked open or shorted.
* **In the Info tab:** each line is listed with its Zc, θ, fraction of
  a wavelength and physical length, for a velocity factor you enter.
* **Tuning sliders:** these adjust line and stub lengths.
* **Band optimiser:** it now handles every topology. It optimises L/C
  values, line lengths, and line or stub Zc within a **realisable Zc
  range** (default 10–150 Ω). For QWT it starts from both tapers.
* **Minimax refinement:** after Nelder–Mead, a gradient-based SLSQP stage
  minimises t subject to loss(fᵢ) ≤ t at every band frequency. This makes
  networks with many parameters converge, e.g. a 3-section QWT with 10
  parameters. The optimiser never returns a result worse than a feasible
  start.
* **Example:** worst-case return loss over 70–130 MHz (60 % bandwidth) for
  10 − j15 Ω → 50 Ω:

  | Design | Closed form | Band-optimised |
  |---|---|---|
  | L | 6.5 dB | 10.0 dB |
  | Pi | 3.5 dB | 23.7 dB |
  | Multi-L, 3 sections | 6.4 dB | 22.3 dB |
  | QWT, 1 section | 5.3 dB | 7.1 dB |
  | QWT, 3 sections | 11.6 dB | 21.3 dB (Chebyshev-like equal ripple) |
  | Single stub | 0.4 dB | 5.3 dB |

* **Limitation:** a single stub cannot always match. If the target
  conductance is outside the load's VSWR circle for the chosen line Zc, the
  app says so; change the line Zc.

### New in v0.6: microstrip, more stubs, tapers, node dragging

**Lossy, dispersive microstrip** (Transmission lines panel → Line model =
Microstrip):
* **Substrate inputs:** εr, h, copper thickness, tan δ, conductivity and
  RMS roughness. Presets: FR-4 1.6/0.8 mm, RO4003C, RO4350B, alumina.
* **Analysis:** Hammerstad–Jensen Zc and εeff with a thickness correction.
  Kirschning–Jansen dispersion gives εeff(f), and Zc(f) uses the
  power–current form.
* **Loss:** conductor loss (skin effect, wide-strip approximation, Hammerstad
  roughness factor) and dielectric loss.
* **Per-element modelling:** every line and stub uses its own complex γ(f)
  and Zc(f), with cosh/sinh ABCD matrices and coth/tanh for stubs.
* **Synthesis:** the strip width is solved so that Zc(f₀) equals the design
  value exactly, and the length so that β(f₀)·ℓ equals the design θ. The
  match at f₀ is therefore exact apart from the line loss.
* **Details pane:** for each line it shows width, physical length (open-end
  corrected for open stubs) and loss in dB. It warns about widths under
  0.1 mm, impedances that can't be made, and series stubs, which aren't
  realisable in microstrip.
* **Microstrip calculator** (button in the panel): Zc → width and physical
  length, width → Zc, εeff (static and at f), guide wavelength, conductor
  and dielectric loss in dB/cm, and the open-end Δl.
* **Validated** against published values: 50 Ω on 1.6 mm FR-4 is 3.06 mm
  wide with εeff 3.33; on RO4003C 0.508 mm it is 1.10 mm; on alumina
  0.635 mm it is 0.61 mm.
* **Band optimiser:** takes the substrate into account, so it optimises
  with real line loss and dispersion.

**New topologies:**
* **Series stub:** a line plus a series open or short stub.
* **Double stub:** stub, line of set spacing, stub, plus an optional
  load-side line. When the load is in the double stub's *forbidden region*
  for that spacing, the app says so and suggests adding the load-side line
  or changing the spacing.
* **Klopfenstein taper:**
  * Settings: equal-ripple passband RL and the passband start (× f₀). The
    taper is built from N uniform segments, with phasing lines for complex
    loads.
  * Segments are *fixed* (no sliders), and the taper is shown as one block
    in the table, the details and the schematic.
  * The optimiser tunes the phasing lines plus one overall taper-length
    scale.
  * Unlike the other topologies, a taper is not exact at f₀: it ripples at
    the chosen level across the whole passband. Small-reflection theory
    gives a few dB less than the target right at the lower band edge for
    large ratios (about 22 dB instead of 25 for 10 → 50 Ω).

**Series-stub schematic (v0.6.1):** drawn the textbook way. The top
conductor breaks and a two-conductor stub hangs from the break. The far end
has hollow terminals when open and a solid bar when shorted, and the stub
length is marked ℓ.

**Drag network nodes:**
* **Which nodes:** the internal nodes N1, N2, … and Zin are draggable.
* **What changes:** dragging a node edits the element that feeds it. The
  node moves along that element's locus: constant R for a series L or C,
  constant G for a shunt part, a rotation about Zc for a line, and the
  corresponding locus for a stub. The element keeps its type and
  termination.
* **Live updates:** the tuning sliders, schematic and details follow while
  you drag.
* **Overlapping points:** markers (ZS, ZS\*, ZL) win when a node is on top
  of them. **Hold Shift** to prefer nodes, e.g. to edit the last element by
  dragging Zin, which sits on ZS\* when matched.

### New in v0.7: more line types, discontinuities, layout export

**Line models** (Transmission lines panel → Line model). Each has presets
and is fully lossy:

| Model | Analysis | Free dimension | Notes |
|---|---|---|---|
| Microstrip | Hammerstad–Jensen, Kirschning–Jansen dispersion | strip width w | as in v0.6 |
| Stripline | Wheeler (1978) with strip thickness; TEM | strip width w | conductor loss from Pozar's approximate formulas; Δl = b·ln2/π |
| CPW (no backing) | conformal mapping, Frankel dispersion, Gupta/Owyang–Wu conductor loss | centre width w, fixed slot s | series stubs realisable |
| Coax | ln(D/d), closed-form synthesis | inner diameter d, fixed D | series stubs realisable |

Validation: a 50 Ω stripline with εr 2.2 and b = 3.2 mm is 2.65 mm wide
(Pozar: 2.66 mm). Air CPW with k = 0.5 gives 120.57 Ω, which is exact.
Coax D/d matches theory. The Info tab and the calculator flag
impedances that are out of range, such as below about 35 Ω for CPW with a
fixed 0.2 mm slot.

**Microstrip discontinuities** (Transmission lines → Discontinuities):
* **Width step:** Gupta's Cs and Ls, split into an L1–Cs–L2 circuit as in
  the Qucs model. It is inserted wherever adjacent lines differ in width,
  except inside a taper.
* **T-junction:** Hammerstad's model is used at every microstrip shunt stub.
  It provides the main-arm and stub reference-plane shifts and the
  frequency-dependent arm transformers. The junction susceptance B_T is not
  included: its published expression could not be verified, and it is small
  when D ≪ λ.
* **Modes:**
  * *Off:* no discontinuities.
  * *Model:* what an uncompensated layout does. For example, a 2.4 GHz
    double stub on FR-4 drops from 30 dB to about 7 dB return loss at f₀.
  * *Model + compensate lengths:* the drawn lengths absorb the plane
    shifts, leaving only the small transformer and step effects. The band
    optimiser can trim those, because it simulates with the same mode.

**Layout and export** (new Layout tab; File → Export layout):
* **What's drawn:** microstrip and stripline networks. Lines are drawn end
  to end, centre-to-centre. Shunt stubs are corrected for the T-junction
  (in compensate mode), the main-line half-width and the open-end Δl.
  Shorted stubs get vias. Tapers are drawn as the stepped segments that
  are simulated. Lumped parts get 0603 pads, with grounded vias for shunt
  parts.
* **Board:** Z₀ feed lines at both ports, and the board outline is the
  bounding box plus a 2 mm margin.
* **DXF (R12, mm):** layers COPPER, VIAS, LABELS and OUTLINE.
* **Gerber RS-274X + Excellon:** `.gtl` (signal copper, regions plus via
  pads), `.gbl` (solid ground), `.gko` (outline) and `.drl` (vias).
* **Validated** by parsing the files back with ezdxf and gerbonara in the
  test suite.
* **Not laid out:** CPW, coax, and series stubs on microstrip or stripline.

### New in v0.8: publication-quality schematics

The schematic drawing has been rewritten in the style of the RF Filter
Designer program:
* **Undistorted symbols:** the drawing uses a 1:1 grid, so it is never
  stretched to fill the panel.
* **Classic look:** thin black lines, 4-loop inductors and two-plate
  capacitors, laid out as a single-line ladder in which every shunt arm has
  its own ground symbol.
* **Designators and values:** labels read L1, C2, TL3 …, numbered like the
  Info tab, with the value and Q (when set) underneath. For physical
  lines they also give Zc and θ, plus width and length. Label room is
  reserved, and the font size is chosen to fit. When space is too tight,
  only the designators are shown and the title says so.
* **Transmission-line symbols:**
  * a line section is a box
  * a shunt stub is a vertical box, either open (open terminal) or shorted
    (to ground)
  * the series stub is the textbook U
  * the Klopfenstein taper is drawn as one tapered outline
* **Terminations:** the source is a generator with ZS, and the load is an
  impedance box with ZL, both to ground.
* **Fix in v0.8.1:** shunt capacitors and inductors are drawn correctly.
  Previously a capacitor's lead ran through the gap between its plates, and
  an inductor's leads overlapped its coil.
* **More room:** the schematic pane gets more default height. Drag the
  splitter to enlarge it further.

### New in v0.10.7: ideal transformer and S-parameter block in Manual mode
Two new entries in the Manual-mode parts list:

* **Ideal transformer.**
  * The ratio is entered as n = N_source : N_load, shown as `n : 1`. You can
    type `2`, `2:1` or `1:4`, and `1:4` is stored as 0.25 : 1.
  * Seen from the source, an impedance Z becomes n²·Z. The Zc column shows that
    impedance ratio, e.g. `Z×4`.
  * The transformer is lossless and has no frequency dependence.
  * It has a tuning slider, and its node can be dragged on the Smith chart; the
    ratio follows the drag along the line z ↦ n²·z.
  * The band optimiser varies the ratio unless **Opt** is unticked.
  * Example: √5 : 1 followed by a series 23.87 nH matches 10 − j15 Ω to 50 Ω
    exactly at 100 MHz.
* **S-parameter block (.s2p).**
  * A two-port read from a Touchstone file. Adding one, or changing a row to
    this type, opens a file dialog. Clicking the file name in the row chooses
    another file.
  * Port 1 faces the source; tick **flip** to turn the block round.
  * S, Z or Y data are accepted, in MA, DB or RI format, in any frequency unit.
    Touchstone v1 and basic v2 files work, and trailing v1 noise data are
    ignored.
  * The block is used exactly as measured: it is never tuned, optimised or
    varied in the Monte Carlo, and **Opt** is greyed out for it.
  * Between data points the S-parameters are interpolated. Outside the file's
    range the response is blank, and the plot is shaded "no SPn data". Manual
    mode reports an error if f₀ itself is outside the file's range.
  * On the Smith chart the block appears as a straight step from the impedance
    it is connected to the impedance it presents, since a measured block has no
    "partial" value to trace.
* **Schematic:** the transformer is drawn with two coils on a core, phasing dots
  and both windings grounded, labelled `T2 / 2.236 : 1 / Z × 5`. The block is a
  box marked *S* with its port numbers and a ground pin, labelled `SP1` and the
  file name.
* **Saving:** **Save…** stores the block's file path and flip setting. **Open…**
  looks for the .s2p file at its saved path, then by name beside the
  network file, so a folder holding both can be moved.
* **Elsewhere:** standard-value snapping, ESR compensation and the Monte Carlo
  leave both parts alone; the Monte Carlo varies only the L, C and line parts.
  Layout export reports that these parts have no footprint.
* **Example:** `examples/lpf_150mhz.s2p` is a 5-pole Butterworth low-pass
  (fc 150 MHz, 50 Ω, inductor Qu 60, capacitor Qu 200, 10–500 MHz), made by
  `tools/make_example_s2p.py`. The screenshot shows it ahead of a √5 : 1
  transformer and 23.87 nH matching 10 − j15 Ω.

![Transformer and S-parameter block](screenshot_xfmr_sparam.png)

### New in v0.10.6: live cursor readouts with frequency
Modelled on the Touchstone File Viewer's readout line.

* **Smith chart:** when the cursor is within about 12 pixels of a curve or point that
  has a frequency, the status bar names it and gives the frequency, e.g.
  `Zin @ 112 MHz:   Z = 29.34 − j38.03 Ω ≡ 37.37 pF …`. It then reads that exact
  point, and the L/C equivalent is worked out at that frequency.
  * Points that snap: the Zin sweep, the band highlight, the Zin point at f₀,
    marker points, and a measured ZL or ZS* locus.
  * Elsewhere the readout gives the cursor's impedance as before. The L/C equivalent
    is then labelled "at f₀ …", so it's clear which frequency it uses.
* **Frequency response:** moving over either panel gives a readout line in the
  status bar:

  `Cursor: 105 MHz, 15 dB  |  104.938 MHz:  RL = 13.441 dB  Total loss = 0.201 dB  Mismatch = 0.201 dB  Zin = 51.25 − j22.01 Ω  VSWR = 1.541`

  * First comes the cursor position. Then come the values of every plotted curve at
    the sweep point nearest the cursor. These include other solutions when
    "Show all" is on, the ideal and before-ESR-compensation curves, and the
    dissipated loss. Last come Zin and VSWR of the selected network at that
    frequency.
  * Where a measured file has no data the value reads "—". The readout clears when
    the cursor leaves the plot.
  * Matplotlib's own (x, y) corner readout is unchanged.

![Response readout](screenshot_resp_readout.png)

### Changed in v0.10.5: E-series tolerances shown
* The **Values** combos in **Components (realisation)** now show each E series' standard
  tolerance: E6 (20%), E12 (10%), E24 (5%), E48 (2%), E96 (1%), E192 (0.5%).
* The labels are for information only. The realised values are the same as before,
  and the Monte Carlo part tolerances are still set separately in its tab.

### Changed in v0.10.4: choose union or overlap for the .s1p sweep range
The single **Fit .s1p range** button is replaced by two buttons, shown in Start / stop
sweep mode whenever a source or load is measured:

| Button | Range | Use it when |
|---|---|---|
| **All .s1p frequencies** | lowest to highest frequency in either file (union) | you want to see all the data; regions where one file has no data are shaded and labelled "no ZS data" / "no ZL data" |
| **.s1p frequency overlap** | only where both files have data (intersection) | you want a complete response across the whole plot |

* With only one measured file, the two give the same range, so the overlap button
  is greyed out.
* If the two files don't overlap at all, **.s1p frequency overlap** leaves the
  range unchanged and says why.
* Example: ZS 100–500 MHz and ZL 200–800 MHz give 100–800 MHz with **All .s1p
  frequencies**, and 200–500 MHz with **.s1p frequency overlap**.

![Overlap sweep](screenshot_s1p_overlap.png)

### Changed in v0.10.3: Fit .s1p range uses both files' full span
* With a measured source **and** a measured load, **Fit .s1p range** (now **All .s1p
  frequencies**, see v0.10.4) sweeps from
  the lowest to the highest frequency in either file (the union), not just where
  they overlap. Example: ZS from 100–500 MHz and ZL from 200–800 MHz now gives a
  100–800 MHz sweep (it was 200–500 MHz).
* The response needs both ZS(f) and ZL(f), so it can only be calculated where
  both files have data. Outside that range the curves stop. The response plots
  shade these regions grey and label them "no ZL data" or "no ZS data". The
  shading appears whenever the sweep runs past a measured file's range, whether
  you set the range yourself or used Fit .s1p range.

![Union sweep](screenshot_s1p_union.png)

### Fixed in v0.10.2
* The **Loss** panel of the frequency response now has 0 dB at the top, with loss
  increasing downward, as an S21 plot is normally read. It now matches the Return loss
  panel above it. The Monte Carlo loss curves are drawn the same way.

### New in v0.10.1: board parameters in the Monte Carlo
With a physical line model (microstrip, stripline, CPW or coax) the Monte Carlo
tolerance table gets shaded **board** rows below the parts:

| Line model | Board parameters |
|---|---|
| Microstrip | εr, height h, conductor thickness t, tan δ |
| Stripline | εr, ground-plane spacing b, t, tan δ |
| CPW | εr, h, slot width s, t, tan δ |
| Coax | εr, tan δ |

* Board parameters are **global**: one draw per trial, shared by every line on the
  board (lines on one laminate do not get independent εr values).
* The board is etched to the **nominal artwork**. A trial keeps each line's drawn
  width and length and evaluates them on the perturbed board. Re-synthesising the
  width for Zc would hide the variation. A line's own θ and Zc tolerances still act:
  they stand for its length and width (etch) tolerance.
* Board rows are **off (0 %)** until set, so earlier runs are unchanged.
  * **Typical board** loads εr ±2 %, h/b ±10 %, s ±10 %, t ±20 % and tan δ ±15 %.
  * **All board** applies the tolerance box to every board row.
  * **Apply to selected** works on board rows too.
  * **Apply to all** sets the parts only.
* Board parameters take part in the statistics (their tolerances are listed in
  the header line) and in the sensitivity fit. For example, they show how much of
  the detuning is laminate εr and how much is stub length, or that tan δ sets most
  of the loss spread.
* The Σ slope check (≈ −1) still sums L, C and θ only.
* Discontinuity length corrections are kept at their nominal-board values: a
  second-order effect.

### New in v0.10.0: Monte Carlo tolerance analysis
A new **Monte Carlo** tab, adapted from RF Filter Designer, shows how a
design behaves when it is built from real, toleranced parts. It analyses the
selected solution as built: standard values, Q, tuning, ESR compensation,
line model and measured terminations.

* **Part tolerances:**
  * Every L and C, and every line or stub, is listed with the schematic's
    designators. Lines and stubs vary their length (**θ**) and impedance
    (**Zc**) separately, and a tapered line counts as one item.
  * Set the tolerance for the selected parts, for all parts, or for all L,
    all C, all θ or all Zc. Individual settings show in blue.
* **Run settings:**
  * Iterations (up to 5000) and an optional seed for repeatable runs.
  * Distribution: uniform within ±tol, or Gaussian with tol = 3σ, clipped
    at ±tol.
  * Trials run in timed batches and are drawn as they come in. **Stop**
    keeps what has run so far.
* **Display:**
  * **All curves:** return loss and total loss of every trial over the
    response sweep, with the nominal in green.
  * **Extremes:** the min/max envelope.
  * **Zin cloud (Smith):** every trial's Zin at f₀ and at the band edges,
    around the target ZS\*, with the RL-spec circle.
  * **Sensitivity:** bar charts, described below.
* **Statistics:** nominal, mean, σ, min and max of:
  * the best-match frequency, which shows detuning
  * the lower and upper edges where return loss crosses the **RL edges**
    level, and the bandwidth between them
  * return loss and total loss at f₀
  * worst RL and worst loss in the band
  * RL and loss at the response tab's markers
* **Band:** the worst-case results use the band you enter in the Band boxes.
  When they're blank, the band-optimisation band is used if it's on,
  otherwise f₀ only.
* **Yield:** set RL ≥ … and/or loss ≤ … to get the share of trials that
  meet the spec across the band (or at f₀). A yield badge appears on the
  plot.
* **Component sensitivity:**
  * Each result is fitted by least squares to all part deviations at once,
    giving per part a slope (%/% for frequencies, dB per +1 % for losses), a
    share of the variance and the fit's R².
  * Reflection is fitted as the complex Γ, not as a return loss.
  * As a check, the frequency slopes of the L, C and θ parts add up to −1.
  * The bar charts show the 1σ effect, the share or the slope, for the
    frequencies + Γ, the losses + Γ, or all results.
* **Copy table** puts the Statistics or Sensitivity text on the clipboard.
* **Refresh:** changing the design, sweep, band or markers gives a new
  nominal and clears the old trials.

![Monte Carlo](screenshot_montecarlo.png)

![Board parameters in the sensitivity](screenshot_mc_board.png)

### New in v0.9.9: ESR compensation (loss-aware values)
With finite part Q, the ideal L/Pi/T values no longer match exactly: Qu = 30
parts leave a Pi network at only 18 dB return loss at f₀. Tick **Compensate
values for ESR (exact match at f₀)** in the Components box to re-solve the L
and C values with the parts' ESR included.

* **Result:** Zin = ZS\* again at f₀, using the smallest change from the
  ideal values, so a Pi or T keeps its loaded Q.
* **E-series parts:** standard values are then chosen around the compensated
  values for the best match (Pi Q 3, E24, Qu 30: RL 19.3 → 26.0 dB).
* **Info tab:** before/after return loss and total loss. It warns when a
  correction exceeds 25 %, meaning the part Q is low for the loaded Q.
* **Response tab:** the uncompensated network is drawn dotted for
  comparison.
* **Manual mode** values are never changed.

What it does and doesn't buy: it restores the **input match**, but it can't
reduce the **dissipated loss**, which is set by loaded Q ÷ part Qu. Total loss
changes little (+0.006 dB for an L network at Qu 30) and can rise slightly,
because with lossy parts a perfect input match isn't quite maximum power to
the load. To lose less, use a lower loaded Q or the band optimiser. The
exploration behind this, with numbers, is in `ESR_COMPENSATION.md`.

![ESR compensation](screenshot_esr_compensation.png)

### New in v0.9.8: save the schematic
**Save schematic…** (top right of the Smith chart tab), **File → Save schematic
image…** (Ctrl+Shift+S), or a right-click on the schematic saves it as PNG,
SVG, PDF, EPS, JPEG or TIFF. The format comes from the extension, or from the
chosen file type when no extension is typed.

* **Its own size:** the schematic is redrawn on its own figure, sized to the
  drawing and enlarged until the full labels fit, so the file never depends
  on how small the pane is on screen. A crowded pane showing designators only
  still saves with all values.
* **Resolution and background:** raster formats are 300 dpi, and every format
  has a white background.
* **Nodes:** the Nodes check box decides whether the node labels are included.
* **Copy schematic image** (right-click) puts the schematic on the clipboard
  for pasting into documents.
* **Other plots:** the Smith chart and frequency response image saves now
  offer the same six formats.

Examples: `schematic_export_example.png` and `.svg`.

### New in v0.9.7: sweep start and stop
* **Response sweep:** the Frequency response tab's **Sweep** control has two
  modes.
  * **Span × f₀:** sweeps f₀/span to f₀·span. The spans now go up to 100
    (1.1, 1.25, 1.5, 2, 3, 5, 10, 20, 50, 100).
  * **Start / stop:** sweeps between frequencies you enter. A bare number is in
    the plot unit, and prefixes work (`900k`, `145M`, `2.4G`). The boxes start
    from the current span. A stop below start, an unreadable entry, or more
    than a 10 000 : 1 range is flagged, and the previous sweep stays.
* **All .s1p frequencies / .s1p frequency overlap:** with a measured load or source,
  these buttons set start/stop from the file data. **All .s1p frequencies** sweeps
  from the lowest to the highest frequency in either file (the union).
  **.s1p frequency overlap** sweeps only where both files have data (the
  intersection), and is enabled only when source and load are both measured.
* **Smith chart:** the Zin sweep curve has its own range: ±10 %, ±20 %
  (default), ±50 %, or **response sweep**, which uses the response tab's
  range.
* **Also follow the sweep:** markers (level crossings are searched within it),
  and **Export Zin** writes the response sweep.
* **More points:** sweeps wider than 10 : 1 use 1601 points instead of 801.
* **Log axis labels:** the log frequency axis is labelled 10, 20, 50, 100…
  instead of 10¹, 10².

![Start/stop sweep](screenshot_sweep.png)

### Fixed in v0.9.6
* **Log frequency axis** and **Sweep span** now redraw the frequency response
  as soon as they change; before, the plot updated only after switching to the
  Smith chart tab and back. The cause: Qt passed the control's new state into
  the redraw's "fast" flag, which skips the response plot. The Smith-chart
  check boxes went through the same path and are fixed too.
* The response x-axis now spans exactly the sweep, so a wide linear span no
  longer shows negative frequencies at the left edge.

### New in v0.9.5: measured source impedance
The **Source impedance ZS** box now works like the load box. Choose
**Measured (Touchstone .s1p)** and press **Open .s1p…** (or use **File → Open
source Touchstone (.s1p)…**, Ctrl+Shift+O) to read a measured source, such as a
PA output or an antenna used as a source.

* **R and jX boxes:** these show ZS(f₀) from the file and are greyed out. If f₀
  is outside the file's data it is moved into the band (into the overlap when
  the load is measured too).
* **f₀ designs:** these still conjugate-match ZS(f₀). The response, markers,
  readout table and Info tab use ZS(f) at every frequency, through the
  power-wave Γ and the transducer gain.
* **Band optimiser:** it uses ZS(f), so it can make Zin follow ZS\*(f) across
  the band. With the example file `examples/pa_output_zs.s1p` (25 Ω ∥ 60 pF +
  25 nH, 60–140 MHz), a Pi network optimised over 85–115 MHz goes from 95.1 %
  to 99.6 % worst-case efficiency.
* **Smith chart:** shows the measured target locus ZS\*(f) (green dashed, with
  the start and stop frequencies), so you can see how well Zin tracks it. ZS
  and ZS\* can't be dragged while the source is measured.
* **Labels:** the schematic labels the source "Source (meas.)" (the load gets
  "Load (meas.)" in the same way). The report and the response plot title name
  the file.
* **Out-of-range f₀:** a clear message in the status bar, as for the load.

![Measured source](screenshot_source_s1p.png)

### New in v0.9.4: VSWR circles
A second row above the Smith chart, **Overlays**, now holds the constant-Q
arcs and new **VSWR circles**. Tick it and enter one or more VSWR values
(`2`, or `1.5, 2, 3`). Inside a circle the VSWR is lower.

* **about ZS\* (match)** (default) draws the mismatch circles for the
  power-wave Γ = (Zin − ZS\*)/(Zin + ZS): the VSWR the response plots,
  markers and readout table report. With a complex source, or a resistive
  one that isn't Z₀, they are centred near ZS\*, not at the chart centre.
  A marker at an RL = 9.54 dB crossing (VSWR 2) sits exactly on the
  VSWR 2 circle.
* **about Z₀ (centre)** draws the conventional circles about the chart
  centre.
* With ZS = Z₀ the two are the same.
* When ZS ≠ Z₀, hovering over the chart also shows "VSWR vs ZS\*" next to
  the Z₀-referenced VSWR.
* An invalid entry (a value ≤ 1, or text) is outlined in red, and the
  previous circles stay.

![VSWR circles](screenshot_vswr.png)

### New in v0.9.3: nodes on the schematic
The Smith chart's nodes (N1, N2, …, Zin) are now marked on the schematic too:
a small open circle on the wire with its name below it, in the chart's
colours. Each node is the impedance looking toward the load at that point,
counted from the load. So a shunt part has a node on each side of its tap:
on the load side the node is without the part, and on the source side it
includes the part. In a T network, N1 sits between C2's tap and L3, N2
between L1 and the tap, and Zin at the source. The internal nodes of a
tapered line are skipped, as on the chart. Untick **Nodes** above the
Smith chart to hide them.

![Nodes on the schematic](screenshot_nodes.png)

### New in v0.9.2: plot markers
The Frequency response tab has six markers, M1–M6, set up the same way as in
RF Filter Designer:

* **Marker boxes:** each box takes a frequency or a level.
  * **Frequency:** a bare number is in the plot's unit (`145`); prefixes also
    work (`145M`, `2.4G`, `900k`).
  * **Level:** `RL=10` sits where the return loss crosses 10 dB. `IL=1:2` is
    the second crossing of 1 dB total loss.
  * **Traces:** RL (return loss), IL (total loss), ML (mismatch loss), and
    S11 / S21 as in the filter designer (`S11=-20`, `S21=-3`, with S11 = −RL
    and S21 = −IL).
* **Level markers row:** pick a trace and a level, then press **Add** to put a
  marker on every crossing, in the free slots; a message says what was added.
  **M1 = f₀** sets M1 to the design frequency, and **Clear** removes all
  markers.
* **On the plots:** each marker draws a labelled vertical line, a dot on every
  curve, and, for a level marker, a dotted level line on its panel.
* **Readout table:** below the plots, computed exactly at each marker
  frequency (level crossings are refined by bisection). It shows the
  frequency, RL, VSWR, total, mismatch and dissipated loss, and Zin. Markers
  outside the sweep are flagged with `*`.
* **Smith chart:** markers also appear at Zin(f). Together with the
  constant-Q arcs, this shows where the band edges land.
* **They follow the network:** markers update as you change the network, tune
  it, drag nodes or edit it in Manual mode, so a level marker always tracks
  its crossing.

![Plot markers](screenshot_markers.png)

### New in v0.9.1: constant-Q arcs
Tick **Constant-Q arcs** above the Smith chart and enter one or more Q values
(`2`, or `1, 3, 10`). Each Q draws a dashed arc pair through the chart's left
and right ends: the upper arc is inductive (+jX), the lower capacitive. Every
point on them has |X|/R = Q. Inside the lens between a pair the Q is lower,
so a network whose nodes stay inside it has a lower loaded Q and a wider
bandwidth. That makes the arcs a quick guide when building networks in
Manual mode or dragging nodes. The arcs don't depend on Z₀. An invalid entry
is outlined in red and the previous arcs stay. Hovering over the chart now
also shows the Q of the point under the cursor.

![Constant-Q arcs](screenshot_q_arcs.png)

### New in v0.9: Manual mode, build your own network
Pick **Manual (build your own)** as the topology to assemble a ladder by hand
and see its effect on the Smith chart, the frequency response, the schematic
and the Info tab as you edit. The parts editor replaces the Solutions list.

* **Parts:** series and shunt inductors and capacitors, transmission lines,
  and open or shorted stubs in shunt or series. Since v0.10.7 there is also an
  ideal transformer and an S-parameter block (see above). Choose a type and press
  **Add**; the part goes below the selected row (or at the load end). Row 1
  connects to the source and the last row to the load. The row numbers match
  the schematic designators.
* **Editing:** each row has a type selector (changing type keeps |X| at f₀
  between L and C, and Zc/θ between lines and stubs), the value, and Zc for
  lines and stubs. Type values with prefixes (`4.7n`, `33p`, `1e-9`); the
  arrows step 1 % (Page Up/Down 10 %). Lengths are electrical degrees at f₀.
  ▲/▼ move a part toward the source or load; Remove and Clear delete.
* **New parts start sensibly:** |X| = Z₀ at f₀ for L and C; Zc = Z₀ and θ = 45°
  for lines and stubs.
* **Everything else still works:** tuning sliders, dragging nodes on the
  Smith chart (both write back into the parts table), component Q, lossy
  lines on microstrip, stripline, CPW or coax, discontinuities, layout export,
  reports and Touchstone loads. Values are used exactly as entered (no
  E-series snapping); the sliders still step through the selected series.
* **Start from a design:** **Edit in Manual mode ▸** under the Solutions list
  copies the selected solution, as built, into the editor.
* **Optimise part values:** with Band optimisation on, the optimiser works on
  your topology from your values. Untick **Opt** to hold a part fixed. The
  result is written into the table; **Undo optimisation** restores the
  previous values. Parts whose removal changes the band result by less than
  0.05 dB are reported as probably not needed.
* **Open… / Save…** store the parts list as JSON (`*.json`).
* The loss plot's axis is now capped at 40 dB, so a transmission zero (for
  example a stub that becomes a short) no longer squashes the rest of the curve.

![Manual mode](screenshot_manual_mode.png)

### New in v0.8.3: schematic values stay visible
The rules that decide what the schematic labels show have been reworked:
* **Source and load labels decide nothing for the parts.** They are fitted
  on their own, and a long impedance wraps onto its own line. Previously a
  long label such as `ZL = 12.12 − j13.83 Ω` could hide every element value.
* **Labels shorten in steps** before values disappear:
  1. full label (designator, value, Q, stub type, physical size)
  2. designator + value
  3. one line, `L1  26.53 nH`
  4. designators only, as a last resort

  The fullest form that is comfortably readable (≥ 6.5 pt) is used. If none
  is, the fullest that is legible (≥ 5.5 pt) is used.
* **Spare horizontal room is used:** in a short but wide pane, parts with
  long labels get more width.
* **Redraw on resize:** the schematic redraws whenever its pane changes
  size, for example when the window is maximised, a splitter is dragged, or
  the Tuning panel grows or shrinks for a network with more parts. Values
  come back as soon as there is room.
* **Result:** values now stay visible down to about a 150 px tall pane;
  before, they disappeared at about 250 px.

### New in v0.8.2: tidier layout
* **Info tab:** the details of the selected network are in a new **Info**
  tab beside Smith chart, Frequency response and Layout. They used to be a
  panel at the bottom left. The tab shows the part table, the as-built
  figures at f₀, band metrics, microstrip dimensions and warnings. Design
  errors also appear in the status bar.
* **Band optimisation panel:** it collapses to its checkbox when off.
* **No scrolling:** at a 1920 × 1010 window the whole input column, plus the
  solutions table, fits without scrolling.

## Conventions

* "Matched" means a conjugate match: Zin seen from the source is ZS*. The
  response uses the power-wave reflection coefficient
  Γ = (Zin − ZS*) / (Zin + ZS).
* **Pi** uses a virtual resistance Rv = max(Rp,S, Rp,L) / (1 + Q²), where Rp
  is the parallel-equivalent resistance. **T** uses
  Rv = min(RS, RL) · (1 + Q²).
* Each network is designed with ideal components and then realised with the
  chosen parts and Q. ZS is treated as constant over frequency. ZL is also
  constant unless a .s1p file is loaded.

## Layout

```
matchnet/networks.py   design engine (L / Pi / T synthesis, response, paths)
matchnet/rf.py         Γ, VSWR, return loss, engineering formatting
matchnet/parts.py      E-series values, realisation + standard-value optimiser
matchnet/touchstone.py .s1p / .s2p readers and writers, interpolated load and two-port models
matchnet/optimizer.py  band optimiser (Nelder–Mead + SLSQP minimax + standard-value search)
matchnet/wideband.py   single/series/double stub, N-section λ/4, Klopfenstein taper, multi-section L
matchnet/linebase.py   common line-model interface (synthesis, γ, geometry)
matchnet/microstrip.py microstrip analysis, dispersion, loss
matchnet/lines.py      stripline, CPW, coax models + presets for all line types
matchnet/discontinuities.py  microstrip step / T-junction models, layout compensation
matchnet/layout.py     layout generation, DXF / Gerber / Excellon writers, preview
matchnet/calculator.py microstrip calculator dialog
matchnet/tuning.py     tuning-slider panel
matchnet/smith.py      Smith chart drawing (cached grid)
matchnet/schematic.py  schematic drawing
matchnet/gui.py        PySide6 main window
tests/                 pytest suite (engine, parts, Touchstone, optimiser, offscreen GUI)
tools/screenshot.py    renders the window off-screen to PNGs
tools/screenshot_wideband.py  renders the wideband/line topologies
tools/screenshot_v06.py       microstrip, double stub, taper, node drag
tools/screenshot_xfmr_sparam.py  Manual mode with a transformer and an S-parameter block
tools/make_example_s2p.py     writes examples/lpf_150mhz.s2p
tools/screenshot_v07.py       line models, discontinuities, layout tab
tools/make_example_s1p.py  regenerates examples/short_monopole.s1p
```

## Possible next steps

* A loss-aware redesign that compensates the ideal values for component ESR.
* Measured source impedance (.s1p) for amplifier or antenna-to-LNA work.
* Pareto view: bandwidth vs. loss trade-off, and automatic topology comparison.
* Run the optimiser in a background thread with progress and a cancel button.
* Libraries of real part models (SRF, Q(f) from vendor data).
* Junction susceptance B_T, bends/corners and coupled-line effects; EM-verified discontinuity data.
* CPW and coax layout; KiCad footprint export.
* Monte-Carlo tolerance analysis (component tolerances → yield over the band).
