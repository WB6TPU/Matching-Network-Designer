# Single-file edition

`matchnet_designer.py` is the whole Matching Network Designer in one
script (about 9,100 lines). To share the app, send just this one file.

## Run the app

```bash
pip install PySide6 matplotlib numpy scipy
python matchnet_designer.py                 # start the app
python matchnet_designer.py antenna.s1p     # start with a measured load
```

## Use it as a library (no GUI needed)

```python
import matchnet_designer as mn

nets = mn.design("Pi", 50, 10 - 15j, 100e6, q=3)        # closed-form designs
best = mn.optimise_band("QWT", 50, 10 - 15j, 100e6,
                        mn.BandSpec(70e6, 130e6), opts={"n_sections": 3})
sub = mn.MICROSTRIP_PRESETS["Rogers RO4003C 0.508 mm"]
lay = mn.build_layout(mn.attach_substrate(best[0], sub))
open("net.dxf", "w").write(mn.to_dxf(lay))
```

PySide6 must still be installed, because the GUI classes are defined when the
module is imported. No window opens unless you call `mn.main()`.

## Names that differ from the package

The modules were merged into one namespace. Three top-level names clashed,
so they were renamed:

| Package | Single file |
|---|---|
| `matchnet.microstrip.PRESETS` | `MICROSTRIP_PRESETS` |
| `matchnet.lines.PRESETS` | `LINE_PRESETS` |
| `networks._finish` / `wideband._finish` / `calculator._spin` (internal) | `_finish_lumped` / `_finish_wideband` / `_calc_spin` |

Everything else keeps its package name: `design`, `optimise_band`,
`Element`, `MatchNetwork`, `Substrate`, `Stripline`, `CPW`, `Coax`,
`build_layout`, `to_dxf`, `export_gerber_set`, `MainWindow`, `main`, and so on.

## How it is made

The single file is generated from the package, which stays the source of
truth:

```bash
python tools/build_single.py      # writes matchnet_designer.py
```

The builder works as follows:
1. It concatenates the 21 modules in dependency order.
2. It removes every package-relative import, including the lazy ones inside
   functions.
3. It merges the external imports at the top, standard library first.
4. It renames the three clashing names.
5. It keeps each module's docstring as a commented section banner.

## Verification

The single file was checked in three ways:

- **Full test suite:** the unchanged suite (481 tests at v0.10.7) passes
  against the single file. A temporary shim package pointed every
  `matchnet.<module>` import at `matchnet_designer`, with aliases for the
  renamed names; result: 481 passed, 6 skipped, the same as the package.
- **Library use:** in an empty folder with only the single file, closed-form
  design and layout/Gerber export work.
- **App:** it launches with an `.s1p` argument, loads the file, and shows the
  same window as v0.7.
- **Lint:** pyflakes reports nothing, with no unused or undefined names.
