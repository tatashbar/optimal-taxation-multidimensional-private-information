# Three and more sources

Numbers refer to the text in `../paper`. Run from this folder, with assertions enabled.

| Program | Verifies | Arithmetic | Needs | Expected output |
| --- | --- | --- | --- | --- |
| `dimensions.py` | Expands `three.json` and `four.json`, compiles `dimension.cpp` twice and runs it, then runs the next two programs: Theorem 3, Proposition 16 | exact integers | C++17 compiler, OpenMP, GMP with C++ interface | `expected/dimensions.txt` |
| `dimension_constants.py` | The estimates for three sources in Appendix F.2, and the constants in the proof of Proposition 40 | exact fractions | standard library | `expected/dimension_constants.txt` |
| `scalar.py` | The comparison function for five to nine sources (Proposition 15), with the multipliers in `slabs5.json` to `slabs9.json` | exact integers | standard library | `expected/scalar.txt` |
| `four_bound.py` | The margins in Proposition 16 | exact fractions | standard library | `expected/four_bound.txt` |

```
python dimensions.py
python four_bound.py
```

`dimension.cpp` assumes that `long` has 64 bits. This holds on Linux, macOS and the Windows Subsystem for Linux, and not for native Windows compilers. For the rerun on Windows the line `using ll=long;` was changed to `using ll=long long;`, and the header `gmpxx.h`, which was missing there, was replaced by a small stand-in that passes the operations to the GMP C library. That stand-in is part of what the rerun trusts. It is not included here; the file in this folder is the unchanged program. All cubes passed, and the output was the saved one. The other programs run everywhere. The C++ part takes several minutes with six threads.

`certify.py`, `tax.py` and `trial.json` are copies of the files in `../two_sources`; `dimension_constants.py` needs them. The last two lines printed by `four_bound.py` concern bundles that a positive share of people choose and are not used in the text.
