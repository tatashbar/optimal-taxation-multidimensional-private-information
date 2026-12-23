# Endogenous prices: numerical values

Numbers refer to the text in `../paper`. These programs use floating point. They give the values that the text calls numerical, and no proof uses them. They need NumPy and SciPy.

| Program | What it computes | Expected output |
| --- | --- | --- |
| `separable.py` | The best separate tax for two sources (Proposition 17), the one-source optimum, and the welfare of a lump-sum tax | `expected/separable.txt` |
| `ge_example.py` | The two equilibria in Proposition 22 | `expected/ge_example.txt` |

```
python separable.py
python ge_example.py
```

Run them in this order: the second reads a file that the first writes into `out/`. The last digits can differ between machines.

The bounds behind Proposition 37 (one nominal tax with a single equilibrium) are computed in `../two_sources/enclosure`.
