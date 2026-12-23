# Two sources: the optimal tax

Numbers refer to the text in `../paper`. Run each program from its own folder, with assertions enabled (never `python -O`).

| Program | Verifies | Arithmetic | Needs | Expected output |
| --- | --- | --- | --- | --- |
| `certify.py` | The polynomial in `trial.json`, its error in the first-order system, and the value: Theorem 1, Proposition 6 | exact integers | standard library | `expected/certify.txt` |
| `constants.py` | The numerical inequalities in Appendix B, and the constants for one source and for ten or more sources | exact fractions | standard library | `expected/constants.txt` |
| `tax.py` | Evaluates the explicit tax of Proposition 6 and encloses the optimal one | exact fractions | standard library | `expected/tax_type.txt`, `expected/tax_bill.txt` |
| `enclosure/code/prove_convexity.py` | The enclosure of the optimum with two derivatives (Appendix C), Proposition 8, the bounds on the largest revenue in Proposition 9, and the bounds on A and B in Proposition 37 | ball arithmetic with 192 bits; the final sums for A and B in double precision with a relative margin of 1e-9 | NumPy, python-flint | `enclosure/expected/convexity_proof.json` |

```
python constants.py
python certify.py
python tax.py type 6/5 9/5
python tax.py bill 5/4 2.9
cd enclosure/code
python prove_convexity.py
```

`certify.py` takes a few minutes, `prove_convexity.py` about eight. The last digits and the running time in `convexity_proof.json` can differ between machines. The bounds to compare are the ones in the text. `tax.py type` takes two productivities in [1,2], `tax.py bill` two earnings. Two lines printed by `constants.py`, on a core rectangle and on an earnings-only selection, check examples that the text does not use.
