# The threshold in inequality aversion

Numbers refer to the text in `../paper`. Standard library only. Run from this folder, with assertions enabled.

| Program | Verifies | Arithmetic | Expected output |
| --- | --- | --- | --- |
| `weight_box.py` | Theorem 2(c): the welfare weight of the lowest type is below 3 at 1.324 and above 3 at 1.326; also bounds at 1/3 and 1 | exact integers | `expected/weight_box.txt` |
| `cut4_check.py` | The same bounds by a second method, and the two polynomial inequalities in the proof of Theorem 2 | exact integers and fractions | `expected/cut4_check.txt` |
| `flux9_check.py` | Proposition 13 (two to ten sources) and Corollary 1 for five sources | exact integers | `expected/flux9_check.txt` |

```
python weight_box.py
python cut4_check.py
python flux9_check.py
```

The coefficients are in `corner_polynomials.json`. Each program takes about a minute or less.
