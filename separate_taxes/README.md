# Separate taxes

Numbers refer to the text in `../paper`. Standard library only. Run from this folder, with assertions enabled.

| Program | Verifies | Arithmetic | Expected output |
| --- | --- | --- | --- |
| `verify.py` | A separate tax with certainty equivalent at least 2.1970999, before the revenue requirement is subtracted: the lower bound in the proof of Theorem 5 | exact fractions with one-sided rounding | `expected/verify.txt` |
| `policy.py` | No separate tax gives more than 2.197119874: the upper bound in the same proof. Also an explicit joint tax that does better | exact fractions with one-sided rounding | `expected/policy.txt` |
| `crosscheck.py` | The same bounds with other quadrature rules | exact fractions with one-sided rounding | `expected/crosscheck.txt` |

```
python verify.py
python policy.py 1.2 1.8 1
python crosscheck.py
```

The data are in `witness.json`. The loss from separate taxes in Theorem 5 is the difference between these bounds and the value certified in `../two_sources`. The numerical value of the best separate tax is computed in `../prices/separable.py`.
