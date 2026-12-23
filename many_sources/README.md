# Many sources

Numbers refer to the text in `../paper`. Standard library only. Run from this folder, with assertions enabled.

| Program | What it does | Arithmetic | Expected output |
| --- | --- | --- | --- |
| `highdim.py` | Evaluates the bounds of Proposition 20 for given numbers of sources | exact fractions with one-sided rounding | `expected/highdim.txt` |
| `polynomial8_check.py` | Tests identities used in the proof of Theorem 6 at finitely many points | exact fractions | `expected/polynomial8_check.txt` |
| `transport8_check.py` | Tests further identities used in the proof of Theorem 6 at finitely many points | exact fractions | `expected/transport8_check.txt` |

```
python highdim.py
python polynomial8_check.py
python transport8_check.py
```

Theorem 6 has a written proof. It does not rest on these programs, and they say nothing about the number of sources from which the asymptotic statements apply.
