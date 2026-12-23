# Optimal Taxation with Multidimensional Private Information: Joint Taxation, the Onset of Pooling, and Equilibrium Prices

Tohid Atashbar. Version 1.0, 23 December 2026. Not yet peer reviewed.

DOI (all versions): [10.5281/zenodo.25552600](https://doi.org/10.5281/zenodo.25552600). Version 1.0: [10.5281/zenodo.25552601](https://doi.org/10.5281/zenodo.25552601).

We study how a government should tax several sources of income of the same person when productivity in each source is private information and the tax may depend on all earnings. In a benchmark economy with independent, uniformly distributed productivities, quadratic effort cost and exponential welfare, we determine the optimal tax on two sources and prove its optimality against every tax. Its value is certified with an error below 10^(-12), and no two types choose the same earnings. At an optimum that separates types near the least productive one, that type's welfare weight is below d+1 times the average, where d is the number of sources. With two sources and unrestricted transfers there is one threshold in inequality aversion, between 1.324 and 1.326: all types separate up to it, and a positive share pools above it. In the benchmark all types separate with up to three sources, and a positive share pools with four or more. Separate taxes are never optimal there. With two sources they lose between 0.000553 and 0.000574 units of consumption per person. With many sources a tax on total earnings attains the first two terms of the loss from private information, and the further gain from joint taxation is of exact order sqrt(d)/log(d). When prices are endogenous, a price-indexed tax implements the optimum as the only equilibrium, while a nominal schedule can have a second one. Some proofs are computer-assisted and use exact or interval arithmetic. The paper has not yet been peer reviewed.

## Contents

- `paper/`: the text (`optimal_taxation_multidimensional_private_information.pdf`) and its source. Two annexes treat the geometry and computation of optimal taxes, and endogenous prices.
- `two_sources/`: the certified optimum for two sources.
- `threshold/`: the threshold in inequality aversion.
- `dimensions/`: three and more sources.
- `separate_taxes/`: bounds on the best separate tax.
- `many_sources/`: bounds and identities for many sources.
- `prices/`: numerical values for the example with two equilibria.
- `annex_checks/`: constants in the first annex.
- `run_all.py`: runs the programs and compares their output with the saved output.
- `SHA256SUMS`: checksums of all files.

Each folder has a README that says what every program verifies, how to run it and what it should print.

## A short check

```
cd two_sources
python certify.py
```

This needs only Python 3.10 or later. It verifies in integer arithmetic the polynomial behind Theorem 1 and the value of the optimum. `python run_all.py` in the main folder makes seventeen runs of the exact Python programs and compares their output with the saved output. It was run on a copy of this repository, and all seventeen outputs agree. The options `--cpp` and `--all` add the C++ program, the ball arithmetic and the floating-point programs; these were rerun from their original folders and not through `run_all.py`.

The programs of all five drafts behind the text were run again on a second machine, and every certificate gave its stored verdict. Three long floating-point programs of one draft did not finish within the time allowed; they are not used in the text and are not in this repository. On that machine the C++ program for three and four sources needed two small changes, described in `dimensions/README.md`.

To rebuild the PDF, run `pdflatex` three times on `paper/optimal_taxation_multidimensional_private_information.tex`.

## What is checked exactly and what is not

The programs verify finitely many inequalities, in exact integer or rational arithmetic or in ball arithmetic. In one place, the bounds behind Proposition 37, the last sums are in double precision with a safety margin. The programs in `prices/` use floating point and give numerical values only. The arguments that connect the inequalities with the theorems are written proofs. The section "How this work was carried out" and the last appendix of the text say which results rest on which programs. No proof has been formally verified.

## How this work was carried out

The modeling work in this text was carried out by the author with the use of two AI systems, Astra 6.3 (OpenAI) and Claude Fable 5.2 (Anthropic), along with his own AI modeling tool, Economic Modeling Studio ("The Studio"), https://github.com/tatashbar/Economic-Modeling-Studio, under the author's direction and step-by-step guidance. The author chose the problem, directed the work at each stage, decided which results to pursue and set the standards of verification. Under that direction the results, their proofs, the programs and the first version of the text were obtained with Astra. Separate checks were then made with Claude Fable 5.2. They went through the proofs in separate readings, one for each part of the text, and reran the programs. The author has read the statements of the results and followed the overall structure of the proofs, but has not checked every argument line by line. The line-by-line verification was delegated to a second AI system, Claude Fable 5.2, which checked the arguments in separate readings and corrected them where needed. The author is responsible for the content and for any errors. The results have not yet been peer reviewed.

See the section of that name in the text for the checks that were made and the corrections that followed.

The views expressed in this text are those of the author and do not necessarily represent the views of the IMF, its Executive Board, or IMF management.

## Licence

Text, coefficient files and saved outputs: CC BY 4.0. Programs: MIT. See `LICENSE`.

## How to cite

Atashbar, T. (2026). *Optimal Taxation with Multidimensional Private Information. Joint Taxation, the Onset of Pooling, and Equilibrium Prices.* Version 1.0, 23 December 2026. https://doi.org/10.5281/zenodo.25552600 (all versions); https://github.com/tatashbar/optimal-taxation-multidimensional-private-information. See `CITATION.cff`.
