# Geometric Analysis of Decision Stability and Reversal Bounds in Cosine-Based Scientific Citation Matching

Two masked sentences and two known references admit two assignments. Each document vector is a title plus a shared weight times its abstract, normalized after mixing. The sign of the difference between the two total cosine scores selects an assignment. A hit means agreement with the recorded citations. Checking scientific support requires reading the references.

## Source code for the paper

The implementation for equation (9) is in [sensitivitas_bobot.py](sensitivitas_bobot.py#L22-L28). Each row stores the two coefficients of the numerator and the three coefficients of the squared norm, in ascending powers of the abstract weight. This shortened version computes the recorded assignment score minus the swapped score.

```python
from math import sqrt

def margin(rows, w):
    def score(row):
        p, q, r, s, u = row
        return (p + w*q) / sqrt(r + w*s + w*w*u)
    return score(rows[0]) - score(rows[1])
```

| Paper result | Implementation | Output |
| --- | --- | --- |
| Tables I and III, raw-count example and recovery | [experiment.py](experiment.py) | [summary.json](results/summary.json) |
| Table II, exact reversal counts | [certify.py](certify.py) | [certificates.json](results/certificates.json) |
| Table IV, common set of 39,967 pairs | [robustness.py](robustness.py), [embedding.py](embedding.py) | [Term weights](results/robustness.json), [BGE](results/embedding.json) |
| Table V, field scale and title overlap | [controls.py](controls.py), [embedding.py](embedding.py) | [Controls](results/controls.json), [BGE subset](results/embedding.json) |
| Figure 4, precision at matched review budgets | [controls.py](controls.py) | [Review counts](results/controls.json), [plot data](results/review.dat) |
| Table VI, median effective weights | [controls.py](controls.py) | [scales](results/controls.json) |
| Table VII, 14 single-term deletions | [robustness.py](robustness.py) | [deleted_terms](results/robustness.json) |
| Table VIII, sensitivity to reused abstracts | [controls.py](controls.py) | [abstract_screen](results/controls.json) |

The metadata check groups references from eligible pairs by exact abstract text. Title keys retain only ASCII letters and digits after lowercasing. We flag a pair if either abstract occurs with multiple title keys anywhere in the sample. Of 8,794 distinct abstracts, 21 met this criterion. The filtered word-count analysis excludes 1,116 pairs. This is a sensitivity check, since title variants can trigger the screen and some mismatches can escape it. The main analysis keeps all eligible pairs.

## Reproduce

Run from the repository root with Python 3.10+, GNU Make, curl and sha256sum. The plots need pdfLaTeX with standalone, TikZ and PGFPlots 1.18. The main experiments use the Python standard library.

- `make test` runs the offline tests.
- `make data` downloads and verifies the [ACL Citation Dataset](https://github.com/citation-minami-lab/acl-citation-dataset) main ZIP. The SHA-256 in the Makefile pins revision 2817a40789373ce54e9dbafea64c016290bf105b. If the branch changes, supply the original archive as ACL-Citation-Dataset.zip. The check rejects changed inputs.
- `make reproduce` runs the word-count, TF-IDF, deletion, review, field-scale, title-overlap, abstract-reuse and exact-count experiments. It then renders all six PDFs, including the supplementary histogram. The embedding panel uses committed aggregate results.
- `make reproduce-full PYTHON=/path/to/python` also regenerates the embedding results before the other steps. Use an interpreter with NumPy and sentence-transformers. If no matching local embeddings-cache.npz exists, the script downloads [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) and encodes 44,921 distinct texts locally. No private text or credentials are needed. The original GPU run used [this script](kaggle/embed.py), sentence-transformers 5.7.0 and torch 2.11.0. This repository excludes raw data and the vector cache. Encoder revisions, libraries and hardware can change floating-point results.
- `make figures` rebuilds the PDFs using the committed figure inputs. Run `python3 -B strip.py` first if you edited the strip data.

## Evidence

[Derivation](bukti_batas.md) gives the bound and its attaining pair. [experiment.py](experiment.py) checks the witness against the archive, computes the accuracy grid and resamples entire papers 2,000 times with seed 2123. In [summary.json](results/summary.json), judul means title only, bobot is weight, and norma disamakan means equal field norms. A pair contributes once per radius in local_at_02. Signs +1, 0 and -1 mean recorded, tied and swapped. Ties remain in the denominator.

[certify.py](certify.py) independently counts sign changes on all 44,923 raw-count pairs by exact integer comparisons in a quadratic number field. It checks one-sided signs of the unsquared margin, subdivides ambiguous intervals and aborts if it cannot certify a count within 80 levels. [certificates.json](results/certificates.json) reports zero disagreements with the numerical algorithm. Its exact_by_parity field is a separate, weaker endpoint check. The 101-point accuracy grid is only for comparing weights. See W. Krandick and K. Mehlhorn, [New bounds for the Descartes method](https://doi.org/10.1016/j.jsc.2005.02.004), Theorem 2.

[robustness.py](robustness.py) fits IDF on file 1. [robustness.json](results/robustness.json) compares counts and TF-IDF on 39,967 pairs from files 2–8. Each of the 14 terms shared between the witness sentences and reference fields is removed individually before recomputing vectors. Deletion counts are exact. The observed optimum is the first best shared weight on the 101-point grid. Equal field norms instead allow a separate weight for each reference. Cited titles can recur across files.

[embedding.py](embedding.py) embeds each sentence, title and abstract separately. [embedding.json](results/embedding.json) reports both the full sample and the same files 2–8 under parts_2_8. TF-IDF and embedding reversal counts are numerical. [strip.py](strip.py) renders the three representations using only unstable pairs and a shared vertical scale. Each panel is sorted independently. The older pilot scripts use different sampling or grid conventions.

## Interpreting the controls

[controls.py](controls.py) runs with the Python standard library as part of `make reproduce`. After `make data`, run `python3 -B controls.py` to repeat just these checks. The BGE row uses `parts_2_8` and its `unseen` subset in [embedding.json](results/embedding.json). Recompute those with `make reproduce-full`.

- **Endpoint agreement.** Keys in `endpoints` give the start sign, end sign and number of interior reversals. Of 36,523 pairs with matching nonzero endpoint signs, 55 recorded and 31 swapped winners reversed twice. Two other double reversals began with a tie.
- **Review budget.** At weight 0.2 a strict error has margin below −1e−12. The local rule flags pairs with a reversal inside a radius of 0.01, 0.05 or 0.10. The comparison selects the same number of smallest absolute margins, with archive order breaking ties. At radius 0.05 the two rules catch 468 and 489 errors in 1,054 reviews. The precision difference is local minus margin in percentage points. For each of 2,000 draws, Python's random.Random(2123) resamples whole papers and both rules use the resampled local budget. The interval uses sorted draws 50 and 1,950 (one-based).
- **Field length.** The unit variants normalize each title and abstract separately. At weight 1 this gives the bisector. BGE already uses unit fields. On the same nominal interval, 17.16% of word-count pairs reverse with the original fields and 9.69% with unit fields. Separate normalization changes how far the documents move. The scale check below quantifies that difference.
- **Title overlap.** The 14,076 pairs in `unseen` come from 3,647 citing papers in files 2–8. Neither lowercased title matches a title used to fit IDF in file 1. This checks exact string overlap within ACL. It cannot exclude aliases or encoder pretraining exposure. No grid search is used on this subset.

## Matching the median effective weight

For a unit-field weight w, the effective coefficient of the original abstract is w times the ratio of title norm to abstract norm. For each lexical representation, `scale_check` takes the median m of the 79,934 ratios from both positions of all 39,967 evaluation pairs, counting repeated references at every occurrence. It uses no outcome labels. Scaling the abstract by c multiplies the linear coefficients by c and the quadratic coefficient by c². This lets the same numerical solver cover weights from 0 to c.

| Fields and weight range | Counts with a reversal | TF-IDF with a reversal |
| --- | ---: | ---: |
| Original [0, 1] | 17.16% | 11.21% |
| Unit [0, 1/m] | 16.95% | 11.25% |
| Original [0, m] | 9.97% | 8.21% |
| Unit [0, 1] | 9.69% | 8.21% |

In [controls.json](results/controls.json), `scales` reports the median ratio, the number of pairs reversing on each adjusted range and recovery at unit weight 0.2/m. For counts, rescaling brings the reversal rate close to the original rate, yet 523 pairs reverse under just one of the two paths. This is `different_stability`. The separate `different_decision` count compares the signs at original weight 0.2 and unit weight 0.2/m, including ties. These post hoc checks match a median across references, not the weight of each reference. Only the original raw-count path on [0, 1] has a corpus-wide exact certificate.

## Data attribution

K. Kobayashi, K. Koyama, H. Narimatsu and Y. Minami, [Dataset Construction for Scientific-Document Writing Support by Extracting Related Work Section and Citations from PDF Papers](https://aclanthology.org/2022.lrec-1.609/), LREC 2022, pp. 5673–5682. Data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The derived counts and figures use masked, tokenized sentences and reference metadata.
