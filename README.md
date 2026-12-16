# Cosine-based pairwise citation matching

Two sentences and two references admit two assignments. This experiment removes the citation anchors and checks which assignment has the higher total cosine similarity. The document vector is the normalized sum of a title and a weighted abstract. The reference assignment comes from the published text. A match cannot establish that a citation supports a claim.

## Reproduction

Run from the repository root on Linux with Python 3.10+, GNU Make, curl and sha256sum. For PDF graphics install pdfLaTeX with standalone, TikZ and PGFPlots 1.18. Python uses only the standard library.

- `make test` runs the offline unit tests.
- `make data` downloads the [ACL Citation Dataset](https://github.com/citation-minami-lab/acl-citation-dataset) and verifies its SHA-256. The input is the GitHub main ZIP at revision 2817a40789373ce54e9dbafea64c016290bf105b. If the branch changes, supply the original archive as `ACL-Citation-Dataset.zip`. Verification fails on a different archive.
- `make reproduce` checks the data and tests, computes both experiments and rebuilds the four plots. For numbers only, run `make data test && python3 -B experiment.py && python3 -B robustness.py`.
- `make figures` only rebuilds the PDF figures from the committed aggregate data.

## What to check

[Proof and witness](bukti_batas.md) explains why the maximum is three. [experiment.py](experiment.py) verifies the witness coefficients against the raw dataset and encloses four signs with rational arithmetic. [batas_pembalikan.py](batas_pembalikan.py) finds numerical sign changes using polynomial subdivision and the original margin. Very close roots may be missed. The 101-point accuracy grid is separate from root finding.

[Summary](results/summary.json) includes 44,923 pairs from 6,932 papers, 7,726 pairs with reversals and two percentile intervals from 2,000 paired paper-level bootstrap replicates (seed 2123). Keys use Indonesian labels. Judul means title only, bobot means weight and norma disamakan means equal field norms. Signs +1, 0 and -1 mean recorded, tied and swapped. Ties remain in the denominator. [Robustness](results/robustness.json) compares raw counts with smoothed TF-IDF fitted on part 1 and evaluated on parts 2–8. Cited titles may recur across parts. This is an exploratory check. Its witness entry follows the pair that attains the bound under both weightings. Summary keys starting with parts 2-8 repeat the bootstrap without the pilot file.

The helper modules cek_sitasi, semua_pasangan, sensitivitas_bobot and validasi_sitasi include earlier pilot runs. These have different sampling or grid rules. Use the two main experiments above for the paper.

## Data attribution

K. Kobayashi, K. Koyama, H. Narimatsu and Y. Minami, [Dataset Construction for Scientific-Document Writing Support by Extracting Related Work Section and Citations from PDF Papers](https://aclanthology.org/2022.lrec-1.609/), LREC 2022, pp. 5673–5682. Data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Derived counts and figures use masked, tokenized sentences and reference metadata. The input archive is excluded.

The local_at_02 entries count pairs with at least one reversal strictly within 0.01, 0.05 or 0.10 of 0.20, grouped by decision at 0.20. A pair counts once per radius. A tolerance of 1e-12 excludes roots on the window boundaries.

## Certificates and embeddings

[certify.py](certify.py) recomputes every pair with a detected reversal from integer word counts and encloses the margin between roots and at both ends with rational bounds. [results/certificates.json](results/certificates.json) counts pairs whose reported reversals are certified, and pairs whose count is exact by parity and the bound of three.

[embedding.py](embedding.py) repeats the analysis with BAAI/bge-small-en-v1.5 vectors for each masked sentence, title and abstract, embedded separately. It needs numpy and either the cache `embeddings-cache.npz` (not committed) or sentence-transformers. The cache was computed once on a Kaggle GPU with [kaggle/embed.py](kaggle/embed.py) (sentence-transformers 5.7.0, torch 2.11.0). Results are in [results/embedding.json](results/embedding.json). [strip.py](strip.py) turns results/strips.json and results/strips-embedding.json into the decision strip figure.
