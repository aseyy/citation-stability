.DEFAULT_GOAL := reproduce
DATA = ACL-Citation-Dataset.zip
SHA = 5d0b18e43f23472152fa38c839c2c8135c6e1426f6b7b7fff22e784b106ca3d3
.PHONY: reproduce data test figures reproduce-full
PYTHON ?= python3

reproduce-full: data test
	$(PYTHON) -B embedding.py
	$(MAKE) reproduce

reproduce: data test
	$(PYTHON) -B experiment.py
	$(PYTHON) -B robustness.py
	$(PYTHON) -B controls.py
	$(PYTHON) -B certify.py
	$(PYTHON) -B strip.py
	$(MAKE) figures

data: $(DATA)
	echo "$(SHA)  $(DATA)" | sha256sum -c -

$(DATA):
	curl -fsSL https://codeload.github.com/citation-minami-lab/acl-citation-dataset/zip/refs/heads/main -o $@.tmp
	echo "$(SHA)  $@.tmp" | sha256sum -c -
	mv $@.tmp $@

test:
	$(PYTHON) -B -m unittest

figures:
	cd figures && for name in accuracy crossings geometry witness strip review; do \
	  pdflatex -halt-on-error -interaction=batchmode $$name.tex || exit 1; \
	done
