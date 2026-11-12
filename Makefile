.PHONY: gen check scan qa clean help

PY ?= uv run python
DENYLIST ?= $(HOME)/Documents/Project/side-hustle/.denylist-private.txt

help:
	@echo "make gen    generate the dataset into out/"
	@echo "make check  integrity checks (keys, row counts, defect counts, truth)"
	@echo "make scan   grep repo and output for denylisted words"
	@echo "make qa     ruff + pytest + check"
	@echo "make clean  remove generated output"

gen:
	$(PY) -m generator.cli --config config.yaml

check:
	$(PY) -m generator.cli --config config.yaml --check

# First pass of the NDA check. The denylist lives outside the repo.
scan:
	@test -f "$(DENYLIST)" || { echo "Denylist not found: $(DENYLIST)"; exit 2; }
	@if grep -rniIF -f "$(DENYLIST)" --exclude-dir=.git --exclude-dir=.venv . ; then \
	  echo "SCAN FAILED: denylisted term found"; exit 1; \
	else echo "scan clean"; fi

qa:
	uv run ruff check .
	uv run pytest -q
	$(MAKE) check

clean:
	rm -rf out/bronze out/truth
