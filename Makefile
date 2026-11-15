.PHONY: gen check scan qa clean help

PY ?= uv run python
DENYLIST ?= $(HOME)/Documents/Project/side-hustle/.denylist-private.txt

help:
	@echo "make gen    generate the dataset into out/"
	@echo "make check  integrity checks (keys, row counts, defect counts, truth)"
	@echo "make scan   grep repo and output for denylisted words"
	@echo "make qa     ruff + pytest + gen + check (self-contained)"
	@echo "make clean  remove generated output"

gen:
	$(PY) -m generator.cli --config config.yaml

check:
	$(PY) -m generator.cli --config config.yaml --check

# First pass of the NDA check. The denylist lives outside the repo.
scan:
	@test -f "$(DENYLIST)" || { echo "Denylist not found: $(DENYLIST)"; exit 2; }
	@tmp=$$(mktemp); trap 'rm -f "$$tmp"' EXIT; \
	sed -e 's/\r$$//' -e 's/[[:space:]]*$$//' "$(DENYLIST)" | grep -vE '^(#|$$)' > "$$tmp"; \
	n=$$(wc -l < "$$tmp"); \
	[ "$$n" -gt 0 ] || { echo "Denylist has no usable terms"; exit 2; }; \
	echo "scanning with $$n terms (blank lines and # comments ignored)"; \
	if grep -rilIF -f "$$tmp" --exclude-dir=.git --exclude-dir=.venv . ; then \
	  echo "SCAN FAILED: denylisted term found in the files listed above"; exit 1; \
	else echo "scan clean"; fi

qa:
	uv run ruff check .
	uv run pytest -q
	$(MAKE) gen
	$(MAKE) check

clean:
	rm -rf out/bronze out/truth
