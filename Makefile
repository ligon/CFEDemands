ORG_INPUTS = Empirics/cfe_estimation.org \
	     Empirics/regression.org Files/input_files.org

.PHONY: tangle wheel build upload localinstall devinstall clean test CHANGES.txt release test-release

all: tangle test devinstall wheel

tangle: .tangle

.tangle: $(ORG_INPUTS) 
	(cd Empirics; ../tangle.sh cfe_estimation.org)
	#(cd Empirics; ../tangle.sh result.org)
	(cd Empirics; ../tangle.sh regression.org)
	(cd Files; ../tangle.sh input_files.org)
	touch .tangle

test: .test

.test: .tangle
	poetry run pytest cfe/test/
	touch .test

build: pyproject.toml tangle test CHANGES.txt
	rm -rf dist
	poetry build

wheel: build

CHANGES.txt:
	git log --pretty='medium' > CHANGES.txt

localinstall: clean wheel
	poetry install

devinstall: tangle test
	poetry install

upload: wheel
	poetry publish

# Publishes to GitHub and PyPI. See README.org for notes and retries.
# Keep all side effects in the recipe so that make -n release is safe.
release: export BUMP ?= patch
release:
	@bash scripts/release.sh

test-release:
	@bash tests/release.sh

clean:
	-rm -f dist/*.tar.gz dist/*.exe dist/*.whl
	-rm -f CHANGES.txt
	-rm -f .test
	-rm -f .tangle
	-rm -f cfe/test/*.py
	-rm -f cfe/stochastic_test/*.py
