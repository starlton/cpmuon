# Releasing

## 1. Put the repository on GitHub (once)

Create an empty repository named `muon-completep-transfer` on github.com (no README, no license, no .gitignore), then:

```bash
cd muon-completep-transfer
git remote add origin https://github.com/starlton/muon-completep-transfer.git
git push -u origin main
```

GitHub Actions runs the test suite on every push (`.github/workflows/tests.yml`).

## 2. Publish cpmuon to PyPI

Create accounts on https://test.pypi.org and https://pypi.org, and an API token on each (Account settings -> API tokens).

```bash
python -m pip install --upgrade build twine
rm -rf dist && python -m build          # dist/cpmuon-0.1.0.tar.gz and dist/cpmuon-0.1.0-py3-none-any.whl
python -m twine check dist/*
python -m twine upload --repository testpypi dist/*      # username __token__, password: the TestPyPI token
pip install -i https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple cpmuon   # try it in a fresh venv
python -m twine upload dist/*                              # the real one; a version number can only be used once
```

Then tag the release: `git tag v0.1.0 && git push --tags`.

## 3. Post the paper to arXiv

Upload `paper/arxiv_source.tar.gz` (built by `scripts/build_arxiv_tarball.sh`): it holds `paper.tex`, `paper.bbl`,
`refs.bib` and the figure PDFs. Category: cs.LG. First-time submitters to cs.LG may need an endorsement from an
existing arXiv author.

For later versions: bump `version` in `pyproject.toml`, `cpmuon/__init__.py` and `CITATION.cff`, add a CHANGELOG entry.
