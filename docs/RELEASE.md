# Publishing the code on GitHub and getting a Zenodo DOI

Repository: https://github.com/mohammadmalik-ux/agnpcomplab

1. Upload the contents of this folder to the repository (web: *Add file → Upload files*, or `git push`).
2. Log in to https://zenodo.org with your GitHub account → *Account → GitHub* → switch the
   `agnpcomplab` repository **ON**.
3. On GitHub: *Releases → Draft a new release* → tag `v1.0.1` → *Publish release*.
   Zenodo archives the release automatically and issues a DOI (10.5281/zenodo.NNNNNNN).
4. Add the DOI to `CITATION.cff` (`doi:` field), to `README.md` (Cite section) and to the manuscript
   (Data Availability).
5. Optional – PyPI: `python -m build && python -m twine upload dist/*` (needs a PyPI account); then
   `pip install agnpcomplab` works for everyone.
