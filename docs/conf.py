"""Build the user, methodology and testing manuals from the same Markdown sources."""
import os
from pathlib import Path
import re
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
project = 'GARNET'
author = 'GARNET contributors'
release = '0.1.0'
extensions = ['myst_parser', 'sphinx.ext.mathjax', 'sphinx.ext.autodoc']
source_suffix = {'.rst': 'restructuredtext', '.md': 'markdown'}
root_doc = 'index'
exclude_patterns = ['_build', 'report.html', '*_plan.md', '*_design.md', 'development_assessments.md',
                    # Upstream audit records: Markdown on GitHub, not manual pages.
                    'qa/sph_audit_2026-11-13.md', 'qa/sph_audit_evidence/**']
myst_heading_anchors = 4
myst_enable_extensions = ['amsmath', 'dollarmath', 'colon_fence']
# Heading levels of the pages are their authors' choice: a skipped level changes nothing
# in the manuals. Every other warning stays an error of the build.
suppress_warnings = ['myst.header']
html_theme = 'alabaster'
html_title = 'GARNET manuals'
html_static_path = []
latex_engine = 'pdflatex'
latex_documents = [
    ('user/index', 'garnet-user-manual.tex', 'GARNET User Manual', author, 'manual', False),
    ('testing/index', 'garnet-testing-manual.tex', 'GARNET Testing and Verification Manual', author, 'manual', False),
    ('methodology/index', 'garnet-methodology-manual.tex', 'GARNET Software Methodology Manual', author, 'manual', False),
]
latex_elements = {'papersize': 'a4paper', 'pointsize': '11pt', 'fontpkg': r'\usepackage{lmodern}', 'fncychap': '', 'preamble': r'\DeclareUnicodeCharacter{2212}{\ensuremath{-}}\setlength{\headheight}{15pt}'}

# Links that leave the manuals.
#
# The pages are Markdown that is also read on GitHub, where a relative link to any path
# of the repository works. In the manuals MyST resolves a link to a page of this build,
# and copies any other file (a script, a table) as a download. Two kinds of link have no
# target here: a folder, and a Markdown page the build does not hold (a README under
# tests/ or vv/, a development plan excluded above). Those are turned into links to the
# repository when a page is read; the page itself stays as it is written. A link to a
# path that does not exist is left alone, so it stays an error of the build.
repository_url = 'https://github.com/jin-li/GARNET'
repository_branch = 'main'
# Paths that were removed from the repository and are still cited by a dated record:
# linked as they were at the last commit that had them.
removed_paths = {
    'tests/legacy': ('tree', 'f416a9355e7bfd67b36234cb8363d34146898480'),
}

_LINK = re.compile(r'(?<!!)(\[(?:[^\[\]]|\[[^\[\]]*\])*\])\(([^()\s]+)\)')
_FENCE = re.compile(r'^\s*(```|~~~)')


def _repository_link(app, docname, target):
    """The repository URL of a relative link that leaves the manuals, or None."""
    path, sep, anchor = target.partition('#')
    if not path or ':' in path or path.startswith('/'):
        return None  # an anchor of the same page, a URL, or an absolute path
    docs = Path(app.srcdir)
    root = docs.parent
    full = Path(os.path.normpath((docs / docname).parent / path))
    if not full.is_relative_to(root):
        return None
    relative = full.relative_to(root).as_posix()
    if full.is_dir():
        kind, revision = 'tree', repository_branch
    elif full.is_file() and full.suffix in app.config.source_suffix:
        if full.is_relative_to(docs) and \
                full.relative_to(docs).with_suffix('').as_posix() in app.env.found_docs:
            return None  # a page of the manuals
        kind, revision = 'blob', repository_branch
    elif relative in removed_paths:
        kind, revision = removed_paths[relative]
    else:
        return None  # any other file: MyST copies it as a download; a dead link: an error
    return f'{repository_url}/{kind}/{revision}/{relative}{sep}{anchor}'


def _link_outside_the_manuals(app, docname, source):
    if Path(app.env.doc2path(docname)).suffix != '.md':
        return

    def replace(match):
        url = _repository_link(app, docname, match.group(2))
        return match.group(0) if url is None else f'{match.group(1)}({url})'

    parts, text, fenced = [], [], False
    for line in source[0].splitlines(keepends=True):
        if _FENCE.match(line):  # a code block is copied as it is
            if not fenced:
                parts.append(_LINK.sub(replace, ''.join(text)))
                text = []
            fenced = not fenced
            parts.append(line)
        elif fenced:
            parts.append(line)
        else:
            text.append(line)
    parts.append(_LINK.sub(replace, ''.join(text)))
    source[0] = ''.join(parts)


def setup(app):
    app.connect('source-read', _link_outside_the_manuals)
