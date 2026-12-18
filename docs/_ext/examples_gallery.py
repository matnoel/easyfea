"""Sphinx extension for the examples gallery: its ordering, its nesting and its nav."""

import os
import re
from pathlib import Path

from bs4 import BeautifulSoup

import easyfea
from easyfea.geoms import _init_geoms_n_instance


def natural_sort_key(s):
    """Split string into integers and letters for natural sorting."""
    return [
        int(text) if text.isdigit() else text.lower() for text in re.split(r"(\d+)", s)
    ]


def file_name_sort_key(filename):
    base = os.path.basename(filename)
    return natural_sort_key(base)


# Subsections ordered by increasing difficulty within each gallery (folder-name
# rank, shared across levels: root galleries, mechanics leaves, then beam/phasefield).
_ORDER = (
    "meshes mechanics elastic structural modal mesh_optimization homogenization "
    "hyperelastic contact inelastic fracture cardiac scalar inverse custom "
    "machine_learning heat dic beam phasefield"
)
_SUBSECTION_RANK = {name: rank for rank, name in enumerate(_ORDER.split())}


def subsection_sort_key(path):
    base = os.path.basename(os.path.normpath(path))
    return (_SUBSECTION_RANK.get(base, len(_SUBSECTION_RANK)), base)


class ResetEasyFEA:
    """Reset EasyFEA module to default settings.\n
    Adapted from PyVista (doc/source/conf.py)."""

    def __call__(self, gallery_conf, fname):
        _init_geoms_n_instance()
        easyfea.Tic.clear()

    def __repr__(self):
        return "ResetEasyFEA"


reset_easyfea = ResetEasyFEA()


def _toctree_under_title(app, docname, source):
    """Let the left nav nest the gallery pages.

    sphinx-gallery gives every heading of a parent page the same level, and writes the
    toctree of its sub-pages after the last one: the theme only follows the first
    section, so the sub-pages vanish from the nav. Move the toctree under the title."""
    if not (docname.startswith("examples/") and docname.endswith("/index")):
        return
    text = source[0]
    match = re.search(r"^\.\. toctree::\n(?:[ \t]+.*\n|\n)*", text, re.M)
    title = re.search(r"^.+\n=+\n", text, re.M)
    if match and title and title.end() < match.start():
        block = match.group(0)
        text = text[: match.start()] + text[match.end() :]
        source[0] = text[: title.end()] + "\n" + block + text[title.end() :]


_GRID = '.. raw:: html\n\n    <div class="sphx-glr-thumbnails">\n\n.. thumbnail-parent-div-open\n\n'
_EMPTY_GRID = _GRID + ".. thumbnail-parent-div-close\n\n.. raw:: html\n\n    </div>\n"


def _demote(text):
    """Headings one level down."""
    levels = "=-~^\"'"
    return re.sub(
        r"^(\S.*)\n([=\-~^\"])\2+$",
        lambda m: m[1] + "\n" + levels[levels.index(m[2]) + 1] * len(m[1]),
        text,
        flags=re.M,
    )


def _fill_nested_galleries(app, text, folder):
    """Fill the empty section of each nested gallery with its page, recursively."""
    for index in folder.glob("*/index.rst"):
        child = index.read_text()
        start = text.find("\n" + re.search(r"^\S.*\n=+\n", child, re.M)[0])
        i = text.find(_EMPTY_GRID, start)
        if start < 0 or i < 0 or i != text.find(_GRID, start):
            continue
        app.env.note_dependency(str(index))
        body = _fill_nested_galleries(app, child, index.parent)
        body = body[body.find(_GRID) : body.find(".. only:: html\n\n .. rst-class::")]
        body = re.sub(r"^\.\. toctree::\n(?:[ \t]+.*\n|\n)*", "", body, flags=re.M)
        text = text[:i] + _demote(body) + text[i + len(_EMPTY_GRID) :]
    return text


def _inline_nested_galleries(app, docname, source):
    # sphinx-gallery nests one folder deep: a parent page leaves the section of a
    # nested gallery (mechanics, structural) empty.
    if docname.startswith("examples/") and docname.endswith("/index"):
        folder = Path(app.env.doc2path(docname)).parent
        text = _fill_nested_galleries(app, source[0], folder)
        title = re.search(r"^\S.*\n=+\n", text, re.M).end()
        source[0] = text[:title] + _demote(text[title:])  # sections under the title


def _hide_scripts_from_nav(app, pagename, templatename, context, doctree):
    """Scripts stay in the toctree (their page keeps the section nav) but are not
    listed in the left nav: a gallery page shows their thumbnails."""
    generate = context.get("generate_toctree_html")
    if generate is None or not pagename.startswith("examples/"):
        return

    def generate_without_scripts(*args, **kwargs):
        html = generate(*args, **kwargs)
        soup = BeautifulSoup(str(html), "html.parser")
        for link in soup.select("li > a.reference"):
            if link.decomposed:  # inside an entry already removed
                continue
            href = link["href"]  # the current page links to itself with "#"
            if not href.startswith("#") and not href.endswith("index.html"):
                link.find_parent("li").decompose()
        for details in soup.select("li.has-children > details"):
            if not details.find("li"):  # only scripts below: no toggle left
                li = details.find_parent("li")
                li["class"] = [c for c in li["class"] if c != "has-children"]
                details.decompose()
        return str(soup)

    context["generate_toctree_html"] = generate_without_scripts


def _github_source_link(app, docname, source):
    """Link each example page to its script on GitHub, below the download link."""
    if not docname.startswith("examples/"):
        return
    pattern = (
        r"(    \.\. container:: sphx-glr-download sphx-glr-download-python\n\n.*\n)"
    )
    url = f"https://github.com/matnoel/EasyFEA/blob/{app.config.html_context['github_version']}/{docname}.py"
    link = (
        "\n    .. container:: sphx-glr-download sphx-glr-download-github\n\n"
        f"      `View source on GitHub <{url}>`_\n"
    )
    source[0] = re.sub(pattern, lambda m: m.group(1) + link, source[0], count=1)


def setup(app):
    app.connect("source-read", _inline_nested_galleries)
    app.connect("source-read", _toctree_under_title)
    app.connect("source-read", _github_source_link)
    app.connect("html-page-context", _hide_scripts_from_nav, priority=900)
    return {"parallel_read_safe": True}
