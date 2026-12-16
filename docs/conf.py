# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

import os
import re
import string
import inspect
import sys

# No matplotlib window while building: set before anything imports pyplot, and in the
# environment so the gallery's parallel workers inherit it (they never run this file).
os.environ["MPLBACKEND"] = "Agg"

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import pyvista  # noqa: E402
import easyfea  # noqa: E402
from easyfea.geoms import _init_geoms_n_instance  # noqa: E402
from pyvista.plotting.utilities.sphinx_gallery import DynamicScraper  # noqa: E402
import trame_pyvista  # noqa: E402, F401  # raises on a trame-vtk/VTK mismatch, which the gallery would otherwise hide by going static

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "gallery"))
import gltf_gallery  # noqa: E402

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = "easyfea"
copyright = "2026, Matthieu Noel"
author = "Matthieu Noel"

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "myst_parser",  # markdown
    # DOC
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.linkcode",
    "sphinx.ext.autosummary",
    "sphinx_copybutton",
    # plots and gallery
    "jupyter_sphinx",
    "sphinx_gallery.gen_gallery",
    "sphinx_design",
    "pyvista.ext.plot_directive",
    "pyvista.ext.viewer_directive",
    "sphinx.ext.duration",  # Measure durations of Sphinx processing
]

suppress_warnings = [
    "toc.not_included",
    "toc.not_readable",
]

# -- Auto doc ---------------------------------------------------

templates_path = ["_templates"]
exclude_patterns = ["_build", "_cache", "Thumbs.db", ".DS_Store"]

# https://www.sphinx-doc.org/en/master/usage/extensions/autodoc.html#automatically-document-modules
autodoc_default_options = {
    "members": True,
    "private-members": True,
    "undoc-members": True,
    "show-inheritance": False,
    "member-order": "groupwise",
}
maximum_signature_line_length = 88


def linkcode_resolve(
    domain: str, info: dict[str, str], edit: bool = False
) -> str | None:
    """Determine the URL corresponding to a Python object.

    Parameters
    ----------
    domain : str
        Only useful when 'py'.

    info : dict
        With keys "module" and "fullname".

    edit : bool, default=False
        Jump right to the edit page.

    Returns
    -------
    str
        The code URL. Empty string if there is no valid link.

    Notes
    -----
    This function is used by the `sphinx.ext.linkcode` extension to create the "[Source]"
    button whose link is edited in this function.

    Adapted from PyVista (pyvista/pyvista/core/utilities/docs.py).
    """

    if domain != "py":
        return None

    modname = info["module"]
    fullname = info["fullname"]

    # Little clean up to avoid pyvista.pyvista
    if fullname.startswith(modname):
        fullname = fullname[len(modname) + 1 :]

    submod = sys.modules.get(modname)
    if submod is None:
        return None

    obj = submod
    for part in fullname.split("."):
        try:
            obj = getattr(obj, part)
        except Exception:
            return None

    # deal with our decorators properly
    while hasattr(obj, "fget"):
        obj = obj.fget

    # deal with wrapped object
    while hasattr(obj, "__wrapped__"):
        obj = obj.__wrapped__
    try:
        fn = inspect.getsourcefile(obj)
    except Exception:
        fn = None

    if not fn:
        try:
            fn = inspect.getsourcefile(sys.modules[obj.__module__])
        except Exception:
            return None
        return None

    fn = os.path.relpath(fn, start=os.path.dirname(easyfea.__file__))
    fn = "/".join(os.path.normpath(fn).split(os.sep))

    try:
        source, lineno = inspect.getsourcelines(obj)
    except Exception:
        lineno = None

    linespec = f"#L{lineno}-L{lineno + len(source) - 1}" if lineno and not edit else ""

    blob_or_edit = "edit" if edit else "blob"
    github = "https://github.com/matnoel/EasyFEA"
    link = f"{github}/{blob_or_edit}/main/src/easyfea/{fn}{linespec}"
    return link


# -- Gallery configuration ---------------------------------------------------

# Manage errors
pyvista.set_error_output_file("errors.txt")
# Ensure that offscreen rendering is used for docs generation
pyvista.OFF_SCREEN = True  # disables showing figures in a GUI window
# Preferred plotting style for documentation
pyvista.set_plot_theme("document")

# necessary when building the sphinx gallery
pyvista.BUILDING_GALLERY = True
os.environ["PYVISTA_BUILDING_GALLERY"] = "true"
os.environ["EASYFEA_BUILDING_GALLERY"] = "true"
# the gallery's parallel workers never run this file, they only inherit the environment
os.environ["PYVISTA_OFF_SCREEN"] = "true"
os.environ["PYVISTA_PLOT_THEME"] = "document"


def natural_sort_key(s):
    """Split string into integers and letters for natural sorting."""
    return [
        int(text) if text.isdigit() else text.lower() for text in re.split(r"(\d+)", s)
    ]


def file_name_sort_key(filename):
    base = os.path.basename(filename)
    return natural_sort_key(base)


# Subsections are ordered by increasing difficulty within each gallery (folder-name rank,
# shared across levels: root galleries, mechanics leaves, then the deeper beam/phasefield).
_SUBSECTION_RANK = {
    name: rank
    for rank, name in enumerate(
        [
            "meshes",
            "mechanics",
            "elastic",
            "structural",
            "modal",
            "mesh_optimization",
            "homogenization",
            "hyperelastic",
            "contact",
            "inelastic",
            "fracture",
            "cardiac",
            "scalar",
            "inverse",
            "custom",
            "machine_learning",
            "heat",
            "dic",
            "beam",
            "phasefield",
        ]
    )
}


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

gltf_gallery.prepare()

# Absolute paths, so sphinx-gallery's duplicate check measures folder depth correctly
# instead of recursing into every nested gallery under every root and double-counting them.
_examples = os.path.join(os.path.dirname(__file__), "..", "examples")

# https://sphinx-gallery.github.io/stable/configuration.html
sphinx_gallery_conf = {
    "examples_dirs": [
        _examples,
        os.path.join(_examples, "mechanics"),
        os.path.join(_examples, "mechanics", "structural"),
        os.path.join(_examples, "mechanics", "fracture"),
        os.path.join(_examples, "inverse"),
        os.path.join(_examples, "scalar"),
    ],
    "gallery_dirs": [
        "examples",
        "examples/mechanics",
        "examples/mechanics/structural",
        "examples/mechanics/fracture",
        "examples/inverse",
        "examples/scalar",
    ],
    "abort_on_example_error": True,
    "image_scrapers": (DynamicScraper(), "matplotlib", gltf_gallery.GLTFScraper()),
    "download_all_examples": False,
    "remove_config_comments": True,
    "filename_pattern": r".*\.py",
    "ignore_pattern": r"__init__\.py|bi_ventricular\.py",
    "within_subsection_order": file_name_sort_key,
    "subsection_order": subsection_sort_key,
    "thumbnail_size": (640, 448),
    "reset_modules": (reset_easyfea,),
    "line_numbers": True,
    "parallel": True,
}

# Flatten nested galleries in the generated docs only (source layout unchanged):
# sphinx-gallery supports one level of subsections per gallery, so an intermediate
# gallery (mechanics, scalar, ...) appears on its parent page as a heading over an
# empty thumbnail grid. Splice the intermediate gallery's generated sections into
# the parent page, replacing that empty grid.
_EMPTY_THUMB_DIV = """.. raw:: html

    <div class="sphx-glr-thumbnails">

.. thumbnail-parent-div-open

.. thumbnail-parent-div-close

.. raw:: html

    </div>"""

_NESTED_GALLERIES = {
    "Mechanics": "mechanics",
    "Scalar simulations": "scalar",
    "Inverse simulations": "inverse",
    "Structural simulations": os.path.join("mechanics", "structural"),
    "Fracture simulations": os.path.join("mechanics", "fracture"),
}


def _demote_headings(text, level):
    # Sphinx-gallery generates every heading with `=`; shift injected sections to
    # deeper adornments so section -> subsection -> subsubsection nest properly.
    if level == 0:
        return text
    char = ["=", "-", "^", '"', "'"][min(level, 4)]
    return re.sub(
        r"^(.+)\n(=+)\s*$",
        lambda m: f"{m.group(1)}\n{char * len(m.group(2))}",
        text,
        flags=re.M,
    )


def _expand_nested_galleries(text, level=0, own=None):
    while _EMPTY_THUMB_DIV in text:
        idx = text.index(_EMPTY_THUMB_DIV)
        headings = list(
            re.finditer(r"^(.+)\n[=\-^\"']+\s*$", text[:idx], flags=re.M)
        )
        if not headings or headings[-1].group(1) not in _NESTED_GALLERIES:
            break
        rel = _NESTED_GALLERIES[headings[-1].group(1)]
        # The gallery's own empty grid (no direct scripts) is just dropped; its
        # sections already follow on its own page.
        body = "" if rel == own else _nested_gallery_body(rel, level + 1)
        text = text[:idx] + body + text[idx + len(_EMPTY_THUMB_DIV) :]
    return text


def _nested_gallery_body(rel, level):
    path = os.path.join(os.path.dirname(__file__), "examples", rel, "index.rst")
    with open(path, encoding="utf-8") as f:
        text = f.read()
    cut = text.rfind("\n.. toctree::")
    if cut > 0:
        text = text[:cut]
    lines = [
        line
        for line in text.splitlines()
        if line.strip() != ":orphan:" and not re.match(r"^\.\. _[^:]+:\s*$", line)
    ]
    text = "\n".join(lines)
    idx = text.find(_EMPTY_THUMB_DIV)
    if idx >= 0:
        text = text[idx + len(_EMPTY_THUMB_DIV) :]
    return _expand_nested_galleries(_demote_headings(text.strip(), level), level, own=rel)


def _flatten_nested_galleries(app, docname, source):
    own = {"examples/mechanics/index": "mechanics"}.get(docname)
    if docname in ("examples/index", "examples/mechanics/index"):
        source[0] = _expand_nested_galleries(source[0], own=own)


# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output
# https://fontawesome.com/search

html_theme = "pydata_sphinx_theme"  # "furo", "pydata_sphinx_theme"
html_theme_options = {
    "icon_links": [
        {
            "name": "GitHub",
            "url": "https://github.com/matnoel/EasyFEA",
            "icon": "fa-brands fa-github",
            "type": "fontawesome",
        },
        {
            "name": "PyPI",
            "url": "https://pypi.org/project/easyfea/",
            "icon": "fa-brands fa-python",
            "type": "fontawesome",
        },
        {
            "name": "Discussions",
            "url": "https://github.com/matnoel/EasyFEA/discussions",
            "icon": "fa-solid fa-comment",
            "type": "fontawesome",
        },
        {
            "name": "Issues",
            "url": "https://github.com/matnoel/EasyFEA/issues",
            "icon": "fa-solid fa-issues",
            "type": "fontawesome",
        },
    ],
    "use_edit_page_button": True,
}

html_context = {
    "github_user": "matnoel",
    "github_repo": "EasyFEA",
    "github_version": "main",
    "doc_path": "docs/",
}

# https://pydata-sphinx-theme.readthedocs.io/en/stable/examples/no-sidebar.html
html_sidebars = {
    "gallery/index": [],
}

html_title = "EasyFEA"

html_static_path = ["_static"]
html_extra_path = [os.path.relpath(gltf_gallery.extra_dir, os.path.dirname(__file__))]
html_css_files = ["custom.css", "gallery.css"]

# -- Latex -------------------------------------------------

myst_enable_extensions = [
    "amsmath",
    "dollarmath",
]


def get_function(function: str, arg: str):
    return chr(92) + function + "{" + arg + "}"


def get_dict_formats(
    function: str, format: str, letters: str = string.ascii_letters
) -> dict[str, str]:
    # {letter}{format}: \function{letter}
    return {f"{letter}{format}": get_function(function, letter) for letter in letters}


mathjax3_config = {
    "loader": {"load": ["input/tex"]},
    "tex": {
        "macros": {
            **get_dict_formats("mathrm", "rm"),
            **get_dict_formats("mathcal", "c"),
            **get_dict_formats("mathbf", "bf"),
            **get_dict_formats("mathbb", "bb"),
            **get_dict_formats("boldsymbol", "b"),
            # operators
            "grad": r"\boldsymbol{\nabla}",
            "lap": r"\boldsymbol{\Delta}",
            "diver": r"\boldsymbol{\nabla} \cdot",
            "dpartial": [r"\dfrac{\partial #1}{\partial #2}", 2],
            "dNpartial": [r"\dfrac{\partial^#1 #2}{\partial #3 ^#1}", 3],
            # others
            "dt": r"\Delta t",
            # meca
            "Eps": r"\boldsymbol{\varepsilon}",
            "Sig": r"\boldsymbol{\sigma}",
            # differentitation
            "dO": r"\drm \Omega",
            "dS": r"\drm S",
        }
    },
}

# -- Setup -------------------------------------------------


def skip_member_handler(app, obj_type, name, obj, skip, options):
    # https://www.sphinx-doc.org/en/master/usage/extensions/autodoc.html#event-autodoc-skip-member
    # app: the Sphinx application object
    # obj_type: the type of the object which the docstring belongs to (one of 'module', 'class', 'exception', 'function', 'decorator', 'method', 'property', 'attribute', 'data', or 'type')
    # name: the fully qualified name of the object
    # obj: the object itself
    # skip: a boolean indicating if autodoc will skip this member if the user handler does not override the decision
    # options: the options given to the directive: an object with attributes corresponding to the options used in the auto directive, e.g. inherited_members, undoc_members, or show_inheritance.

    # remove private methods
    if "__" in name and name.startswith("_"):
        return True

    # ignore numpy, scipy, ... imports
    module = getattr(obj, "__module__", "")
    if module and not module.startswith("easyfea"):
        return True

    return skip  # default behavior


def setup(app):
    app.connect("autodoc-skip-member", skip_member_handler)
    app.connect("source-read", _flatten_nested_galleries)
