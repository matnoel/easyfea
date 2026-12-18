# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

import os
import re
import string
import subprocess
import inspect
import sys

from bs4 import BeautifulSoup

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
    # sphinx_gallery_conf holds functions and classes, which cannot be pickled
    "config.cache",
]

# -- Auto doc ---------------------------------------------------

templates_path = ["_templates"]
autosummary_generate = True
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


def _github_ref() -> str:
    """The release tag when the sources are exactly a release, `main` otherwise."""
    try:
        return subprocess.run(
            ["git", "describe", "--exact-match", "--tags", "HEAD"],
            cwd=os.path.dirname(__file__),
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except Exception:
        return "main"


_GITHUB_REF = _github_ref()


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
    link = f"{github}/{blob_or_edit}/{_GITHUB_REF}/src/easyfea/{fn}{linespec}"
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
    # True follows sphinx -j; RTD passes none, so a serial gallery that timed out: 2 workers there
    "parallel": 2 if os.environ.get("READTHEDOCS") else True,
}

# -- jupyter-execute ---------------------------------------------------------

from traitlets.config import Config  # noqa: E402

# jupyter-sphinx's defaults, plus CurveZMQ keys for each kernel: its traffic is
# encrypted, so ipykernel no longer warns about plain-text TCP.
jupyter_execute_kwargs = dict(
    timeout=-1,
    allow_errors=True,
    store_widget_state=True,
    config=Config(KernelManager={"transport_encryption": "required"}),
)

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
    "use_edit_page_button": False,
    "secondary_sidebar_items": {
        "index": ["page-toc"],
        "beginners_guide/**": ["page-toc"],
        "concepts/**": ["page-toc"],
        "howto/**": ["page-toc"],
        "api/**": ["page-toc"],
        "gallery/**": ["page-toc"],
        "examples/**": [],
    },
    "show_nav_level": 3,
    "navigation_depth": 4,
}

html_context = {
    "github_user": "matnoel",
    "github_repo": "EasyFEA",
    "github_version": _GITHUB_REF,
    "doc_path": "docs/",
}

# https://pydata-sphinx-theme.readthedocs.io/en/stable/examples/no-sidebar.html
html_sidebars = {
    "gallery/index": [],
}

html_title = "EasyFEA"
html_show_sourcelink = False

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


def _resolve_module(name: str):
    """The module `easyfea.a.b` names, also when it is an alias (`easyfea.simulations.time_schemes`)."""
    obj = easyfea
    for part in name.split(".")[1:]:
        obj = getattr(obj, part)
    return obj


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

    # document a class or function once, on its home: the public module that defines
    # it, or the package re-exporting it from its private modules. A generated page
    # is named after its module (`api/generated/easyfea.fem.elems`).
    if (
        obj_type == "module"
        and getattr(options, "imported_members", False)
        and (inspect.isclass(obj) or inspect.isfunction(obj))
    ):
        home = []
        for part in module.split("."):
            if part.startswith("_"):
                break
            home.append(part)
        documented = _resolve_module(app.env.docname.rsplit("/", 1)[-1]).__name__
        if ".".join(home) != documented:
            return True

    return skip  # default behavior


def _unset_mpl_backend(app):
    # The gallery has generated its pages (workers inherited Agg): the kernels of
    # jupyter-execute must not, or they lose the inline backend and show no figure.
    os.environ.pop("MPLBACKEND", None)


def _generate_nested_autosummary(app):
    # autosummary writes one level of `:recursive:` stubs per run: repeat it until no
    # stub is new, so a clean build needs one pass.
    from sphinx.ext.autosummary import process_generate_options

    stubs = os.path.join(app.srcdir, "api", "generated")
    count = -1
    while count != (count := len(os.listdir(stubs)) if os.path.isdir(stubs) else 0):
        process_generate_options(app)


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
    url = f"https://github.com/matnoel/EasyFEA/blob/{_GITHUB_REF}/{docname}.py"
    link = (
        "\n    .. container:: sphx-glr-download sphx-glr-download-github\n\n"
        f"      `View source on GitHub <{url}>`_\n"
    )
    source[0] = re.sub(pattern, lambda m: m.group(1) + link, source[0], count=1)


def setup(app):
    app.connect("builder-inited", _generate_nested_autosummary, priority=900)
    app.connect("builder-inited", _unset_mpl_backend)
    app.connect("autodoc-skip-member", skip_member_handler)
    app.connect("source-read", _toctree_under_title)
    app.connect("source-read", _github_source_link)
    app.connect("html-page-context", _hide_scripts_from_nav, priority=900)
