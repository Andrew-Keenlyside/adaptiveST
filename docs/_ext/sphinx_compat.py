"""Griffe extension: read adaptiveST's Sphinx-style source conventions for mkdocstrings.

The package documents constants and dataclass fields with ``#:`` comments, and its
docstrings cross-reference with Sphinx roles (``:func:`eigen```). Griffe reads neither.
This extension, used only by the documentation build (``mkdocs.yml``):

- gives an attribute without a docstring the text of the ``#:`` comment lines above it;
- rewrites each Sphinx role as a mkdocstrings cross-reference when its target is one of
  the package's public names (``__all__``) or a member of one, and as plain code otherwise.

The source files are not changed.
"""

from __future__ import annotations

import re

import griffe

PACKAGE = "adaptivest"
ROLE = re.compile(r":(?:py:)?(?:func|meth|class|attr|data|const|obj|mod|exc):`(~?)([^`]+)`")


class SphinxCompat(griffe.Extension):
    """``#:`` comments as attribute docstrings; Sphinx roles as cross-references."""

    def on_attribute_instance(self, *, node, attr, agent, **kwargs) -> None:
        if attr.docstring is not None or not attr.lineno:
            return
        lines = attr.lines_collection[attr.filepath]
        comment = []
        i = attr.lineno - 2  # the line above the assignment (0-based)
        while i >= 0 and lines[i].strip().startswith("#:"):
            comment.insert(0, lines[i].strip()[2:].strip())
            i -= 1
        if comment:
            attr.docstring = griffe.Docstring(
                "\n".join(comment),
                lineno=i + 2,
                endlineno=attr.lineno - 1,
                parent=attr,
                parser=getattr(agent, "docstring_parser", None),
                parser_options=getattr(agent, "docstring_options", None),
            )

    def on_package(self, *, pkg, **kwargs) -> None:
        if pkg.name != PACKAGE:
            return
        public = set(pkg.exports or ())
        for obj in _walk(pkg):
            if obj.docstring is not None and ":" in obj.docstring.value:
                obj.docstring.value = ROLE.sub(lambda m: _link(m, obj, public), obj.docstring.value)


def _walk(obj):
    yield obj
    for member in obj.members.values():
        if not member.is_alias:
            yield from _walk(member)


def _link(match, obj, public) -> str:
    """A role as ``[`name`][adaptivest.name]`` when the target is documented, else as ``name``."""
    tilde, target = match.group(1), match.group(2).strip()
    text = target.rsplit(".", 1)[-1] if tilde else target
    rel = target[len(PACKAGE) + 1 :] if target.startswith(PACKAGE + ".") else target
    if rel.split(".")[0] in public:
        return f"[`{text}`][{PACKAGE}.{rel}]"
    # A member named relative to its class, e.g. :attr:`scale_window_rule` inside AdaptiveScales.
    cls = obj if obj.is_class else obj.parent
    if cls is not None and cls.is_class and cls.name in public and rel.split(".")[0] in cls.members:
        return f"[`{text}`][{PACKAGE}.{cls.name}.{rel}]"
    return f"`{text}`"
