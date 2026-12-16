"""Render a user-supplied text chat template without running model repository code."""
from jinja2 import TemplateError, nodes
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment


class GenerationBlock(Extension):
    """Hugging Face assistant-mask markers leave rendered text unchanged."""
    tags = {"generation"}

    def parse(self, parser):
        line = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return nodes.Scope(body).set_lineno(line)


def _refuse(message: str):
    raise TemplateError(message)


def compile_template(source: str):
    environment = ImmutableSandboxedEnvironment(
        extensions=[GenerationBlock, "jinja2.ext.loopcontrols"],
        autoescape=False, trim_blocks=True, lstrip_blocks=True,
    )
    environment.globals["raise_exception"] = _refuse
    return environment.from_string(source)
