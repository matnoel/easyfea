{{ name | lower }}
{{ underline }}

.. automodule:: {{ fullname }}
   :imported-members:
{% if modules %}

.. autosummary::
   :toctree:
   :recursive:
{% for item in modules %}
   {{ item }}
{%- endfor %}
{% endif %}
