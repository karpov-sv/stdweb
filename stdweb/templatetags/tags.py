from django import template
from django.template.defaultfilters import stringfilter
from django.utils.safestring import mark_safe
from django.utils.html import escape, format_html
from django.urls import reverse
from django.conf import settings

import os
import uuid
import re

from functools import partial

from astropy.io import fits
from astropy.table import Table

from . import filters

register = template.Library()


def task_file_link(m, task=None):
    name = m.group(2)
    url = reverse('task_files', kwargs={'id':task.id, 'path':name})

    return r"<a href='" + url + "'>" + name + r"</a>"

@register.simple_tag
def task_file_contents(task, filename, highlight=False):
    path = os.path.join(task.path(), filename)

    contents = ""

    try:
        with open(path, "r") as f:
            contents = f.read()
    except:
        pass

    contents = escape(contents)

    if highlight:
        # Highlight some patterns in the text
        contents = re.sub(r"^(----\s+(.+)+\s+----)$",
                          r"<span class='text-primary'>\1</span>",
                          contents, flags=re.MULTILINE)

        contents = re.sub(r"^(RuntimeError:)(.*)$",
                          r"\1<span class='text-danger fw-bold'>\2</span>",
                          contents, flags=re.MULTILINE)

        contents = re.sub(r"^(\S+Error:)(.*)$",
                          r"\1<span class='text-danger'>\2</span>",
                          contents, flags=re.MULTILINE)

        contents = re.sub(r"^(Warning:)(.*)$",
                          r"\1<span class='text-danger'>\2</span>",
                          contents, flags=re.MULTILINE)

        contents = re.sub(r"^(\s*\d*\.\d+s\b)(.*)$",
                          r"<span class='text-info'>\1</span>\2",
                          contents, flags=re.MULTILINE)

        contents = re.sub(r"\b(file:((\w+/)?\w+\.\w+))\b",
                          partial(task_file_link, task=task),
                          contents, flags=re.MULTILINE)

    return mark_safe(contents)


@register.simple_tag
def task_file_table(task, filename):
    path = os.path.join(task.path(), filename)

    contents = ""

    try:
        table = Table.read(path)

        contents = filters.show_table(table)
    except:
        pass

    return mark_safe(contents)


@register.simple_tag
def task_fits_header(task, filename):
    path = os.path.join(task.path(), filename)

    try:
        header = fits.getheader(path, -1)
        contents = filters.header_to_string(header)
    except:
        contents = "Cannot get FITS header from " + filename

    return mark_safe(contents)


@register.simple_tag
def make_uuid():
    return str(uuid.uuid1())


# Code borrowed from https://stackoverflow.com/a/3715794
@register.tag('make_list')
def make_list(parser, token):
    bits = token.contents.split()
    if len(bits) >= 4 and bits[-2] == "as":
        varname = bits[-1]
        items = bits[1:-2]
        return MakeListNode(items, varname)
    else:
        raise template.TemplateSyntaxError("%r expected format is 'item [item ...] as varname'" % bits[0])


class MakeListNode(template.Node):
    def __init__(self, items, varname):
        self.items = items
        self.varname = varname

    def render(self, context):
        items = map(template.Variable, self.items)
        context[self.varname] = [ i.resolve(context) for i in items ]
        return ""


@register.simple_tag
def free_disk_space():
    s = os.statvfs(settings.TASKS_PATH)
    return s.f_bavail*s.f_frsize


# Processing steps as shown in the task list
TASK_STEPS = {
    'stacking': 'stacking',
    'inspect': 'inspection',
    'photometry': 'photometry',
    'transients_simple': 'transients',
    'subtraction': 'subtraction',
}

# Target cutouts that may be previewed in the task list, along with the task page section
# they belong to. First existing file is used, as older tasks keep them under another name
TASK_CUTOUTS = [
    {'files': ['targets/target_0000.cutout', 'target.cutout'],
     'label': 'Target in direct image', 'icon': 'fa-crosshairs', 'section': 'section-target'},
    {'files': ['sub_target.cutout'],
     'label': 'Target in difference image', 'icon': 'fa-adjust', 'section': 'section-target-diff'},
]


@register.simple_tag
def task_steps(task):
    """Processing steps of the task as {'name', 'state'}, without the ones that never ran."""
    from ..views_tasks import task_step_states

    states = task_step_states(task)

    return [{'name': name, 'state': states[step]} for step,name in TASK_STEPS.items() if step in states]


@register.simple_tag
def task_state_is_step(task):
    """Whether the task state is just the state of one of its processing steps."""
    state = task.state.removesuffix('_done').removesuffix('_failed')

    return state in TASK_STEPS


@register.simple_tag
def task_cutouts(task):
    """Target cutouts the task has, with their modification times."""
    result = []

    for cutout in TASK_CUTOUTS:
        for name in cutout['files']:
            try:
                timestamp = int(os.path.getmtime(os.path.join(task.path(), name)))
            except OSError:
                continue

            result.append({**cutout, 'file': name, 'timestamp': timestamp})
            break

    return result


@register.simple_tag(takes_context=True)
def sort_link(context, key, label, title=''):
    """Link sorting the task list by the key, or reversing the order if it is already sorted so."""
    sort = context['sort']
    params = context['request'].GET.copy()
    params.pop('page', None)
    params['sort'] = '-' + key if sort == key else key

    icon = {key: 'fa-caret-up', '-' + key: 'fa-caret-down'}.get(sort)

    return format_html(
        '<a class="list-link text-body text-decoration-none text-nowrap" href="?{}" title="{}">{}{}</a>',
        params.urlencode(), title or f"Sort by {label.lower()}", label,
        format_html(' <i class="fa {}"></i>', icon) if icon else '')
