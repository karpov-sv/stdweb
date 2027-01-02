from django.http import HttpResponse, FileResponse, HttpResponseRedirect, JsonResponse, HttpResponseForbidden
from django.template.response import TemplateResponse
from django.urls import reverse
from django.db import NotSupportedError
from django.db.models import Q, F, Func, CharField, Case, When
from django.db.models.functions import Lower
from django.db.models.fields.json import KeyTransform
from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.contrib.auth.views import redirect_to_login
from django.views.decorators.cache import cache_page
from django.views.decorators.http import require_POST
from django.utils.cache import patch_cache_control
from django.conf import settings
from django.shortcuts import get_object_or_404
from django.core.cache import cache

import os, glob, shutil
import json
from collections import Counter
from functools import wraps
import numpy as np

from astropy.table import Table
from astropy.io import fits

from stdpipe.utils import file_write, file_read
from stdpipe import astrometry

from . import views
from . import models
from . import forms
from . import celery_tasks
from . import celery
from . import processing
from . import utils
from .action_logging import log_action


def task_view_required(view):
    """Only let the users who may view the task in, and ask anonymous ones to log in.

    It should go before `cache_page`, as cached responses are shared between the users.
    """
    @wraps(view)
    def wrapper(request, id=None, **kwargs):
        if not request.user.is_authenticated:
            return redirect_to_login(request.get_full_path())

        task = get_object_or_404(models.Task, id=id)
        if not task.can_view(request.user):
            return HttpResponseForbidden("You don't have permission to view this task")

        response = view(request, id=id, **kwargs)
        # Should not be stored by any proxy in between
        patch_cache_control(response, private=True)

        return response

    return wrapper


class JSONKeyType(Func):
    """Type of the value of a top-level key in JSON field, as reported by the database."""
    output_field = CharField()

    # Type names for every supported backend: SQLite, PostgreSQL, MySQL
    NUMBER = ['integer', 'real', 'number', 'INTEGER', 'DOUBLE', 'DECIMAL']
    STRING = ['text', 'string', 'STRING']

    def __init__(self, field, key, **extra):
        super().__init__(F(field), **extra)
        self.key = key

    def _compile_lhs(self, compiler):
        return compiler.compile(self.source_expressions[0])

    def as_sql(self, compiler, connection, **extra):
        raise NotSupportedError(f"JSON key type is not supported on {connection.vendor}")

    def as_sqlite(self, compiler, connection, **extra):
        lhs, params = self._compile_lhs(compiler)
        return f"JSON_TYPE({lhs}, %s)", (*params, f'$."{self.key}"')

    def as_mysql(self, compiler, connection, **extra):
        lhs, params = self._compile_lhs(compiler)
        return f"JSON_TYPE(JSON_EXTRACT({lhs}, %s))", (*params, f'$."{self.key}"')

    def as_postgresql(self, compiler, connection, **extra):
        lhs, params = self._compile_lhs(compiler)
        return f"JSONB_TYPEOF({lhs} -> %s)", (*params, self.key)


_KEYWORD_LOOKUPS = {'<': 'lt', '<=': 'lte', '>': 'gt', '>=': 'gte'}


def _filter_tasks_by_keywords(tasks, criteria):
    """Filter tasks by (key, op, value) criteria imposed on task config keywords."""
    for i, (key, op, value) in enumerate(criteria):
        name = f"_kw{i}"
        tasks = tasks.annotate(**{name: KeyTransform(key, 'config')})

        if op in ('=', '!='):
            # Strings are matched case-insensitively, typed values also exactly
            cond = Q(**{f"{name}__iexact": str(value)})
            if not isinstance(value, str):
                cond |= Q(**{name: value})

            if op == '!=':
                cond = Q(**{f"{name}__isnull": False}) & ~cond
        else:
            # Range comparisons only between values of the same JSON type
            tname = f"_kwt{i}"
            tasks = tasks.annotate(**{tname: JSONKeyType('config', key)})

            if isinstance(value, (int, float)) and not isinstance(value, bool):
                cond = Q(**{f"{tname}__in": JSONKeyType.NUMBER})
            else:
                value = str(value)
                cond = Q(**{f"{tname}__in": JSONKeyType.STRING})

            cond &= Q(**{f"{name}__{_KEYWORD_LOOKUPS[op]}": value})

        tasks = tasks.filter(cond)

    return tasks


def filter_tasks_by_query(tasks, query):
    """
    Filter tasks by the query string, used both by the web UI and REST API.

    key=value style criteria are imposed on task config keywords, and the rest
    is either a coordinate query or a plain text search.
    """
    # key=value criteria on task config keywords
    query, criteria = utils.parse_keyword_query(query or '')
    if criteria:
        tasks = _filter_tasks_by_keywords(tasks, criteria)

    if query:
        # Coordinate query?..
        ra0, dec0, sr0 = utils.resolve_coordinates(query)

        if ra0 is not None and dec0 is not None:
            pks = []
            for task in tasks:
                if task.ra is not None and task.dec is not None and task.radius is not None:
                    dist = astrometry.spherical_distance(task.ra, task.dec, ra0, dec0)

                    if sr0 is not None and dist < sr0:
                        pks.append(task.pk)
                    elif sr0 is None and dist < task.radius:
                        pks.append(task.pk)

            tasks = tasks.filter(pk__in=pks)
        else:
            # Otherwise plain text search
            for token in query.split():
                tasks = tasks.filter(
                    Q(original_name__icontains=token) |
                    Q(title__icontains=token) |
                    Q(user__username__icontains=token) |
                    Q(user__first_name__icontains=token) |
                    Q(user__last_name__icontains=token) |
                    Q(groups__name__icontains=token)
                )
            # M2M join can yield duplicate rows
            tasks = tasks.distinct()

    return tasks


def _get_visible_tasks(request, show_shared=False, show_all=False):
    """Tasks the list may show to the user, before any filtering.

    These are user's own tasks, optionally along with the ones shared with any of the
    user's groups, or with everything the user has access to.
    """
    if show_all:
        return models.Task.accessible_to(request.user)

    cond = Q(user=request.user)
    if show_shared:
        cond |= Q(groups__user=request.user)

    return models.Task.objects.filter(cond).distinct()


def _get_filtered_tasks(request):
    """Extract shared task filtering logic. Returns (queryset, form)."""
    form = forms.TasksFilterForm(
        request.GET,
        show_shared=request.user.groups.exists(),
        show_all=request.user.is_staff or request.user.has_perm('stdweb.view_all_tasks'),
    )

    # Invalid values are just ignored, and the rest is still used
    form.is_valid()
    values = form.cleaned_data

    tasks = _get_visible_tasks(
        request, show_shared=values.get('show_shared'), show_all=values.get('show_all'))
    tasks = filter_tasks_by_query(tasks, values.get('query'))

    if values.get('state') == 'running':
        tasks = tasks.filter(celery_id__isnull=False)
    elif values.get('state') == 'failed':
        tasks = tasks.filter(Q(state__contains='failed') | Q(state__contains='cancelled'))

    if values.get('filter'):
        tasks = tasks.filter(config__filter=values['filter'])

    # Goes last, as it has to look at the files of every remaining task
    if values.get('step'):
        tasks = tasks.filter(pk__in=[
            _.pk for _ in tasks if task_step_states(_).get(values['step']) == 'done'])

    return sort_tasks(tasks, request.GET.get('sort', '')), form


# What the task list may be sorted by: either a model field, or a config keyword along
# with the JSON types its values should have to be comparable
TASKS_SORT = {
    'created': 'created',
    'modified': 'modified',
    'name': Lower('original_name'),
    'ra': 'ra',
    'filter': ('filter', JSONKeyType.STRING),
    'time': ('time', JSONKeyType.STRING),
    'mag_limit': ('mag_limit', JSONKeyType.NUMBER),
}
TASKS_SORT_DEFAULT = '-created'


def sort_tasks(tasks, sort):
    """Sort by the given key, in reverse if it is prefixed with a minus.

    The tasks without corresponding value always go last.
    """
    if sort.removeprefix('-') not in TASKS_SORT:
        sort = TASKS_SORT_DEFAULT

    key = TASKS_SORT[sort.removeprefix('-')]

    # Filtering may involve joins and DISTINCT, which restrict what we may sort by
    tasks = models.Task.objects.filter(pk__in=tasks.order_by().values('pk'))

    if isinstance(key, tuple):
        name, types = key
        tasks = tasks.alias(_sort_type=JSONKeyType('config', name))
        key = Case(When(_sort_type__in=types, then=KeyTransform(name, 'config')), default=None)
    elif isinstance(key, str):
        key = F(key)

    order = key.desc(nulls_last=True) if sort.startswith('-') else key.asc(nulls_last=True)

    return tasks.order_by(order, '-id')


def tasks(request, id=None):
    context = {}

    if id:
        if not request.user.is_authenticated:
            return redirect_to_login(request.get_full_path())

        task = get_object_or_404(models.Task, id=id)
        path = task.path()

        if not task.can_view(request.user):
            return HttpResponseForbidden("You don't have permission to view this task")

        # Permissions
        context['user_may_submit'] = task.can_edit(request.user)

        # Group sharing
        context['task_groups'] = list(task.groups.order_by('name'))
        context['shareable_groups'] = models.accessible_groups(request.user)
        # Groups the current user belongs to, used to flag badges for groups
        # the user is not a member of.
        context['user_group_ids'] = set(request.user.groups.values_list('id', flat=True))

        # Clear the link to queued task if it was revoked
        if task.celery_id:
            ctask = celery.app.AsyncResult(task.celery_id)
            if ctask.state == 'REVOKED' or ctask.state == 'FAILURE':
                task.celery_id = None
                task.state = 'failed' # Should we do it?
                task.complete()
                task.save()

        # Prevent task operations if it is still running
        if task.celery_id is not None and request.method == 'POST':
            messages.warning(request, f"Task {id} is already running")
            return HttpResponseRedirect(request.path_info)

        all_forms = {}

        all_forms['inspect'] = forms.TaskInspectForm(request.POST or None, initial = task.config | {'raw_config': task.config})
        all_forms['photometry'] = forms.TaskPhotometryForm(request.POST or None, initial = task.config)
        all_forms['transients_simple'] = forms.TaskTransientsSimpleForm(request.POST or None, initial = task.config)
        all_forms['subtraction'] = forms.TaskSubtractionForm(request.POST or None, initial = task.config)

        for name,form in all_forms.items():
            context['form_'+name] = form

        # Form actions
        if request.method == 'POST':
            # Nothing may be changed without proper permissions, including the config.
            # Duplicating is harmless for the task itself
            action = request.POST.get('action')
            if not context['user_may_submit'] and action != 'duplicate_task':
                messages.error(request, f"Cannot perform action {action} on task {id} belonging to {task.user.username}")
                return HttpResponseRedirect(request.path_info)

            # Handle forms
            form_type = request.POST.get('form_type')
            form = all_forms.get(form_type)
            if form and form.is_valid():
                # Handle uploaded files, if any
                if 'custom_template' in request.FILES and context['user_may_submit']:
                    views.handle_uploaded_file(request.FILES['custom_template'],
                                               os.path.join(task.path(), 'custom_template.fits'))
                    messages.info(request, "Custom template uploaded as custom_template.fits")

                if context['user_may_submit']:
                    for name,value in form.cleaned_data.items():
                        # we do not want these to go to task.config
                        ignored_fields = [
                            'form_type',
                            'crop_x1', 'crop_y1', 'crop_x2', 'crop_y2',
                            'raw_config',
                            # 'run_photometry', 'run_simple_transients', 'run_subtraction',
                        ]
                        if name not in ignored_fields:
                            if name in form.changed_data or name not in task.config:
                                # update only changed or new fields
                                task.config[name] = value

                    task.save()

                # Special handling for in-form buttons
                if request.POST.get('action_custom_mask'):
                    return HttpResponseRedirect(reverse('task_mask', kwargs={'id': task.id, 'mode': 'template'}))

                # Handle actions
                if action == 'delete_task':
                    # Only owner or staff may delete the task
                    if task.can_delete(request.user):
                        log_action('task_delete', task=task, request=request,
                                   details={'original_name': task.original_name, 'access': 'web'})
                        task.delete()
                        messages.success(request, "Task " + str(id ) + " is deleted")
                        return HttpResponseRedirect(reverse('tasks'))
                    else:
                        messages.error(request, "Cannot delete task " + str(id) + " belonging to " + task.user.username)
                        return HttpResponseRedirect(request.path_info)

                if action == 'duplicate_task':
                    old_path = task.path()
                    old_id = task.id

                    # As per https://docs.djangoproject.com/en/5.2/topics/db/queries/#copying-model-instances
                    task.pk = None
                    task._state.adding = True
                    task.user = request.user
                    task.state = 'duplicated'
                    task.title = ((task.title + '\n') if task.title else '') + f'Duplicated from task {id}'
                    task.save() # To populate new task.id

                    try:
                        os.makedirs(task.path())
                    except OSError:
                        pass

                    for name in [
                            'image.fits', 'image.wcs',
                            'custom_mask.fits', 'custom_mask.json',
                            'custom_template.fits',
                            'custom_template_mask.fits', 'custom_template_mask.json'
                    ]:
                        if os.path.exists(os.path.join(old_path, name)):
                            shutil.copyfile(os.path.join(old_path, name), os.path.join(task.path(), name))

                    log_action('task_duplicate', task=task, request=request,
                               details={'source_task_id': old_id, 'access': 'web'})
                    messages.success(request, "Task duplicated as " + str(task.id))

                    return HttpResponseRedirect(reverse('tasks', kwargs={'id': task.id}))

                if action == 'fix_image':
                    # TODO: move to async celery task?..
                    processing.fix_image(os.path.join(task.path(), 'image.fits'), task.config)
                    messages.success(request, "Fixed the image header for task " + str(id))

                if action == 'update_config':
                    if 'raw_config' in form.changed_data:
                        task.config = form.cleaned_data.get('raw_config')
                        task.save()
                        messages.success(request, f"Config for task {str(id)} updated")
                    else:
                        messages.success(request, f"Config for task {str(id)} unchanged")

                if action == 'make_custom_mask':
                    return HttpResponseRedirect(reverse('task_mask', kwargs={'id': task.id, 'mode': 'image'}))

                if action == 'preprocess':
                    return HttpResponseRedirect(reverse('task_preprocess', kwargs={'id': task.id}))

                if action == 'stack':
                    celery_tasks.run_task_steps(task, ['stack'])
                    log_action('processing_start', task=task, request=request,
                               details={'steps': ['stack'], 'access': 'web'})
                    messages.success(request, "Started re-stacking for task " + str(id))

                if action in ['cleanup_task', 'archive_task']:
                    if action in ['cleanup_task']:
                        task.config = {} # We reset the config on cleanup but keep on archiving
                        log_action('task_cleanup', task=task, request=request, details={'access': 'web'})
                    elif action in ['archive_task']:
                        log_action('task_archive', task=task, request=request, details={'access': 'web'})
                    celery_tasks.run_task_steps(task, ['cleanup'])
                    messages.success(request, "Started cleanup for task " + str(id))

                if action == 'inspect_image':
                    steps = ['inspect']
                    if form.cleaned_data.get('run_photometry'):
                        steps.append('photometry')
                    if form.cleaned_data.get('run_subtraction'):
                        steps.append('subtraction')
                    celery_tasks.run_task_steps(task, steps)
                    log_action('processing_start', task=task, request=request,
                               details={'steps': steps, 'access': 'web'})
                    messages.success(request, "Started image inspection for task " + str(id))
                    if form.cleaned_data.get('run_photometry'):
                        messages.success(request, "Started image photometry for task " + str(id))
                    if form.cleaned_data.get('run_subtraction'):
                        messages.success(request, "Started template subtraction for task " + str(id))

                if action == 'photometry_image':
                    steps = ['photometry']
                    if form.cleaned_data.get('run_subtraction'):
                        steps.append('subtraction')
                    celery_tasks.run_task_steps(task, steps)
                    log_action('processing_start', task=task, request=request,
                               details={'steps': steps, 'access': 'web'})
                    messages.success(request, "Started image photometry for task " + str(id))
                    if form.cleaned_data.get('run_subtraction'):
                        messages.success(request, "Started template subtraction for task " + str(id))

                if action == 'transients_simple_image':
                    celery_tasks.run_task_steps(task, ['simple_transients'])
                    log_action('processing_start', task=task, request=request,
                               details={'steps': ['simple_transients'], 'access': 'web'})
                    messages.success(request, "Started simple transient detection for task " + str(id))

                if action == 'subtract_image':
                    celery_tasks.run_task_steps(task, ['subtraction'])
                    log_action('processing_start', task=task, request=request,
                               details={'steps': ['subtraction'], 'access': 'web'})
                    messages.success(request, "Started template subtraction for task " + str(id))

                return HttpResponseRedirect(request.path_info)

            elif form:
                for f,err in form.errors.items():
                    messages.error(request, f"Error in {f} field: {err}")

            return HttpResponseRedirect(request.path_info)

        # Display task
        context['task'] = task

        context['files'] = [os.path.split(_)[1] for _ in glob.glob(os.path.join(path, '*'))]

        # Marks in the contents rail, kept up to date by the state poller
        context['step_states'] = task_step_states(task)

        # Target cutouts
        context['target_cutouts'] = []
        if os.path.exists(os.path.join(path, 'targets')) and 'targets' in task.config:
            for i,target in enumerate(task.config['targets']):
                if os.path.exists(os.path.join(path, f"targets/target_{i:04d}.cutout")):
                    cutout = {
                        'path': f"targets/target_{i:04d}.cutout",
                        'ra': target.get('ra'), 'dec': target.get('dec'),
                    }

                    # Optional radial profile diagnostic plot
                    if os.path.exists(os.path.join(path, f"targets/target_{i:04d}_profile.png")):
                        cutout['profile'] = f"targets/target_{i:04d}_profile.png"

                    context['target_cutouts'].append(cutout)
        elif os.path.exists(os.path.join(path, 'target.cutout')):
            # Fallback to legacy path
            context['target_cutouts'].append(
                {'path': 'target.cutout', 'ra': task.config['target_ra'], 'dec': task.config['target_dec']}
            )

        # Additional info
        context['supported_filters'] = processing.supported_filters
        context['supported_catalogs'] = processing.supported_catalogs
        context['supported_templates'] = processing.supported_templates

        if 'candidates_simple.vot' in context['files']:
            candidates_simple = Table.read(os.path.join(path, 'candidates_simple.vot'))
            if candidates_simple:
                candidates_simple.sort('flux', reverse=True)
                context['candidates_simple'] = candidates_simple

        if 'candidates.vot' in context['files']:
            candidates = Table.read(os.path.join(path, 'candidates.vot'))
            if candidates:
                candidates.sort('flux', reverse=True)
                context['candidates'] = candidates

        return TemplateResponse(request, 'task.html', context=context)
    else:
        # The page itself requests just the list when it is filtered, sorted etc
        partial = request.headers.get('X-Requested-With') == 'XMLHttpRequest'

        if not request.user.is_authenticated:
            if partial:
                return HttpResponse("Not logged in", status=401)

            return redirect_to_login(request.get_full_path())

        # List all tasks
        tasks, form = _get_filtered_tasks(request)
        values = form.cleaned_data

        visible = _get_visible_tasks(
            request, show_shared=values.get('show_shared'), show_all=values.get('show_all'))

        if not partial:
            form.set_filters(Counter(
                name for _,name in visible.order_by().values_list('pk', 'config__filter')
                if name and isinstance(name, str)))

        query, _ = utils.parse_keyword_query(values.get('query') or '')
        ra0, dec0, sr0 = utils.resolve_coordinates(query)
        if ra0 is not None and dec0 is not None:
            context['center'] = {'ra': ra0, 'dec': dec0, 'sr': sr0}

        sort = request.GET.get('sort', '')

        context['form'] = form
        context['tasks'] = tasks.select_related('user').prefetch_related('groups')
        context['shown'] = tasks.count()
        context['total'] = visible.count()
        context['per_page'] = int(values.get('per_page') or 10)
        context['sort'] = sort if sort.removeprefix('-') in TASKS_SORT else TASKS_SORT_DEFAULT
        context['shareable_groups'] = models.accessible_groups(request.user)
        # Groups the current user belongs to, used to flag badges for tasks
        # shared with groups the user is not a member of.
        context['user_group_ids'] = set(request.user.groups.values_list('id', flat=True))

        response = TemplateResponse(
            request, 'tasks_list.html' if partial else 'tasks.html', context=context)
        # The same address is used for both, and they should not be mixed up by the browser
        response['Vary'] = 'X-Requested-With, Cookie'

        return response


@login_required
def tasks_matching(request):
    """Return JSON with ids and names of all tasks matching the current filter."""
    tasks, form = _get_filtered_tasks(request)

    return JsonResponse({'tasks': list(tasks.values_list('pk', 'original_name'))})


@login_required
def tasks_skymap_data(request):
    """Return JSON with spatial data for tasks matching the current filter."""
    tasks, form = _get_filtered_tasks(request)

    # Only include tasks with spatial data
    tasks = tasks.filter(ra__isnull=False, dec__isnull=False, radius__isnull=False)[:500]

    result = []
    for task in tasks:
        entry = {
            'id': task.id,
            'original_name': task.original_name,
            'title': task.title or '',
            'state': task.state,
            'user': task.user.username,
            'created': task.created.strftime('%Y-%m-%d %H:%M'),
            'ra': task.ra,
            'dec': task.dec,
            'radius': task.radius,
        }

        if task.moc and request.GET.get('include_moc'):
            try:
                from mocpy import MOC
                moc = MOC.from_string(task.moc)
                entry['moc_json'] = moc.serialize("json")
            except Exception:
                pass

        result.append(entry)

    return JsonResponse({'tasks': result})


@login_required
def tasks_actions(request):
    form = forms.TasksActionsForm(request.POST)

    if request.method == 'POST':
        if form.is_valid():
            # Ids may also be joined with commas, as the number of form fields is limited
            task_ids = [int(_) for value in form.cleaned_data['tasks']
                        for _ in value.split(',') if _.isdecimal()]
            action = request.POST.get('action')

            # For bulk group sharing: resolve the selected groups once, scoped
            # to those the user is allowed to manage.
            group_action = action in ('add_to_groups', 'remove_from_groups')
            if group_action:
                accessible = list(models.accessible_groups(request.user))
                selected_ids = set(request.POST.getlist('action_groups'))
                sel_groups = [g for g in accessible if str(g.id) in selected_ids]
                if not sel_groups:
                    messages.warning(request, "No groups selected")
                    return HttpResponseRedirect(form.cleaned_data['referer'])
            # Ids of the tasks that were actually acted upon
            processed = []

            for id in task_ids:
                # It may be gone since it was selected, which should not stop the rest
                task = models.Task.objects.filter(id=id).first()
                if task is None:
                    messages.warning(request, f"Task {id} does not exist anymore")
                    continue

                if action == 'delete':
                    if not task.can_delete(request.user):
                        messages.error(request, f"Cannot delete task {id} belonging to {task.user.username}")
                        continue

                    log_action('task_delete', task=task, request=request,
                               details={'original_name': task.original_name, 'access': 'web'})
                    task.delete()
                    processed.append(id)
                    continue

                if not task.can_edit(request.user):
                    messages.error(request, f"Cannot modify task {id} belonging to {task.user.username}")
                    continue

                if group_action:
                    if action == 'add_to_groups':
                        task.groups.add(*sel_groups)
                    else:
                        task.groups.remove(*sel_groups)
                    log_action('task_update', task=task, request=request,
                               details={'access': 'web', 'action': action,
                                        'groups': [_.name for _ in sel_groups]})
                    processed.append(id)

                if action in ('archive', 'cleanup'):
                    # Same as on the task page
                    if task.celery_id is not None:
                        messages.warning(request, f"Task {id} is already running")
                        continue

                    task.celery_id = celery_tasks.task_cleanup.delay(task.id).id
                    if action == 'cleanup':
                        task.config = {} # should we reset the config on cleanup?..
                    task.state = action
                    task.save()
                    log_action('task_' + action, task=task, request=request, details={'access': 'web'})
                    processed.append(id)

            if processed:
                # Single message for all tasks, as there may be a lot of them
                what = f"{len(processed)} task(s): {', '.join(str(_) for _ in processed)}"

                if group_action:
                    names = ", ".join(_.name for _ in sel_groups)
                    verb = "added to" if action == 'add_to_groups' else "removed from"
                    messages.success(request, f"{len(processed)} task(s) {verb} groups: {names}")
                elif action == 'archive':
                    messages.success(request, "Started archiving for " + what)
                elif action == 'cleanup':
                    messages.success(request, "Started cleanup for " + what)
                elif action == 'delete':
                    messages.success(request, "Deleted " + what)

            return HttpResponseRedirect(form.cleaned_data['referer'])

    return HttpResponseRedirect(reverse('tasks'))


@task_view_required
def task_download(request, id=None, path='', **kwargs):
    task = get_object_or_404(models.Task, id=id)

    return views.download(request, path, base=task.path(), **kwargs)


@task_view_required
@cache_page(15 * 60)
def task_preview(request, id=None, path='', **kwargs):
    task = get_object_or_404(models.Task, id=id)

    return views.preview(request, path, base=task.path(), **kwargs)


@task_view_required
@cache_page(15 * 60)
def task_cutout(request, id=None, path='', **kwargs):
    task = get_object_or_404(models.Task, id=id)

    return views.cutout(request, path, base=task.path(), **kwargs)


@task_view_required
def task_files(request, id, path=''):
    """Browse files within a task folder using the generic file browser."""
    task = get_object_or_404(models.Task, id=id)

    # Call generic list_files with task base path
    response = views.list_files(request, path=path, base=task.path())

    # Customize context for task-specific rendering
    context = response.context_data
    context['task'] = task
    context['task_id'] = id
    context['is_task_browser'] = True

    return response


def handle_task_mask_creation(
        task, width, height, areas, inverted=False,
        image_file='image.fits',
        mask_file='custom_mask.fits',
        json_file='custom_mask.json'
):
    """
    Create binary FITS mask from rectangular areas.

    Args:
        task: Task object
        width: Display width in pixels
        height: Display height in pixels
        areas: List of rectangular area dictionaries
        inverted: If True, mask everything except selected areas
        image_file: Source FITS file to get dimensions from
        mask_file: Output FITS mask filename
        json_file: Output JSON metadata filename

    Returns:
        True if mask created, False if no areas (mask deleted)
    """
    basepath = task.path()

    if not areas:
        # Delete existing mask files if no areas selected
        if os.path.exists(os.path.join(basepath, mask_file)):
            os.unlink(os.path.join(basepath, mask_file))

        if os.path.exists(os.path.join(basepath, json_file)):
            os.unlink(os.path.join(basepath, json_file))

        return False

    if os.path.exists(os.path.join(basepath, image_file)):
        header = fits.getheader(os.path.join(basepath, image_file), -1)
        scale = header['NAXIS1'] / width # FIXME: Should we assume it is the same for y?..

        mask = np.ones(shape=(header['NAXIS2'], header['NAXIS1']), dtype=bool)
        for area in areas:
            x0 = max(0, int(np.floor(scale*area['x'])))
            y0 = max(0, int(np.floor(scale*area['y'])))

            x1 = min(header['NAXIS1'], int(np.ceil(scale*(area['x'] + area['width']))))
            y1 = min(header['NAXIS2'], int(np.ceil(scale*(area['y'] + area['height']))))

            mask[y0:y1, x0:x1] = False

        mask = mask[::-1] # Flip the mask vertically as the origin is at bottom

        if inverted:
            mask = ~mask

        processing.fits_write(os.path.join(basepath, mask_file), mask.astype(np.uint8), compress=True)

        # Store masked areas for future re-use
        file_write(
            os.path.join(basepath, json_file),
            json.dumps(
                {'areas': areas, 'inverted': True if inverted else False},
                indent=4,
                sort_keys=False
            )
        )

    return True


@task_view_required
def task_mask(request, id=None, mode='image'):
    """
    Interactive mask creation for images or templates.

    Args:
        id: Task ID
        mode: 'image' for primary image mask, 'template' for template mask
    """
    task = get_object_or_404(models.Task, id=id)
    basepath = task.path()

    if request.method == 'POST' and not task.can_edit(request.user):
        messages.error(request, f"Cannot modify task {id} belonging to {task.user.username}")
        return HttpResponseRedirect(reverse('tasks', kwargs={'id': task.id}))

    # Determine which files to use based on mode
    if mode == 'template':
        image_file = 'custom_template.fits'
        mask_file = 'custom_template_mask.fits'
        json_file = 'custom_template_mask.json'

        # Validate template exists
        if not os.path.exists(os.path.join(basepath, image_file)):
            messages.error(request, "Custom template not found. Upload a template first.")
            return HttpResponseRedirect(reverse('tasks', kwargs={'id': task.id}))
    else:
        image_file = 'image.fits'
        mask_file = 'custom_mask.fits'
        json_file = 'custom_mask.json'

    if request.method == 'POST':
        areas = json.loads(request.POST.get('areas'))

        if handle_task_mask_creation(
                task,
                int(request.POST.get('width')),
                int(request.POST.get('height')),
                areas,
                inverted=bool(request.POST.get('inverted', False)),
                image_file=image_file,
                mask_file=mask_file,
                json_file=json_file,
        ):
            messages.success(request, f"{'Custom template' if mode == 'template' else 'Image'} mask created for task {id}")
        else:
            messages.success(request, f"{'Custom template' if mode == 'template' else 'Image'} mask cleared for task {id}")

        # Only run inspection for image mask (not for template mask)
        if mode == 'image':
            task.celery_id = celery_tasks.task_inspect.delay(task.id).id
            task.state = 'inspect'
            task.save()
            messages.success(request, "Started image inspection for task " + str(id))

        return HttpResponseRedirect(reverse('tasks', kwargs={'id': task.id}))

    # GET: Load existing mask if present
    context = {
        'task': task,
        'mode': mode,
        'image_file': image_file,
    }

    areasname = os.path.join(basepath, json_file)
    if os.path.exists(areasname):
        data = json.loads(file_read(areasname))
        context['areas'] = data.get('areas')
        context['inverted'] = data.get('inverted', False)

    return TemplateResponse(request, 'task_mask.html', context=context)


@task_view_required
def task_preprocess(request, id=None):
    """
    Interactive preprocessing for images (destripe, crop, background removal with backup/restore).

    Args:
        id: Task ID
    """
    task = get_object_or_404(models.Task, id=id)
    basepath = task.path()

    if request.method == 'POST' and not task.can_edit(request.user):
        messages.error(request, f"Cannot modify task {id} belonging to {task.user.username}")
        return HttpResponseRedirect(reverse('tasks', kwargs={'id': task.id}))

    image_path = os.path.join(basepath, 'image.fits')
    orig_path = os.path.join(basepath, 'image.orig.fits')

    # Validate image exists
    if not os.path.exists(image_path):
        messages.error(request, "Image file not found for task " + str(id))
        return HttpResponseRedirect(reverse('tasks', kwargs={'id': task.id}))

    # Helper for backing up image before processing
    def _backup_image():
        if not os.path.exists(orig_path):
            shutil.copy2(image_path, orig_path)

    # Helper for actions after actual processing
    def _post_action():
        # Parameters guessed from the previous image should be guessed anew
        processing.forget_guessed_params(task.config)

        # Update the timestamp so that the image preview is instantly updated
        task.complete()
        task.save()

        # Trigger cleanup
        celery_tasks.run_task_steps(task, ['cleanup'])

    # Actual processing
    if request.method == 'POST':
        action = request.POST.get('action')

        if action in ['destripe_vertical', 'destripe_horizontal', 'remove_fringes']:
            # Create backup before first modification
            _backup_image()

            # Apply preprocessing
            processing.preprocess_image(
                image_path, task.config,
                destripe_vertical=(action == 'destripe_vertical'),
                destripe_horizontal=(action == 'destripe_horizontal'),
                remove_fringes=(action == 'remove_fringes'),
            )

            messages.success(request, "Removed lines from the image for task " + str(id))

            # Run necessary post-activity actions
            _post_action()

        elif action == 'crop_image':
            x1 = request.POST.get('crop_x1')
            y1 = request.POST.get('crop_y1')
            x2 = request.POST.get('crop_x2')
            y2 = request.POST.get('crop_y2')

            # Validate that at least some coordinates are provided
            if not any([x1, y1, x2, y2]):
                messages.error(request, "Please provide at least one crop coordinate")
                return HttpResponseRedirect(request.path_info)

            # Create backup before first modification
            _backup_image()

            # Apply cropping
            processing.crop_image(
                image_path, task.config,
                x1=x1, y1=y1, x2=x2, y2=y2
            )

            messages.success(request, "Cropped the image for task " + str(id))

            # Run necessary post-activity actions
            _post_action()

        elif action == 'remove_background':
            bg_size = request.POST.get('bg_size')
            bg_method = request.POST.get('bg_method', 'sep')
            bg_divide = request.POST.get('bg_divide') == 'on'

            # Validate background size
            if not bg_size:
                messages.error(request, "Please provide background size")
                return HttpResponseRedirect(request.path_info)

            try:
                bg_size = int(bg_size)
                if bg_size <= 0:
                    raise ValueError("Background size must be positive")
            except ValueError as e:
                messages.error(request, f"Invalid background size: {e}")
                return HttpResponseRedirect(request.path_info)

            # Create backup before first modification
            _backup_image()

            # Apply background removal
            processing.remove_background_image(
                image_path, task.config,
                bg_size=bg_size,
                bg_method=bg_method,
                divide=bg_divide
            )

            operation = "divided by" if bg_divide else "subtracted"
            messages.success(request, f"Background {operation} for task {id} using method '{bg_method}'")

            # Run necessary post-activity actions
            _post_action()

        elif action == 'reset':
            # Restore from backup
            if not os.path.exists(orig_path):
                messages.error(request, "No backup image available to restore for task " + str(id))
                return HttpResponseRedirect(request.path_info)

            shutil.copy2(orig_path, image_path)
            messages.success(request, "Reset image to original for task " + str(id))

            # Remove the backup to preserve space
            # FIXME: is it easier to just move the file above?..
            os.remove(orig_path)

            # Remove the fringe model, if any, as it no longer matches the image
            fringe_path = os.path.join(basepath, 'fringe_model.fits')
            if os.path.exists(fringe_path):
                os.remove(fringe_path)

            # Run necessary post-activity actions
            _post_action()

        # Redirect back to preprocessing page for multiple operations
        return HttpResponseRedirect(request.path_info)

    # GET: Display preprocessing interface
    context = {
        'task': task,
        'has_backup': os.path.exists(orig_path),
    }

    return TemplateResponse(request, 'task_preprocess.html', context=context)


@task_view_required
def task_candidates(request, id, filename='candidates.vot'):
    context = {}

    task = get_object_or_404(models.Task, id=id)
    path = task.path()

    context['task'] = task

    context['step'] = request.GET.get('step', 100)

    if os.path.exists(os.path.join(path, filename)):
        candidates = Table.read(os.path.join(path, filename))
        if candidates:
            candidates.sort('flux', reverse=True)
            context['candidates'] = candidates
            context['filename'] = filename

    return TemplateResponse(request, 'task_candidates.html', context=context)


# Map a running task state to the log file the corresponding step writes, so
# the state poller can live-refresh it. States without an entry (e.g. *_done)
# have no actively-growing log.
STATE_LOG_FILES = {
    'stacking': 'stacking.log',
    'inspect': 'inspect.log',
    'photometry': 'photometry.log',
    'transients_simple': 'transients_simple.log',
    'subtraction': 'subtraction.log',
}


def task_step_states(task):
    """How every processing step of the task stands, keyed by its state name.

    Used for the marks in the contents rail on the task page. A step the
    running chain has still got ahead of it is 'pending', the one it is on is
    'running', and the rest are judged by whether they left a log behind.
    Steps that never ran get no entry at all, and so no mark.
    """
    basepath = task.path()

    # Only a running chain has anything queued; what is left over from an
    # earlier one says nothing about what is going to happen now.
    queued = list(task.celery_steps or []) if task.celery_id else []

    # Where the chain stands, so that the steps still ahead of it are told
    # apart from the ones it has already been through. Right after submission
    # the state is just 'running' and nothing is found here, which leaves the
    # whole chain pending - as it indeed is.
    current = task.state
    for suffix in ['_done', '_failed']:
        if current.endswith(suffix):
            current = current[:-len(suffix)]

    position = queued.index(current) if current in queued else -1

    states = {}

    for step, log_file in STATE_LOG_FILES.items():
        if task.state == step:
            states[step] = 'running'
        elif task.state == step + '_failed':
            states[step] = 'failed'
        elif step in queued and queued.index(step) > position:
            states[step] = 'pending'
        elif os.path.exists(os.path.join(basepath, log_file)):
            states[step] = 'done'

    return states


def task_state(request, id):
    task = get_object_or_404(models.Task, id=id)

    if not task.can_view(request.user):
        return JsonResponse({'error': 'Permission denied'}, status=403)

    result = {'state': task.state, 'id': task.id, 'celery_id': task.celery_id}

    # While running, also return the freshly-rendered log of the active step so
    # the page can update it in place without a full reload.
    if task.celery_id:
        result['step_states'] = task_step_states(task)

        log_file = STATE_LOG_FILES.get(task.state)
        if log_file and os.path.exists(os.path.join(task.path(), log_file)):
            from .templatetags.tags import task_file_contents
            result['log_file'] = log_file
            result['log_html'] = task_file_contents(task, log_file, highlight=True)

    return JsonResponse(result)


def task_template_coverage(request, id):
    """AJAX endpoint reporting whether the task field is covered by the templates."""
    task = get_object_or_404(models.Task, id=id)

    if not task.can_view(request.user):
        return JsonResponse({'success': False, 'error': 'Permission denied'}, status=403)

    basepath = task.path()
    filename = os.path.join(basepath, 'image.fits')

    if not os.path.exists(filename):
        return JsonResponse({'success': False, 'error': 'No image'}, status=404)

    # The result depends on the field and the filter only, so it may be cached
    key = f"task_template_coverage:{task.id}:{task.config.get('filter')}:{os.path.getmtime(filename)}"
    result = cache.get(key)

    if result is None:
        try:
            header = fits.getheader(filename, -1)
            wcs = processing.get_wcs(filename, header=header, verbose=False)

            if wcs is None or not wcs.is_celestial:
                return JsonResponse({'success': False, 'error': 'No WCS'}, status=404)

            result = processing.get_all_template_coverage(
                wcs, (header['NAXIS2'], header['NAXIS1']),
                filter_name=task.config.get('filter')
            )
        except Exception as e:
            return JsonResponse({'success': False, 'error': str(e)}, status=500)

        cache.set(key, result, 24*3600)

    return JsonResponse({'success': True, 'coverage': result})


@require_POST
def task_update_title(request, id):
    """AJAX endpoint to update task title."""
    task = get_object_or_404(models.Task, id=id)

    # Permission check
    if not task.can_edit(request.user):
        return JsonResponse({'success': False, 'error': 'Permission denied'}, status=403)

    # Don't allow updates while task is running
    if task.celery_id is not None:
        return JsonResponse({'success': False, 'error': 'Task is running'}, status=400)

    title = request.POST.get('title', '').strip()[:250]  # Max 250 chars
    task.title = title
    task.save(update_fields=['title', 'modified'])

    return JsonResponse({'success': True, 'title': title})


@require_POST
def task_update_groups(request, id):
    """AJAX endpoint to update the groups a task is shared with."""
    task = get_object_or_404(models.Task, id=id)

    # Permission check
    if not task.can_edit(request.user):
        return JsonResponse({'success': False, 'error': 'Permission denied'}, status=403)

    # Don't allow updates while task is running
    if task.celery_id is not None:
        return JsonResponse({'success': False, 'error': 'Task is running'}, status=400)

    # Only the groups the user is allowed to manage may be toggled. Any group
    # the task is shared with but the user cannot see is preserved untouched.
    accessible = list(models.accessible_groups(request.user))
    selected_ids = set(request.POST.getlist('groups'))
    selected = [g for g in accessible if str(g.id) in selected_ids]
    preserved = [g for g in task.groups.all() if g not in accessible]
    task.groups.set(selected + preserved)

    groups = [{'id': g.id, 'name': g.name} for g in task.groups.order_by('name')]
    return JsonResponse({'success': True, 'groups': groups})
