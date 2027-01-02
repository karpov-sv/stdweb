from django import forms

from django.contrib.auth.models import Group
from django.template.loader import render_to_string
from django.utils.safestring import mark_safe

from crispy_forms.helper import FormHelper
from crispy_forms.layout import Layout, Field, Fieldset, Div, Row, Column, Submit, HTML
from crispy_forms.bootstrap import InlineField, PrependedText, InlineRadios

# from django_select2 import forms as s2forms

import json

from .processing import supported_filters, supported_catalogs, supported_catalogs_transients, supported_templates
from .processing import get_photometry_method
from . import models


class MultipleChoiceFieldNoValidation(forms.MultipleChoiceField):
    def validate(self, value):
        pass


class CheckboxDropdown(forms.SelectMultiple):
    """Multi-select rendered as a compact Bootstrap dropdown of checkboxes."""

    def render(self, name, value, attrs=None, renderer=None):
        selected = {str(v) for v in (value or [])}
        options = [
            {'value': str(v), 'label': label, 'selected': str(v) in selected}
            for v, label in self.choices
        ]
        context = {
            'name': name,
            'options': options,
            'id': (attrs or {}).get('id') or ('id_' + name),
        }
        return mark_safe(render_to_string('widgets/checkbox_dropdown.html', context))


class UploadFileForm(forms.Form):
    file = forms.FileField(label="FITS file", required=False)
    local_file = forms.CharField(required=False, widget=forms.HiddenInput())
    local_filename = forms.CharField(required=False, label="FITS file", disabled=True) # Will not be sent
    local_files = MultipleChoiceFieldNoValidation(required=False, widget=forms.CheckboxSelectMultiple)
    preset = forms.ChoiceField(
        choices=[('','')],
        required=False, label="Configuration Preset"
    )
    target = forms.CharField(
        required=False, empty_value=None, label="Target name or coordinates",
        widget=forms.Textarea(attrs={'rows':1, 'placeholder': 'Name, coordinates, or x=... y=... pixel position, one per line'})
    )

    do_inspect = forms.BooleanField(initial=False, required=False, label="Inspection")
    do_photometry = forms.BooleanField(initial=False, required=False, label="Photometry")
    do_simple_transients = forms.BooleanField(initial=False, required=False, label="Simple transients detection")
    do_subtraction = forms.BooleanField(initial=False, required=False, label="Subtraction")

    title = forms.CharField(max_length=150, required=False, label="Optional title or comment")

    groups = forms.ModelMultipleChoiceField(
        queryset=Group.objects.none(), required=False, label="Share with groups",
        widget=CheckboxDropdown,
    )

    # FIXME: changes to these fields should be reflected in views.upload_file() !!!
    stack_method = forms.ChoiceField(
        choices=[
            ('sum', 'Sum'),
            ('clipped_mean', 'Sigma-clipped mean'),
            ('median', 'Median'),
        ],
        required=False, label="Stacking method"
    )
    stack_subtract_bg = forms.BooleanField(initial=True, required=False, label="Subtract background")
    stack_mask_cosmics = forms.BooleanField(initial=False, required=False, label="Mask cosmics")

    def __init__(self, *args, **kwargs):
        filename = kwargs.pop('filename', None)
        user = kwargs.pop('user', None)
        super().__init__(*args, **kwargs)

        # Scope sharing to groups the user may share with; drop the field
        # entirely when there are none, so nothing extra is shown.
        groups_qs = models.accessible_groups(user) if user is not None else Group.objects.none()
        if groups_qs.exists():
            self.fields['groups'].queryset = groups_qs
        else:
            del self.fields['groups']

        self.helper = FormHelper()
        self.helper.form_tag = False
        self.helper.form_action = 'upload'
        self.helper.field_template = 'crispy_field.html'

        if filename == '*':
            file_field = 'local_filename'
            self.fields['local_file'].initial = filename
            self.fields['local_filename'].initial = 'Please select one or more files above'
            submit = Submit('process_files', 'Process selected files', css_class='btn-primary')
        elif filename:
            file_field = 'local_filename'
            self.fields['local_file'].initial = filename
            self.fields['local_filename'].initial = filename
            submit = Submit('process', 'Process this file', css_class='btn-primary')
        else:
            file_field = 'file'
            self.fields['file'].required = True
            submit = Submit('upload', 'Upload', css_class='btn-primary')

        self.helper.layout = Layout(
            Row(
                Column(file_field, css_class="col-md"),
                'local_file',
                Column('preset', css_class="col-md-auto"),
                Column('groups', css_class="col-md-auto") if 'groups' in self.fields else None,
                Column(submit, css_class="col-md-auto mb-1"),
                Column(
                    Submit('stack_files', 'Stack and Process', css_class='btn-secondary'),
                    css_class="col-md-auto mb-1"
                ) if filename == '*' else None,
                css_class='align-items-end'
            ),
            Row(
                Column('title', css_class="col-md"),
                Column('target', css_class="col-md"),
                css_class='align-items-end'
            ),
            Row(
                Column('stack_method', css_class="col-md"),
                Column('stack_subtract_bg', css_class="col-md-auto mb-2"),
                Column('stack_mask_cosmics', css_class="col-md-auto mb-2"),
                css_class='align-items-end'
            ) if filename == '*' else None,
            Row(
                Column(HTML("Run automatically:"), css_class="col-md-auto mb-1"),
                Column('do_inspect', css_class="col-md-auto"),
                Column('do_photometry', css_class="col-md-auto"),
                Column('do_simple_transients', css_class="col-md-auto"),
                Column('do_subtraction', css_class="col-md-auto"),
                css_class='align-items-end justify-content-start'
            ),
        )

        # Populate presets
        self.fields['preset'].choices = [('','')] + [(_.id, _.name) for _ in models.Preset.objects.all()]


class TasksFilterForm(forms.Form):
    """Filters of the task list. Laid out manually in tasks.html"""
    query = forms.CharField(max_length=250, required=False, label="Filter Tasks", widget=forms.TextInput(attrs={
        'type': 'search', 'autocomplete': 'off',
        'placeholder': 'Search tasks by filenames or titles or usernames, or specify field center (and optionally radius) for positional search. Use key=value, key!=value, key<value, key>=value etc to filter by task config keywords.'}))
    state = forms.ChoiceField(required=False, choices=[
        ('', 'Any state'), ('running', 'Running'), ('failed', 'Failed or cancelled')])
    # Choices are the filters the tasks actually have, set in set_filters()
    filter = forms.CharField(required=False, widget=forms.Select())
    step = forms.ChoiceField(required=False, choices=[
        ('', 'Any processing'), ('inspect', 'Inspected'), ('photometry', 'With photometry'),
        ('transients_simple', 'With simple transients'), ('subtraction', 'With subtraction')])
    per_page = forms.ChoiceField(required=False, choices=[
        ('10', '10'), ('25', '25'), ('50', '50'), ('100', '100')])
    show_shared = forms.BooleanField(initial=False, required=False, label="Tasks shared with me")
    show_all = forms.BooleanField(initial=False, required=False, label="Tasks from all users")

    def __init__(self, *args, show_shared=True, show_all=True, **kwargs):
        super().__init__(*args, **kwargs)

        if not show_shared:
            del self.fields['show_shared']
        if not show_all:
            del self.fields['show_all']

        for field in self.fields.values():
            field.widget.attrs['class'] = (
                'form-check-input' if isinstance(field.widget, forms.CheckboxInput)
                else 'form-select' if isinstance(field.widget, forms.Select)
                else 'form-control')

    def set_filters(self, counts):
        """Set the choices for image filter from {name: number of tasks} dictionary"""
        # Requested filter should stay visible even if there are no tasks with it
        current = self.data.get('filter')
        if current and current not in counts:
            counts = {**counts, current: 0}

        self.fields['filter'].widget.choices = [('', 'Any filter')] + [
            (_, f"{_} ({counts[_]})") for _ in sorted(counts)]


class ActionLogFilterForm(forms.Form):
    query = forms.CharField(max_length=250, required=False, label="Filter Actions")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.helper = FormHelper()
        self.helper.form_method = 'GET'
        self.helper.form_action = 'action_log'
        self.helper.form_show_labels = False
        self.helper.layout = Layout(
            InlineField(
                PrependedText('query', 'Filter:', placeholder='Search actions by task ids, filenames, titles, usernames or action types'),
            ),
        )


class TasksActionsForm(forms.Form):
    tasks = MultipleChoiceFieldNoValidation(required=False, widget=forms.CheckboxSelectMultiple)
    referer = forms.CharField(widget=forms.HiddenInput())

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.helper = FormHelper()
        self.helper.form_tag = False
        self.helper.form_action = 'tasks_actions'
        self.helper.layout = Layout()


class PrettyJSONEncoder(json.JSONEncoder):
    def __init__(self, *args, indent, sort_keys, **kwargs):
        super().__init__(*args, indent=4, sort_keys=False, **kwargs)


class TaskInspectForm(forms.Form):
    form_type = forms.CharField(initial='inspect', widget=forms.HiddenInput())
    target = forms.CharField(required=False, empty_value=None, label="Target name or coordinates",
                             widget=forms.Textarea(attrs={'rows':1, 'placeholder': 'Name, coordinates, or x=... y=... pixel position, one per line'}))
    time = forms.CharField(max_length=30, required=False, empty_value=None, label="Time")
    gain = forms.FloatField(min_value=0, required=False, label="Gain, e/ADU")
    saturation = forms.FloatField(min_value=0, required=False, label="Saturation level, ADU")
    mask_cosmics = forms.BooleanField(initial=True, required=False, label="Mask cosmics")

    raw_config = forms.JSONField(initial=False, required=False, label="Raw config JSON", encoder=PrettyJSONEncoder)

    run_photometry = forms.BooleanField(initial=False, required=False, label="Photometry")
    run_subtraction = forms.BooleanField(initial=False, required=False, label="Subtraction")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.helper = FormHelper()
        self.helper.form_tag = False
        self.helper.disable_csrf = True
        self.helper.field_template = 'crispy_field.html'
        self.helper.layout = Layout(
            'form_type',
            Row(
                Column('target', css_class="col-md-5"),
                Column('time', css_class="col-md-3"),
                Column('gain', css_class="col-md-2"),
                Column('saturation', css_class="col-md-2"),
                css_class='align-items-end'
            ),
            Row(
                Column('mask_cosmics', css_class="col-md-auto"),
                Column(
                    Row(
                        Column(HTML('Also run:'), css_class="col-md-auto"),
                        Column('run_photometry', css_class="col-md-auto"),
                        Column('run_subtraction', css_class="col-md-auto"),
                        css_class='align-items-start justify-content-start'
                    ),
                    css_class="col-md-auto"
                ),
                css_class='align-items-end justify-content-between'
            ),
        )


class TaskPhotometryForm(forms.Form):
    form_type = forms.CharField(initial='photometry', widget=forms.HiddenInput())
    sn = forms.FloatField(min_value=0, required=False, label="S/N Ratio")
    initial_aper = forms.FloatField(min_value=0, required=False, label="Initial aperture, pixels")
    initial_r0 = forms.FloatField(min_value=0, required=False, label="Smoothing kernel, pixels")
    bg_size = forms.IntegerField(min_value=0, required=False, label="Background mesh size")
    minarea = forms.IntegerField(min_value=0, required=False, label="Minimal object area")
    rel_aper = forms.FloatField(min_value=0, required=False, label="Relative aperture, FWHM")
    rel_bg1 = forms.FloatField(min_value=0, required=False, label="Sky inner annulus, FWHM")
    rel_bg2 = forms.FloatField(min_value=0, required=False, label="Outer annulus, FWHM")
    fwhm_override = forms.FloatField(min_value=0, required=False, label="FWHM override, pixels")
    bg_estimator = forms.ChoiceField(choices=[('mode', 'Mode'),
                                               ('median', 'Median'),
                                               ('mean', 'Mean')],
                                      initial='mode', required=False, label="Local background")
    photometry_method = forms.ChoiceField(choices=[('aperture', 'Aperture'),
                                                   ('optimal', 'Optimal extraction'),
                                                   ('psf', 'PSF fitting')],
                                          initial='aperture', required=False, label="Photometry method")
    psf_degree = forms.IntegerField(min_value=0, max_value=4, required=False,
                                    label="PSF spatial order",
                                    widget=forms.NumberInput(attrs={'placeholder': 'auto'}))
    psf_fit_radius = forms.FloatField(min_value=0, required=False, label="PSF fit radius, FWHM")
    psf_group_radius = forms.FloatField(min_value=0, required=False, label="PSF grouping radius, FWHM")
    psf_max_stars = forms.IntegerField(min_value=10, required=False, label="Max PSF stars",
                                       widget=forms.NumberInput(attrs={'placeholder': 'auto'}))
    psf_size = forms.IntegerField(min_value=5, required=False, label="PSF stamp size, pixels",
                                  widget=forms.NumberInput(attrs={'placeholder': 'auto'}))
    psf_fit_neighbors = forms.BooleanField(required=False, label="Fit target neighbours")

    filter = forms.ChoiceField(choices=[('','')] + [(_,supported_filters[_]['name']) for _ in supported_filters.keys()],
                               required=False, label="Filter")
    cat_name = forms.ChoiceField(choices=[('','')] + [(_,supported_catalogs[_]['name']) for _ in supported_catalogs.keys()],
                                required=False, label="Reference catalog")
    cat_limit = forms.FloatField(required=False, label="Catalog limiting mag")

    spatial_order = forms.IntegerField(min_value=0, required=False, label="Zeropoint spatial order")
    use_color = forms.BooleanField(required=False, label="Use color term")
    sr_override = forms.FloatField(min_value=0, required=False, label="Matching radius, arcsec")

    prefilter_detections = forms.BooleanField(initial=True, required=False, label="Pre-filter detections")
    adaptive_detection = forms.BooleanField(initial=False, required=False, label="Adaptive detection")
    filter_blends = forms.BooleanField(initial=True, required=False, label="Filter catalogue blends")
    diagnose_color = forms.BooleanField(initial=False, required=False, label="Color term diagnostics")
    refine_wcs = forms.BooleanField(required=False, label="Refine astrometry")
    blind_match_wcs = forms.BooleanField(required=False, label="Blind match")
    inspect_bg = forms.BooleanField(required=False, label="Inspect background")
    inspect_profile = forms.BooleanField(required=False, label="Radial profile")
    centroid_targets = forms.BooleanField(required=False, label="Centroid targets")
    nonlin = forms.BooleanField(required=False, label="Non-linearity")

    blind_match_ps_lo = forms.FloatField(initial=0.2, min_value=0, required=False, label="Scale lower limit, arcsec/pix")
    blind_match_ps_up = forms.FloatField(initial=4.0, min_value=0, required=False, label="Scale upper limit, arcsec/pix")
    blind_match_center = forms.CharField(required=False, empty_value=None, label="Center position for blind match")
    blind_match_sr0 = forms.FloatField(initial=2, min_value=0, required=False, label="Radius, deg")

    run_subtraction = forms.BooleanField(initial=False, required=False, label="Subtraction")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # Older configs may only have boolean optimal_extraction option
        if not self.initial.get('photometry_method'):
            self.initial = dict(self.initial)
            self.initial['photometry_method'] = get_photometry_method(self.initial)

        self.helper = FormHelper()
        self.helper.form_tag = False
        self.helper.disable_csrf = True
        self.helper.field_template = 'crispy_field.html'
        self.helper.layout = Layout(
            'form_type',
            Row(
                Column('sn'),
                Column('initial_aper'),
                Column('initial_r0'),
                Column('bg_size'),
                Column('minarea'),
                css_class='align-items-end'
            ),
            Row(
                Column('rel_aper'),
                Column('rel_bg1'),
                Column('rel_bg2'),
                Column('bg_estimator'),
                Column('photometry_method'),
                Column('fwhm_override'),
                Column('sr_override'),
                css_class='align-items-end'
            ),
            Row(
                Column('psf_degree'),
                Column('psf_fit_radius'),
                Column('psf_group_radius'),
                Column('psf_max_stars'),
                Column('psf_size'),
                Column('psf_fit_neighbors', css_class="col-md-auto mb-2"),
                id='psf_params_row',
                css_class='align-items-end'
            ),
            Row(
                Column('filter'),
                Column('cat_name'),
                Column('cat_limit', css_class="col-md-2"),
                Column('spatial_order', css_class="col-md-2"),
                Column('use_color', css_class="col-md-2 mb-2"),
                css_class='align-items-end'
            ),
            Row(
                Column('blind_match_ps_lo', css_class="col-md-3"),
                Column('blind_match_ps_up', css_class="col-md-3"),
                Column('blind_match_center', css_class="col-md-4"),
                Column('blind_match_sr0', css_class="col-md-2"),
                id='blind_match_params_row',
                css_class='align-items-end'
            ),
            Row(
                Column('refine_wcs', css_class="col-md-auto"),
                Column('blind_match_wcs', css_class="col-md-auto"),
                Column('filter_blends', css_class="col-md-auto"),
                Column('prefilter_detections', css_class="col-md-auto"),
                Column('adaptive_detection', css_class="col-md-auto"),
                Column('centroid_targets', css_class="col-md-auto"),
                Column('nonlin', css_class="col-md-auto"),
                Column('diagnose_color', css_class="col-md-auto"),
                Column('inspect_bg', css_class="col-md-auto"),
                Column('inspect_profile', css_class="col-md-auto"),
                css_class='align-items-end'
            ),
            Row(
                Column(HTML('Also run:'), css_class="col-md-auto"),
                # Column('run_photometry', css_class="col-md-auto"),
                Column('run_subtraction', css_class="col-md-auto"),
                css_class='align-items-start justify-content-end'
            ),
        )


class TaskTransientsSimpleForm(forms.Form):
    form_type = forms.CharField(initial='transients_simple', widget=forms.HiddenInput())
    # simple_vizier = forms.MultipleChoiceField(
    #     initial=['ps1', 'skymapper'],
    #     choices=[(_,supported_catalogs_transients[_]['name']) for _ in supported_catalogs_transients.keys()],
    #     required=False,
    #     label="Vizier catalogues",
    #     widget=s2forms.Select2MultipleWidget,
    # )
    simple_skybot = forms.BooleanField(initial=True, required=False, label="Check SkyBoT")
    simple_others = forms.CharField(initial=None, empty_value=None, required=False, label="Task IDs to cross-check")
    simple_center = forms.CharField(required=False, empty_value=None, label="Center position to limit the search")
    simple_sr0 = forms.FloatField(initial=None, min_value=0, required=False, label="Radius, deg")
    simple_blends = forms.BooleanField(initial=True, required=False, label="Reject blends")
    simple_prefilter = forms.BooleanField(initial=True, required=False, label="Reject prefiltered")
    simple_saturated = forms.BooleanField(initial=True, required=False, label="Keep saturated")
    simple_color_term = forms.BooleanField(initial=True, required=False, label="Use color term")
    simple_mag_diff = forms.FloatField(initial=2, min_value=0, required=False, label="Minimal mag difference")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.helper = FormHelper()
        self.helper.form_tag = False
        self.helper.disable_csrf = True
        self.helper.field_template = 'crispy_field.html'
        self.helper.layout = Layout(
            'form_type',
            Row(
                Column('simple_center', css_class="col-md-4"),
                Column('simple_sr0', css_class="col-md-1"),
                Column('simple_mag_diff', css_class="col-md-2"),
                # Column('simple_vizier', css_class="col-md-4"),
                Column('simple_others', css_class="col-md-5"),
                css_class='align-items-end'
            ),
            Row(
                Column('simple_skybot', css_class="col-md-auto"),
                Column('simple_blends', css_class="col-md-auto"),
                Column('simple_prefilter', css_class="col-md-auto"),
                Column('simple_saturated', css_class="col-md-auto"),
                Column('simple_color_term', css_class="col-md-auto"),
            ),
        )


class TaskSubtractionForm(forms.Form):
    form_type = forms.CharField(initial='subtraction', widget=forms.HiddenInput())
    template = forms.ChoiceField(choices=[(_,supported_templates[_]['name']) for _ in supported_templates.keys()],
                                 required=False, label="Template")
    template_combine = forms.BooleanField(initial=True, required=False, label="Combine template bands")
    hotpants_extra = forms.JSONField(required=False, label="HOTPANTS extra params", widget=forms.TextInput)
    hotpants_check_stamps = forms.BooleanField(
        initial=True, required=False, label="Mask saturated template stars",
        widget=forms.CheckboxInput(attrs={'title': (
            "Re-run HOTPANTS with the stars biasing the kernel normalization (usually "
            "saturated in the template, e.g. Pan-STARRS) masked. These regions become "
            "invalid in the difference image."
        )})
    )
    sub_size = forms.IntegerField(min_value=0, required=False, label="Sub-image size")
    sub_overlap = forms.IntegerField(min_value=0, required=False, label="Sub-image overlap")
    sub_verbose = forms.BooleanField(required=False, label="Verbose")
    custom_template = forms.FileField(required=False, label="Custom template file")
    template_fwhm_override = forms.FloatField(min_value=0, required=False, label="Template FWHM override, image pixels")
    custom_template_gain = forms.FloatField(min_value=0, required=False, label="Custom template gain, e/ADU")
    custom_template_saturation = forms.FloatField(min_value=0, required=False, label="Saturation level, ADU")

    subtraction_mode = forms.ChoiceField(choices=[('target', 'Target photometry'), ('detection', 'Transient detection')],
                                         initial='detection', required=True, label="", widget=forms.RadioSelect)

    subtraction_method = forms.ChoiceField(choices=[('hotpants', 'HOTPANTS'), ('sfft', 'SFFT')],
                                         initial='hotpants', required=False, label="Method")

    sfft_kernel_poly_order = forms.IntegerField(min_value=0, max_value=4, initial=0, required=False, label="Kernel poly order")
    sfft_bg_poly_order = forms.IntegerField(min_value=0, max_value=4, initial=0, required=False, label="Background poly order")
    sfft_flux_poly_order = forms.IntegerField(min_value=0, max_value=4, initial=0, required=False, label="Flux poly order")

    filter_vizier = forms.BooleanField(initial=False, required=False, label="Filter Vizier catalogues")
    filter_skybot = forms.BooleanField(initial=False, required=False, label="Filter SkyBoT")
    filter_prefilter = forms.BooleanField(initial=True, required=False, label="Pre-filtering")
    filter_adjust = forms.BooleanField(initial=True, required=False, label="Sub-pixel adjustment")
    filter_center = forms.CharField(required=False, empty_value=None, label="Center position to limit the search")
    filter_sr0 = forms.FloatField(initial=1, min_value=0, required=False, label="Radius, deg")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.helper = FormHelper()
        self.helper.form_tag = False
        self.helper.disable_csrf = True
        self.helper.field_template = 'crispy_field.html'
        self.helper.layout = Layout(
            'form_type',
            Row(
                Column('template', css_class="col-md-auto"),
                # Column('file'),
                Column('sub_size', css_class="col-md"),
                Column('sub_overlap', css_class="col-md"),
                Column('subtraction_method', css_class="col-md"),
                Column('template_fwhm_override', css_class="col-md"),
                Column('hotpants_extra', id='hotpants_extra_col'),
                Column('sfft_kernel_poly_order', css_class="col-md", id='sfft_kernel_poly_col'),
                Column('sfft_bg_poly_order', css_class="col-md", id='sfft_bg_poly_col'),
                Column('sfft_flux_poly_order', css_class="col-md", id='sfft_flux_poly_col'),
                css_class='align-items-end'
            ),
            Row(
                Column('custom_template'),
                Column('custom_template_gain', css_class="col-md-2"),
                Column('custom_template_saturation', css_class="col-md-2"),
                Column(
                    Submit('action_custom_mask', 'Make template mask', css_class='btn-secondary mb-1'),
                    css_class="col-md-auto"
                ),
                css_class='align-items-end',
                id='custom_row',
            ),
            Row(
                Column('filter_center', css_class="col-md-4"),
                Column('filter_sr0', css_class="col-md-1"),
                Column('filter_vizier', css_class="col-md-auto mb-2"),
                Column('filter_skybot', css_class="col-md-auto mb-2"),
                Column('filter_prefilter', css_class="col-md-auto mb-2"),
                Column('filter_adjust', css_class="col-md-auto mb-2"),
                css_class='align-items-end',
                id='transients_row',
            ),
            Row(
                Column(InlineRadios('subtraction_mode', template='crispy_radioselect_inline.html'), css_class='form-group col-md-auto'),
                Column('template_combine', css_class="col-md-auto"),
                Column('hotpants_check_stamps', css_class="col-md-auto", id='hotpants_check_col'),
                Div(css_class="col-md"),
                Column('sub_verbose', css_class="col-md-1"),
                css_class='align-items-center'
            ),
        )


class SkyPortalUploadForm(forms.Form):
    ids = forms.CharField(
        max_length=150, required=False, label="Task IDs to upload",
        widget=forms.TextInput(attrs={'placeholder': 'Comma or whitespace separated list of task IDs to upload'})
    )
    types = forms.ChoiceField(choices=[
        ('best', 'Best'), ('direct', 'Direct'), ('subtracted', 'Template-subtracted'),
    ],  initial='best', required=False, label="Photometry type")
    instrument = forms.ChoiceField(choices=[], initial=None, required=False, label="Instrument")
    limit_only = forms.BooleanField(initial=False, required=False, label="Upload upper limit only")
    all_groups = forms.BooleanField(initial=False, required=False, label="Search sources in all groups, not only GRANDMA")

    def __init__(self, *args, **kwargs):
        instruments = kwargs.pop('instruments')
        super().__init__(*args, **kwargs)
        self.helper = FormHelper()
        self.helper.form_tag = False
        self.helper.disable_csrf = True
        self.helper.field_template = 'crispy_field.html'
        self.helper.layout = Layout(
            Row(
                Column(
                    'ids',
                    css_class="col-md"
                ),
                Column(
                    'types',
                    css_class="col-md-auto"
                ),
                Column(
                    'instrument',
                    css_class="col-md-auto"
                ),
                Column(
                    Submit('preview', 'Preview', css_class='btn-primary mb-1'),
                    css_class="col-md-auto"
                ),
                css_class='align-items-end',
            ),
            Row(
                Column('limit_only', css_class="col-md-auto"),
                Column('all_groups', css_class="col-md"),
                css_class='align-items-end',
            ),
        )

        if instruments is not None:
            self.fields['instrument'].choices = instruments


class LightcurveSearchForm(forms.Form):
    coordinates = forms.CharField(
        max_length=200,
        required=True,
        label="Sky Position",
        widget=forms.TextInput(attrs={'placeholder': 'Object name or coordinates'}),
    )
    extra = forms.CharField(
        max_length=200,
        required=False,
        label="Additional criteria",
        widget=forms.TextInput(attrs={'placeholder': 'Filter by filename or title or username or group'}),
    )
    radius = forms.FloatField(min_value=0, initial=5, required=True, label="Search radius, arcsec")
    show_images = forms.BooleanField(initial=True, required=False, label="Show images")
    targets_only = forms.BooleanField(initial=True, required=False, label="Target photometry only")
    show_all = forms.BooleanField(initial=True, required=False, label="Tasks from all users")

    def __init__(self, *args, show_all=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.helper = FormHelper()
        self.helper.form_method = 'GET'
        self.helper.form_action = 'lightcurves'
        self.helper.field_template = 'crispy_field.html'
        self.helper.layout = Layout(
            Row(
                Column('coordinates', css_class="col-md"),
                Column('extra', css_class="col-md-4"),
                Column('radius', css_class="col-md-2"),
                Column(Submit('search', 'Search', css_class='btn-primary mb-1'), css_class="col-md-auto"),
                css_class='align-items-end',
            ),
            Row(
                Column('show_images', css_class="col-md-auto"),
                Column('targets_only', css_class="col-md-auto"),
                Column('show_all', css_class="col-md-auto") if show_all else None,
                css_class='align-items-end',
            )
        )
