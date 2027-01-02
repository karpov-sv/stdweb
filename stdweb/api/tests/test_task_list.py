"""
Tests for the task list page: filters, sorting, partial updates and bulk actions.
"""

import os
import pytest
from django.urls import reverse

from stdweb.models import Task


AJAX = {'HTTP_X_REQUESTED_WITH': 'XMLHttpRequest'}


@pytest.fixture
def cleanup_task(mocker):
    """Mock the cleanup so that nothing is sent to Celery."""
    mock = mocker.patch('stdweb.views_tasks.celery_tasks.task_cleanup')
    mock.delay.return_value.id = 'celery-id'
    return mock


@pytest.fixture
def tasks(user, temp_tasks_path):
    """Tasks a, B, c and d with different parameters."""
    configs = {
        'a.fits': {'filter': 'r', 'mag_limit': 20.5, 'time': '2024-01-01 00:00:00'},
        'B.fits': {'filter': 'g', 'mag_limit': 9.5, 'time': '2025-01-01 00:00:00'},
        'c.fits': {'filter': 'r', 'mag_limit': 18, 'time': None},
        'd.fits': {'mag_limit': 'bad'},
    }
    result = {}
    for name, config in configs.items():
        task = Task.objects.create(original_name=name, user=user, state='photometry_done', config=config)
        os.makedirs(task.path())
        result[name[0]] = task

    return result


def get_names(client, **params):
    resp = client.get(reverse('tasks'), params)
    assert resp.status_code == 200
    return ''.join(_.original_name[0] for _ in resp.context['tasks'])


@pytest.mark.django_db
class TestTaskList:
    @pytest.mark.parametrize('sort,names', [
        ('', 'dcBa'),
        ('created', 'aBcd'),
        ('name', 'aBcd'),
        ('-name', 'dcBa'),
        ('filter', 'Bcad'),
        # Missing and unusable values are always the last ones
        ('mag_limit', 'Bcad'),
        ('-mag_limit', 'acBd'),
        ('time', 'aBdc'),
        ('-time', 'Badc'),
        ('wrong', 'dcBa'),
    ])
    def test_sort(self, client, user, tasks, sort, names):
        client.force_login(user)
        assert get_names(client, sort=sort) == names

    def test_sort_has_no_duplicates(self, client, user, tasks, shared_group):
        other = type(shared_group).objects.create(name='collab2')
        user.groups.add(shared_group, other)
        tasks['a'].groups.add(shared_group, other)
        client.force_login(user)
        assert get_names(client, sort='mag_limit', query='fits') == 'Bcad'

    def test_filters(self, client, user, tasks):
        Task.objects.filter(pk=tasks['a'].pk).update(celery_id='id', state='photometry')
        Task.objects.filter(pk=tasks['B'].pk).update(state='photometry_failed')
        Task.objects.filter(pk=tasks['c'].pk).update(state='cancelled')
        client.force_login(user)
        assert get_names(client, filter='r') == 'ca'
        assert get_names(client, state='running') == 'a'
        assert get_names(client, state='failed') == 'cB'
        assert get_names(client, state='failed', filter='r') == 'c'
        # Invalid values are ignored without dropping the rest
        assert get_names(client, state='wrong', filter='g') == 'B'

    def test_shared_and_all(self, client, user, staff_user, tasks, other_user_task, shared_group):
        other_user_task.groups.add(shared_group)
        # Neither checkbox is available, and setting them anyway has no effect
        client.force_login(user)
        resp = client.get(reverse('tasks'), {'show_shared': 'on', 'show_all': 'on'})
        assert not {'show_shared', 'show_all'} & set(resp.context['form'].fields)
        assert other_user_task not in resp.context['tasks']

        # Only for the groups the user belongs to
        user.groups.add(shared_group)
        assert get_names(client) == 'dcBa'
        assert get_names(client, show_shared='on') == 'odcBa'
        assert get_names(client, show_all='on') == 'dcBa'
        assert len(client.get(reverse('tasks_matching'), {'show_shared': 'on'}).json()['tasks']) == 5

        client.force_login(staff_user)
        assert get_names(client) == ''
        assert get_names(client, show_all='on') == 'odcBa'

    def test_filter_by_step(self, client, user, tasks):
        for name in 'aB':
            open(os.path.join(tasks[name].path(), 'photometry.log'), 'w').close()
        Task.objects.filter(pk=tasks['B'].pk).update(state='photometry_failed')
        client.force_login(user)
        assert get_names(client, step='photometry') == 'a'
        assert get_names(client, step='subtraction') == ''

    def test_filter_choices(self, client, user, tasks):
        client.force_login(user)
        resp = client.get(reverse('tasks'), {'filter': 'z'})
        choices = [_ for _, label in resp.context['form'].fields['filter'].widget.choices]
        assert choices == ['', 'g', 'r', 'z']

    def test_invalid_query_does_not_reveal_others(self, client, user, tasks, other_user_task):
        client.force_login(user)
        assert other_user_task not in client.get(reverse('tasks'), {'query': 'x'*300}).context['tasks']

    def test_partial(self, client, user, tasks):
        client.force_login(user)
        full = client.get(reverse('tasks'))
        partial = client.get(reverse('tasks'), **AJAX)
        assert b'<html' in full.content and b'<html' not in partial.content
        assert f'data-task="{tasks["a"].id}"' in partial.content.decode()
        assert 'X-Requested-With' in partial['Vary']

    def test_login_required(self, client, db):
        assert client.get(reverse('tasks')).status_code == 302
        assert client.get(reverse('tasks'), **AJAX).status_code == 401
        assert client.get(reverse('tasks_matching')).status_code == 302

    def test_pages(self, client, user, tasks):
        for i in range(10):
            Task.objects.create(original_name=f'{i}.fits', user=user)
        client.force_login(user)
        assert client.get(reverse('tasks'), **AJAX).content.count(b'data-task=') == 10
        assert client.get(reverse('tasks'), {'page': 2}, **AJAX).content.count(b'data-task=') == 4
        assert client.get(reverse('tasks'), {'per_page': 25}, **AJAX).content.count(b'data-task=') == 14

    def test_matching(self, client, user, tasks, other_user_task):
        client.force_login(user)
        resp = client.get(reverse('tasks_matching'), {'filter': 'r'})
        assert resp.json()['tasks'] == [[tasks[_].id, _ + '.fits'] for _ in 'ca']
        assert len(client.get(reverse('tasks_matching')).json()['tasks']) == 4

    def test_steps_and_cutouts(self, client, user, tasks):
        os.makedirs(os.path.join(tasks['a'].path(), 'targets'))
        for name in ['inspect.log', 'photometry.log', 'target.cutout', 'targets/target_0000.cutout']:
            open(os.path.join(tasks['a'].path(), name), 'w').close()
        client.force_login(user)
        html = client.get(reverse('tasks'), {'query': 'a.fits'}, **AJAX).content.decode()
        assert 'title="Done">inspection<' in html and 'title="Done">photometry<' in html
        assert 'photometry_done' not in html
        # Just one direct cutout, and no subtracted one
        assert f'/tasks/{tasks["a"].id}/cutout/targets/target_0000.cutout?timestamp=' in html
        assert html.count('data-preview=') == 1

        open(os.path.join(tasks['a'].path(), 'sub_target.cutout'), 'w').close()
        os.unlink(os.path.join(tasks['a'].path(), 'targets/target_0000.cutout'))
        html = client.get(reverse('tasks'), {'query': 'a.fits'}, **AJAX).content.decode()
        assert '/cutout/target.cutout?' in html and '/cutout/sub_target.cutout?' in html


@pytest.mark.django_db
class TestBulkActions:
    def post(self, client, action, ids):
        return client.post(reverse('tasks_actions'), {'action': action, 'tasks': ids, 'referer': '/tasks/'})

    @pytest.mark.parametrize('action', ['archive', 'cleanup'])
    def test_own(self, client, user, task, cleanup_task, action):
        client.force_login(user)
        self.post(client, action, [task.id])
        task.refresh_from_db()
        cleanup_task.delay.assert_called_once_with(task.id)
        assert task.state == action
        assert bool(task.config) == (action == 'archive')

    @pytest.mark.parametrize('action', ['archive', 'cleanup', 'delete'])
    def test_others_denied(self, client, user, other_user_task, cleanup_task, action):
        client.force_login(user)
        self.post(client, action, [other_user_task.id])
        other_user_task.refresh_from_db()
        cleanup_task.delay.assert_not_called()
        assert other_user_task.state == 'uploaded'

    @pytest.mark.parametrize('action', ['archive', 'cleanup', 'delete'])
    def test_anonymous_denied(self, client, task, cleanup_task, action):
        assert '/login/' in self.post(client, action, [task.id]).url
        cleanup_task.delay.assert_not_called()
        assert Task.objects.filter(id=task.id).exists()

    def test_running_is_skipped(self, client, user, task, cleanup_task):
        Task.objects.filter(pk=task.pk).update(celery_id='other')
        client.force_login(user)
        self.post(client, 'cleanup', [task.id])
        cleanup_task.delay.assert_not_called()

    def test_missing_does_not_stop_the_rest(self, client, user, tasks):
        client.force_login(user)
        ids = f"{tasks['a'].id},999999,{tasks['B'].id},wrong"
        assert self.post(client, 'delete', ids).status_code == 302
        assert get_names(client) == 'dc'


@pytest.mark.django_db
class TestTaskPagePermissions:
    """Only those who may edit the task may change it in any way."""

    def test_config_not_changed(self, client, user, other_user_task):
        client.force_login(user)
        url = reverse('tasks', kwargs={'id': other_user_task.id})
        for action in ['inspect_image', 'update_config', 'duplicate_task']:
            client.post(url, {'form_type': 'inspect', 'action': action, 'gain': 42, 'raw_config': '{"gain": 42}'})
            other_user_task.refresh_from_db()
            assert other_user_task.config == {}

    def test_config_changed_by_owner(self, client, user, task, mocker):
        mocker.patch('stdweb.views_tasks.celery_tasks.run_task_steps')
        client.force_login(user)
        client.post(reverse('tasks', kwargs={'id': task.id}),
                    {'form_type': 'inspect', 'action': 'inspect_image', 'gain': 42})
        task.refresh_from_db()
        assert task.config['gain'] == 42

    def test_mask_and_preprocess_denied(self, client, user, other_user_task, mocker):
        inspect = mocker.patch('stdweb.views_tasks.celery_tasks.task_inspect')
        mask = mocker.patch('stdweb.views_tasks.handle_task_mask_creation')
        path = os.path.join(other_user_task.path(), 'image.fits')
        open(path, 'w').close()
        client.force_login(user)
        kwargs = {'id': other_user_task.id}
        client.post(reverse('task_mask', kwargs={**kwargs, 'mode': 'image'}), {'areas': '[]', 'width': 1, 'height': 1})
        client.post(reverse('task_preprocess', kwargs=kwargs), {'action': 'crop'})
        mask.assert_not_called()
        inspect.delay.assert_not_called()
        assert os.listdir(other_user_task.path()) == ['image.fits']
