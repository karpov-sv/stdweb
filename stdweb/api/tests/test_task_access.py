"""
Tests for who may view the task and its files through the web interface.
"""

import os
import numpy as np
import pytest
from astropy.io import fits
from django.core.cache import cache
from django.urls import reverse


PAGES = [
    ('tasks', {}),
    ('task_files', {}),
    ('task_files', {'path': 'x.log'}),
    ('task_view', {'path': 'x.log'}),
    ('task_download', {'path': 'x.log'}),
    ('task_preview', {'path': 'image.fits'}),
    ('task_cutout', {'path': 'x.cutout'}),
    ('task_mask', {'mode': 'image'}),
    ('task_preprocess', {}),
    ('task_candidates', {}),
    ('task_candidates_simple', {}),
]


@pytest.fixture
def local_cache(settings):
    """Keep cached pages in memory, separately from the actual ones."""
    settings.CACHES = {'default': {'BACKEND': 'django.core.cache.backends.locmem.LocMemCache'}}
    cache.clear()
    yield
    cache.clear()


@pytest.fixture
def full_task(task, local_cache):
    fits.writeto(os.path.join(task.path(), 'image.fits'), np.random.normal(0, 1, (32, 32)))
    with open(os.path.join(task.path(), 'x.log'), 'w') as f:
        f.write('secret')

    return task


def get(client, task, name, kwargs):
    return client.get(reverse(name, kwargs={'id': task.id, **kwargs}))


@pytest.mark.django_db
class TestTaskAccess:
    @pytest.mark.parametrize('name,kwargs', PAGES)
    def test_denied(self, client, other_user, full_task, name, kwargs):
        resp = get(client, full_task, name, kwargs)
        assert resp.status_code == 302 and '/login/' in resp.url

        client.force_login(other_user)
        assert get(client, full_task, name, kwargs).status_code == 403

    @pytest.mark.parametrize('name,kwargs', [_ for _ in PAGES if 'x.cutout' not in _[1].values()])
    def test_allowed(self, client, user, staff_user, user_with_view_all, group_member, shared_group,
                     full_task, name, kwargs):
        full_task.groups.add(shared_group)
        for who in [user, staff_user, user_with_view_all, group_member]:
            client.force_login(who)
            assert get(client, full_task, name, kwargs).status_code == 200

    def test_cached_preview_is_not_shared(self, client, user, other_user, full_task):
        args = ('task_preview', {'path': 'image.fits'})
        client.force_login(user)
        resp = get(client, full_task, *args)
        assert resp.status_code == 200
        assert 'private' in resp['Cache-Control']

        # Make sure it is really cached, so that the check is not passed for a wrong reason
        os.unlink(os.path.join(full_task.path(), 'image.fits'))
        assert get(client, full_task, *args).content == resp.content

        client.force_login(other_user)
        assert get(client, full_task, *args).status_code == 403
        client.logout()
        assert get(client, full_task, *args).status_code == 302

    def test_state(self, client, user, other_user, full_task):
        assert get(client, full_task, 'task_state', {}).status_code == 403
        client.force_login(other_user)
        assert get(client, full_task, 'task_state', {}).status_code == 403
        client.force_login(user)
        assert get(client, full_task, 'task_state', {}).json()['state'] == 'uploaded'

    def test_missing_file(self, client, user, full_task):
        client.force_login(user)
        assert get(client, full_task, 'task_download', {'path': 'none.txt'}).status_code == 404

    def test_others_may_not_duplicate(self, client, other_user, full_task):
        client.force_login(other_user)
        resp = client.post(reverse('tasks', kwargs={'id': full_task.id}),
                           {'form_type': 'inspect', 'action': 'duplicate_task'})
        assert resp.status_code == 403
        assert type(full_task).objects.count() == 1
