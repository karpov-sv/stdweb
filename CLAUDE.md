# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

STDWeb (Simple Transient Detection for the Web) is a Django-based web application for astronomical image analysis and transient detection in FITS files. It provides photometry, astrometric calibration, template subtraction, and transient detection capabilities.

## Development Commands

```bash
# Start development server (requires 3 terminals)
python manage.py runserver                    # Terminal 1: Django web server
./run_celery.sh                               # Terminal 2: Celery worker with auto-reload
redis-server                                  # Terminal 3: Redis broker

# Alternative Celery start (manual)
python -m celery -A stdweb worker --loglevel=info

# Database operations
python manage.py migrate
python manage.py createsuperuser

# Command-line processing (standalone)
python process.py --inspect --photometry filename.fits
python process.py --simple-transients --subtract -c key=value filename.fits
python process.py --preset config.json filename.fits
```

## Architecture

**Django + Celery distributed task processing:**

```
Django Views → Task Model (DB) → Celery Queue (Redis) → Processing Pipeline → STDPipe Library
```

**Key modules:**
- `stdweb/processing/` - Modular image processing pipeline package
- `stdweb/celery_tasks.py` - Async task definitions with `TaskProcessContext`
- `stdweb/forms.py` - Multi-step form handling for task configuration
- `stdweb/views_tasks.py` - Task management interface
- `stdweb/views_celery.py` - Celery queue management and task termination
- `stdweb/api/` - REST API (see `REST_API.md` for documentation)
- `process.py` - Standalone CLI tool for batch processing

**Task workflow:**
1. User uploads FITS file and configures processing steps via forms
2. Task object created in database with JSON config
3. Celery executes chained tasks: inspect → photometry → transients → subtraction
4. Results saved to `tasks/{id}/` directory

**External dependencies:**
- STDPipe library (Python astronomy toolkit)
- Astrometry.Net (blind WCS solving)
- SExtractor, SCAMP, PSFEx, SWarp, HOTPANTS (astronomical binaries)

## Code Structure

### Django Application (`stdweb/`)

**Core modules:**
- `views.py`, `views_tasks.py`, `views_celery.py` - Request handlers
- `views_lightcurves.py` - Lightcurves combined from the photometry of several tasks
- `views_skyportal.py` - Photometry upload to SkyPortal
- `forms.py` - Multi-step form handling for task configuration
- `models.py` - Task and Preset database models
- `celery_tasks.py` - Async task definitions with `TaskProcessContext`
- `celery.py` - Celery app configuration

**Processing package (`stdweb/processing/`):**

| Module | Purpose |
|--------|---------|
| `constants.py` | Filter definitions (Johnson-Cousins, Sloan, Gaia), catalog specs, template sources |
| `utils.py` | File I/O, WCS handling, FITS header fixes, image preprocessing |
| `catalogs.py` | Vizier queries, blend filtering, magnitude column detection |
| `inspect.py` | Image inspection, cosmic ray removal, initial WCS refinement |
| `photometry.py` | Source extraction (SExtractor), photometric calibration, zero-point fitting |
| `transients.py` | Simple transient detection via catalog cross-matching |
| `subtraction.py` | Template acquisition, HOTPANTS image subtraction, candidate detection |
| `coverage.py` | Checking whether the image field is covered by the template surveys |
| `stacking.py` | Multi-image stacking and combination |
| `__init__.py` | Re-exports all public functions for backward compatibility |

### Processing Pipeline Flow

```
inspect_image()        → Loads FITS, fixes header, creates mask, refines WCS
       ↓
photometry_image()     → Runs SExtractor, calibrates photometry, measures targets
       ↓
transients_simple_image() → Cross-matches objects against Vizier catalogs (optional)
       ↓
subtract_image()       → Downloads template, runs HOTPANTS, detects candidates (optional)
```

### Supported Systems

**Photometric filters:** Johnson-Cousins (UBVRI), Sloan/Pan-STARRS (ugrizy), Gaia (G, BP, RP)

**Reference catalogs:** Gaia DR3 synphot, Pan-STARRS DR1, SkyMapper DR4, SDSS DR16, ATLAS-REFCAT2, Legacy Survey DR11, DES DR2

**Template sources:** Pan-STARRS DR2, Legacy Survey DR11, SkyMapper DR4, DES DR2, DECaPS DR2, ZTF DR7

## Configuration

Environment variables in `.env`:
- `DATA_PATH` - Directory for user-accessible data files
- `TASKS_PATH` - Directory for task working directories
- `STDPIPE_SOLVE_FIELD` - Path to Astrometry.Net solve-field binary
- `STDPIPE_SOLVE_FIELD_CONFIG` - Path to Astrometry.Net index config

## Key Patterns

- Task state tracked via Django model + Celery results backend (Redis)
- Processing functions accept `config` dict with settings, return updated config with results
- Reference catalogs cached via Redis for repeated queries
- Supports 10+ photometric catalogs (Gaia DR3, Pan-STARRS, SDSS, etc.)
- Template sources: Pan-STARRS, Legacy Survey, SkyMapper, DES, ZTF

## Celery Task Handling

**Chain tracking:** Tasks are executed as Celery chains. The `Task` model stores:
- `celery_id` - ID of the chain's first task
- `celery_chain_ids` - List of all subtask IDs in the chain (set by `run_task_steps()`)
- `celery_pid` - PID of the current Celery worker process (for killing external processes)

**Process group management:** Task functions use `TaskProcessContext` context manager which:
- Checks for cancellation before starting (via `celery_id` being cleared)
- Creates a process group (`os.setpgrp()`) so child processes can be killed together
- Stores PID in `task.celery_pid` for external process tracking
- Registers SIGTERM handler for graceful cleanup
- Clears PID from database on exit

**Adding new task types:** Follow this pattern:
```python
@shared_task(bind=True, acks_late=True, reject_on_worker_lost=True)
def task_example(self, id, finalize=True):
    with TaskProcessContext(self, id) as ctx:
        if ctx.cancelled:
            return
        task = ctx.task
        basepath = ctx.basepath
        # ... task logic ...
```

**Task termination:** Use `revoke_task_chain(task)` from `views_celery.py` to:
1. Revoke all tasks in the chain (not just the current one)
2. Kill the process group (terminates external binaries like HOTPANTS, SExtractor)
3. Mark task as cancelled

## REST API

The application provides a REST API for programmatic access. See `REST_API.md` for full documentation.

**Key modules:**
- `stdweb/api/views.py` - Function-based API views
- `stdweb/api/serializers.py` - DRF serializers for Task and Preset models
- `stdweb/api/urls.py` - API URL routing

**Main endpoints:**
- `GET/POST /api/tasks/` - List tasks or create new task
- `GET/PATCH/DELETE /api/tasks/{id}/` - Task details, update, delete
- `POST /api/tasks/{id}/process/` - Start processing steps
- `POST /api/tasks/{id}/cancel/` - Cancel running task
- `GET /api/tasks/{id}/files/` - List task files
- `GET /api/queue/` - List Celery queue status

**Authentication:** Token-based via `Authorization: Token <token>` header.

## Action Logging

User actions are logged to the `ActionLog` model for audit purposes.

**Logged actions:**
| Action | When Logged |
|--------|-------------|
| `task_create` | Task created via web UI or API |
| `task_delete` | Task deleted |
| `task_duplicate` | Task duplicated |
| `task_archive` | Task archived |
| `task_cleanup` | Task cleaned up |
| `processing_start` | Processing steps initiated |
| `processing_complete` | Processing finished successfully |
| `processing_failed` | Processing failed |
| `processing_cancel` | Processing cancelled |
| `task_skyportal_upload` | Photometry uploaded to SkyPortal via API |

**Key files:**
- `stdweb/models.py` - `ActionLog` model
- `stdweb/action_logging.py` - `log_action()` helper function
- `stdweb/admin.py` - `ActionLogAdmin` for viewing logs

**Usage:**
```python
from stdweb.action_logging import log_action

log_action('task_create', task=task, request=request,
           details={'original_name': task.original_name, 'access': 'web'})
```

**Admin interface:** View logs at `/admin/stdweb/actionlog/` with filtering by action, user, and date.

## Testing

**Test suite location:** `stdweb/api/tests/` (API and web interface), `stdweb/processing/tests/` (processing pipeline)

**Running tests:**
```bash
# Run all tests
pytest stdweb/api/tests/ stdweb/processing/tests/ -v

# Run all API tests
pytest stdweb/api/tests/ -v

# Run specific test file
pytest stdweb/api/tests/test_tasks.py -v

# Run with coverage
pytest stdweb/api/tests/ --cov=stdweb/api
```

**API test files (`stdweb/api/tests/`):**
| File | Coverage |
|------|----------|
| `test_tasks.py` | Task CRUD, duplication, file operations |
| `test_processing.py` | Processing endpoints, task lifecycle |
| `test_queue.py` | Celery queue status endpoints |
| `test_presets.py` | Preset listing and retrieval |
| `test_files.py` | Task file endpoints |
| `test_reference.py` | Reference data (filters, catalogs, templates) |
| `test_skyportal.py` | SkyPortal photometry upload (SkyPortal mocked) |
| `test_serializers.py` | API serializers |
| `test_permissions.py` | Permission helper functions |
| `test_task_access.py` | Who may view the task page, files and previews |
| `test_group_sharing.py` | Sharing tasks with groups in the web UI |
| `test_admin_groups.py` | Bulk group membership management in the admin |
| `test_task_list.py` | Task list page: filters, sorting, bulk actions; permissions for changing the tasks |
| `test_keyword_filter.py` | Filtering the task list by config keywords |
| `conftest.py` | Shared fixtures (authenticated client, sample tasks) |

**Processing test files (`stdweb/processing/tests/`):**
| File | Coverage |
|------|----------|
| `test_inspect.py` | Parameters guessed at inspection |
| `test_photometry.py` | Photometry diagnostics |
| `test_catalogs.py` | Catalogue blend merging and contamination filtering |
| `test_subtraction.py` | Subtraction diagnostics |
| `test_template_mixing.py` | Templates combined from two bracketing filters |
| `test_stacking.py` | Image stacking |

**Key fixtures:**
- `api_client` - DRF APIClient with token authentication
- `user` - Test user
- `sample_task` - Task with minimal config
- `task_with_files` - Task with actual FITS file
