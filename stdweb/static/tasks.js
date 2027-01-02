// Interactive task list: filtering, sorting and paging without reloading the page, live
// updates of running tasks, and bulk actions on the tasks selected on any of the pages

$(function(){
  const REFRESH_TIMEOUT = 3000;
  const TYPING_TIMEOUT = 300;
  const PREVIEW_TIMEOUT = 250;

  const form = $('#tasks-filter');
  const list = $('#tasks-list');
  const actions = $('#tasks-actions');

  let request = null;       // List request in progress
  let typing_timer = null;
  let refresh_timer = null;

  // --- Loading the list ---

  // Address corresponding to the current state of the form, starting from the first page
  function formUrl(){
    const params = new URLSearchParams();
    const per_page = form.find('[name="per_page"] option').first().val();

    for (const [name, value] of new FormData(form[0]))
      if (value.trim() && !(name == 'per_page' && value == per_page))
        params.set(name, value.trim());

    const sort = new URLSearchParams(location.search).get('sort');
    if (sort)
      params.set('sort', sort);

    const query = params.toString();
    return location.pathname + (query ? '?' + query : '');
  }

  function fetchList(url, onSuccess, onError){
    if (request)
      request.abort();

    const current = request = $.ajax({url: url});

    current.done(onSuccess).fail(function(xhr, status){
      if (status != 'abort' && onError)
        onError(xhr);
    }).always(function(){
      // It may already be superseded by the next one
      if (request === current){
        request = null;
        list.css('opacity', '');
        scheduleRefresh();
      }
    });
  }

  // Replace the list with the one for given address. `history` tells what to do with the
  // address of the page, and is either 'push', 'replace', or nothing
  function load(url, history){
    clearTimeout(typing_timer);
    clearTimeout(refresh_timer);

    if (history == 'push' && url != location.pathname + location.search)
      window.history.pushState(null, '', url);
    else if (history)
      window.history.replaceState(null, '', url);

    list.css('opacity', 0.5);

    fetchList(url, function(html){
      hidePreview();
      list.html(html);
      showSelection();
    }, function(xhr){
      showToast(xhr.status == 401 ? 'You are not logged in anymore, please reload the page'
                                  : 'Cannot load the list of tasks', 'danger');
    });
  }

  // Update the rows in place, without moving them or changing what is selected
  function refresh(){
    clearTimeout(refresh_timer);

    if (request || document.hidden)
      return;

    fetchList(location.pathname + location.search, function(html){
      hidePreview();
      $('<div>').html(html).find('[data-task]').each(function(){
        list.find('[data-task="' + this.dataset.task + '"]').replaceWith(this);
      });
      // Finished tasks may not match the filters anymore, and thus be absent from the reply
      const gone = list.find('[data-running]').filter(function(){
        return !html.includes('data-task="' + this.dataset.task + '"');
      });
      if (gone.length)
        list.html(html);
      showSelection();
    });
  }

  function scheduleRefresh(){
    clearTimeout(refresh_timer);

    if (!document.hidden && list.find('[data-running]').length)
      refresh_timer = setTimeout(refresh, REFRESH_TIMEOUT);
  }

  form.on('input', '[name="query"]', function(){
    clearTimeout(typing_timer);
    typing_timer = setTimeout(function(){ load(formUrl(), 'replace'); }, TYPING_TIMEOUT);
  });
  form.on('change', ':input:not([name="query"])', function(){ load(formUrl(), 'push'); });
  form.on('submit', function(ev){
    ev.preventDefault();
    load(formUrl(), 'push');
  });

  // Sorting and pages
  list.on('click', 'a.list-link, a.page-link', function(ev){
    if (ev.metaKey || ev.ctrlKey || ev.shiftKey)
      return;

    ev.preventDefault();
    load(this.pathname + this.search, 'push');
  });

  // Back and forward buttons - the form should correspond to the address
  function syncForm(){
    const params = new URLSearchParams(location.search);

    form.find(':input[name]').each(function(){
      if (this.type == 'checkbox')
        this.checked = params.has(this.name);
      else
        this.value = params.get(this.name) || (this.name == 'per_page' ? this.options[0].value : '');
    });
  }

  $(window).on('popstate', function(){
    // Also fired on following the links to the anchors
    syncForm();
    load(location.pathname + location.search);
  });

  // --- Selection ---

  // Names of selected tasks by their ids, including the ones not on this page of the list.
  // Kept in the browser until the tab is closed
  const STORAGE_KEY = 'tasks_selected_' + list.data('user');
  let selected = new Map();

  function readSelection(){
    try {
      selected = new Map(JSON.parse(sessionStorage.getItem(STORAGE_KEY) || '[]'));
    } catch(e) {
      selected = new Map();
    }
  }

  function setSelected(tasks, state){
    for (const [id, name] of tasks)
      if (state)
        selected.set(id, name);
      else
        selected.delete(id);

    try {
      sessionStorage.setItem(STORAGE_KEY, JSON.stringify([...selected]));
    } catch(e) {}

    showSelection();
  }

  const boxes = () => list.find('input[name="tasks"]');
  const boxTask = box => [Number(box.value), $(box).closest('[data-task]').attr('data-name')];

  function showSelection(){
    boxes().each(function(){ this.checked = selected.has(Number(this.value)); });

    const total = boxes().length;
    const here = boxes().filter(':checked').length;
    const elsewhere = selected.size - here;
    const shown = Number(list.find('#tasks-count').data('shown'));

    list.find('input[name="select_all"]')
        .prop('checked', here > 0 && here == total)
        .prop('indeterminate', here > 0 && here < total);

    $('#actions_menu').toggle(selected.size > 0);
    $('#selected-count').text(selected.size + ' selected' + (elsewhere ? ', ' + elsewhere + ' not on this page' : ''));
    $('#select-matching').toggle(shown > here).text('Select all ' + shown);
  }

  list.on('change', 'input[name="tasks"]', function(){
    setSelected([boxTask(this)], this.checked);
  });
  list.on('change', 'input[name="select_all"]', function(){
    setSelected(boxes().get().map(boxTask), this.checked);
  });

  $('#select-none').on('click', function(){ setSelected([...selected], false); });
  $('#select-matching').on('click', function(){
    $.getJSON(list.data('matching-url') + location.search)
     .done(function(json){ setSelected(json.tasks, true); })
     .fail(function(){ showToast('Cannot get the list of matching tasks', 'danger'); });
  });

  // Clicking anywhere in the row opens the task, except for selecting it or copying the text
  list.on('click', '[data-task]', function(ev){
    if ($(ev.target).closest('a, input').length || String(getSelection()))
      return;

    const url = $(this).find('a.task-link').attr('href');

    if ($(ev.target).closest('.task-tick').length)
      $(this).find('input[name="tasks"]').trigger('click');
    else if (ev.metaKey || ev.ctrlKey)
      window.open(url, '_blank');
    else
      location.href = url;
  });

  // --- Actions on selected tasks ---

  const CONFIRM = {
    archive: {verb: 'Archive', css: 'btn-info',
              text: 'All generated files will be deleted, and only the original images and configurations will be kept.'},
    cleanup: {verb: 'Clean up', css: 'btn-warning',
              text: 'All processing results and configurations will be deleted, and only the original images will be kept.'},
    delete: {verb: 'Delete', css: 'btn-danger',
             text: 'The tasks will be permanently deleted, along with all their files.'},
  };

  function submitAction(action){
    actions.find('[name="action"]').val(action);
    actions.find('[name="referer"]').val(location.pathname + location.search);
    actions.find('[name="tasks"]').val([...selected.keys()].join(','));

    // Changing the groups is harmless, and may be followed by something else
    if (action in CONFIRM)
      setSelected([...selected], false);

    actions[0].submit();
  }

  actions.on('click', '[data-action]', function(){
    const action = this.dataset.action;

    if (!(action in CONFIRM)){
      submitAction(action);
      return;
    }

    const {verb, css, text} = CONFIRM[action];
    const title = verb + ' ' + selected.size + ' task' + (selected.size == 1 ? '' : 's');
    const here = new Set(boxes().get().map(box => Number(box.value)));

    $('#confirm-title').text(title + '?');
    $('#confirm-text').text(text + ' This cannot be undone.');
    $('#confirm-tasks').empty().append([...selected].map(([id, name]) =>
      $('<li>').text(id + ': ' + name).append(
        here.has(id) ? '' : $('<span class="text-body-secondary">').text(' - not on this page'))));
    $('#confirm-action').attr('class', 'btn ' + css).text(title)
                        .off('click').on('click', function(){ submitAction(action); });

    bootstrap.Modal.getOrCreateInstance('#confirm-modal').show();
  });

  // --- Target cutout previews ---

  const preview = $('#cutout-preview');
  let preview_timer = null;

  function hidePreview(){
    clearTimeout(preview_timer);
    preview.hide();
  }

  list.on('mouseenter', '.task-cutout', function(){
    const link = this;

    hidePreview();
    preview_timer = setTimeout(function(){
      const image = new Image();

      image.onload = function(){
        // The pointer may have left while the image was loading
        if (!link.isConnected || !link.matches(':hover'))
          return;

        const box = link.getBoundingClientRect();
        preview.empty().css({left: 0, top: 0}).append($(image).addClass('rounded d-block')).show();

        const height = preview.outerHeight();
        const below = box.bottom + 8;
        preview.css({
          left: Math.max(8, Math.min(box.left, innerWidth - preview.outerWidth() - 16)),
          top: below + height < innerHeight ? below : Math.max(8, box.top - height - 8),
        });
      };
      image.src = link.dataset.preview;
    }, PREVIEW_TIMEOUT);
  });
  list.on('mouseleave', '.task-cutout', hidePreview);
  $(window).on('scroll', hidePreview);

  // --- Startup ---

  // Something may have changed while the tab was hidden
  document.addEventListener('visibilitychange', function(){
    if (document.hidden)
      clearTimeout(refresh_timer);
    else
      refresh();
  });

  // The page may be restored by the browser exactly as it was left
  $(window).on('pageshow', function(ev){
    if (ev.originalEvent.persisted){
      readSelection();
      showSelection();
      refresh();
    }
  });

  syncForm();
  readSelection();
  showSelection();
  scheduleRefresh();
});
