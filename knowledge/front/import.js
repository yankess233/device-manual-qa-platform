(function () {
  'use strict';

  // ---------- API Key（可选）----------
  var API_KEY = new URLSearchParams(location.search).get('key')
    || localStorage.getItem('kb_api_key') || '';
  if (API_KEY) localStorage.setItem('kb_api_key', API_KEY);
  function authHeaders(extra) {
    return Object.assign({}, extra || {}, API_KEY ? { 'X-API-Key': API_KEY } : {});
  }
  function withKey(url) {
    if (!API_KEY) return url;
    return url + (url.indexOf('?') >= 0 ? '&' : '?') + 'key=' + encodeURIComponent(API_KEY);
  }

  var API_BASE = (location.protocol === 'http:' || location.protocol === 'https:')
    ? location.protocol + '//' + location.host
    : 'http://127.0.0.1:8000';

  var dropZone = document.getElementById('dropZone');
  var fileInput = document.getElementById('fileInput');
  var fileList = document.getElementById('fileList');
  var emptyState = document.getElementById('emptyState');
  var chatLinks = document.querySelectorAll('[data-nav-chat]');

  try {
    if (location.protocol === 'http:' || location.protocol === 'https:') {
      var u = new URL(location.href);
      if (u.port === '8000') u.port = '8001';
      u.pathname = '/chat'; u.search = ''; u.hash = '';
      var chatUrl = u.toString();
      chatLinks.forEach(function (link) { link.href = chatUrl; });
    }
  } catch (_) {}

  function escapeHtml(str) {
    return String(str)
      .replaceAll('&', '&amp;')
      .replaceAll('<', '&lt;')
      .replaceAll('>', '&gt;')
      .replaceAll('"', '&quot;')
      .replaceAll("'", '&#039;');
  }

  function openFilePicker() {
    fileInput.click();
  }
  dropZone.addEventListener('click', openFilePicker);
  dropZone.addEventListener('keydown', function (e) {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      openFilePicker();
    }
  });
  dropZone.addEventListener('dragover', function (e) {
    e.preventDefault();
    dropZone.classList.add('dragover');
  });
  dropZone.addEventListener('dragleave', function (e) {
    e.preventDefault();
    dropZone.classList.remove('dragover');
  });
  dropZone.addEventListener('drop', function (e) {
    e.preventDefault();
    dropZone.classList.remove('dragover');
    handleFiles(e.dataTransfer.files);
  });
  fileInput.addEventListener('change', function (e) {
    handleFiles(e.target.files);
    fileInput.value = '';
  });

  function handleFiles(files) {
    Array.from(files).forEach(function (file) { uploadFile(file); });
  }

  function updateProgressUI(wrapper, percentage) {
    var bar = wrapper.querySelector('.progress-bar');
    var text = wrapper.querySelector('.progress-text');
    var safePercentage = Math.min(Math.max(percentage, 0), 100);
    bar.style.width = safePercentage + '%';
    text.textContent = Math.round(safePercentage) + '%';
    if (safePercentage >= 100) {
      bar.style.background = 'linear-gradient(90deg, #2f8f6b, #63b992)';
    } else if (safePercentage < 10) {
      bar.style.background = 'linear-gradient(90deg, #d99a2b, #e8b95c)';
    } else {
      bar.style.background = 'linear-gradient(90deg, #e4572e, #f09a6f)';
    }
  }

  function formatDuration(seconds) {
    if (seconds < 60) return seconds.toFixed(1) + 's';
    var mins = Math.floor(seconds / 60);
    var secs = (seconds % 60).toFixed(0);
    return mins + 'm' + secs + 's';
  }

  function uploadFile(file) {
    var isPDF = file.name.toLowerCase().endsWith('.pdf');
    var totalNodes = isPDF ? 8 : 7;
    var id = 'file-' + Math.random().toString(36).slice(2, 10);
    var safeName = escapeHtml(file.name);
    var sizeKb = (file.size / 1024).toFixed(2);
    var typeLabel = isPDF ? 'PDF' : 'MD';

    var html = '<div class="file-item" id="' + id + '">' +
      '<div class="file-info">' +
        '<div class="file-header">' +
          '<div>' +
            '<div class="file-meta"><span class="file-type">' + typeLabel + '</span><span class="file-size">' + sizeKb + ' KB</span></div>' +
            '<div class="file-name" style="margin-top:6px;">' + safeName + '</div>' +
          '</div>' +
          '<div class="status-badge status-uploading">上传中...</div>' +
        '</div>' +
        '<div class="progress-wrapper">' +
          '<div class="progress-bar-container"><div class="progress-bar"></div></div>' +
          '<div class="progress-text">0%</div>' +
        '</div>' +
        '<details class="log-details" open>' +
          '<summary>准备上传...</summary>' +
          '<ul class="log-list"></ul>' +
        '</details>' +
      '</div>' +
    '</div>';
    if (emptyState) emptyState.style.display = 'none';
    fileList.insertAdjacentHTML('afterbegin', html);

    var itemEl = document.getElementById(id);
    var statusBadge = itemEl.querySelector('.status-badge');
    var progressWrapper = itemEl.querySelector('.progress-wrapper');
    var logListEl = itemEl.querySelector('.log-list');
    var formData = new FormData();
    formData.append('file', file);

    progressWrapper.style.display = 'block';
    var uploadPercentage = (1 / totalNodes) * 100;
    updateProgressUI(progressWrapper, Math.min(uploadPercentage, 10));

    var initialLog = document.createElement('li');
    initialLog.textContent = '开始上传文件...';
    initialLog.className = 'log-running';
    logListEl.appendChild(initialLog);

    fetch(API_BASE + '/upload', {
      method: 'POST',
      headers: authHeaders(),
      body: formData
    }).then(function (response) {
      if (response.status === 401) throw new Error('需要 API Key：请在地址后加 ?key=你的Key');
      if (!response.ok) throw new Error('Upload failed');
      return response.json();
    }).then(function (result) {
      updateProgressUI(progressWrapper, uploadPercentage);
      statusBadge.textContent = '处理中';
      statusBadge.className = 'status-badge status-processing';
      pollStatus(result.task_id, itemEl, totalNodes);
    }).catch(function (error) {
      console.error(error);
      statusBadge.textContent = '上传失败';
      statusBadge.className = 'status-badge status-error';
      updateProgressUI(progressWrapper, 0);
      var errLog = document.createElement('li');
      errLog.textContent = '❌ 网络请求失败或服务器异常';
      errLog.style.color = '#d24a3a';
      logListEl.appendChild(errLog);
    });
  }

  function normalizeLogText(text) {
    if (typeof text !== 'string') return String(text);
    return text;
  }

  function renderLogsAndCalculateProgress(itemEl, doneList, runningList, totalNodes, durations) {
    var logSummary = itemEl.querySelector('.log-details summary');
    var logListEl = itemEl.querySelector('.log-list');
    var done = Array.isArray(doneList) ? doneList : [];
    var running = Array.isArray(runningList) ? runningList : [];
    var durationMap = durations || {};
    var currentPercentage = (done.length / totalNodes) * 100;
    if (running.length > 0) currentPercentage += (0.5 / totalNodes) * 100;
    if (currentPercentage >= 100) currentPercentage = 95;

    var totalDuration = 0;
    for (var key in durationMap) {
      if (Object.prototype.hasOwnProperty.call(durationMap, key)) totalDuration += durationMap[key];
    }
    var totalDurationText = totalDuration > 0 ? ' | 总耗时: ' + formatDuration(totalDuration) : '';
    logSummary.textContent = '📋 运行日志 (已完成: ' + done.length + ', 进行中: ' + running.length + ', 共 ' + totalNodes + ' 步' + totalDurationText + ')';

    logListEl.innerHTML = '';
    done.forEach(function (item) {
      if (item === 'upload_file') return;
      var li = document.createElement('li');
      var nameSpan = document.createElement('span');
      nameSpan.textContent = normalizeLogText(item) + ' 节点执行完成';
      li.appendChild(nameSpan);
      if (durationMap[item] !== undefined) {
        var durationSpan = document.createElement('span');
        durationSpan.className = 'log-duration';
        durationSpan.textContent = formatDuration(durationMap[item]);
        li.appendChild(durationSpan);
      }
      li.className = 'log-done';
      logListEl.appendChild(li);
    });
    running.forEach(function (item) {
      var li = document.createElement('li');
      li.textContent = '正在处理 ' + normalizeLogText(item) + ' 节点...';
      li.className = 'log-running';
      logListEl.appendChild(li);
    });
    logListEl.scrollTop = logListEl.scrollHeight;
    return currentPercentage;
  }

  function pollStatus(taskId, itemEl, totalNodes) {
    var statusBadge = itemEl.querySelector('.status-badge');
    var progressWrapper = itemEl.querySelector('.progress-wrapper');
    var logDetails = itemEl.querySelector('.log-details');
    var stopped = false;

    var interval = setInterval(function () {
      if (stopped) return;
      fetch(withKey(API_BASE + '/status/' + taskId), { headers: authHeaders() })
        .then(function (res) {
          if (!res.ok) throw new Error('Status request failed');
          return res.json();
        })
        .then(function (data) {
          if (stopped) return;
          var calculatedPercentage = renderLogsAndCalculateProgress(
            itemEl, data.done_list, data.running_list, totalNodes, data.durations
          );
          if (data.status === 'completed') {
            stopped = true;
            clearInterval(interval);
            statusBadge.textContent = '已完成';
            statusBadge.className = 'status-badge status-completed';
            updateProgressUI(progressWrapper, 100);
            setTimeout(function () { logDetails.open = false; }, 1000);
          } else if (data.status === 'failed') {
            stopped = true;
            clearInterval(interval);
            statusBadge.textContent = '失败';
            statusBadge.className = 'status-badge status-error';
            var logListEl = itemEl.querySelector('.log-list');
            var errLog = document.createElement('li');
            errLog.textContent = '❌ 工作流执行失败中止';
            errLog.style.color = '#d24a3a';
            logListEl.appendChild(errLog);
          } else if (data.status === 'processing') {
            updateProgressUI(progressWrapper, calculatedPercentage);
          }
        })
        .catch(function (e) {
          console.error('Polling error', e);
        });
    }, 1500);
  }
})();
