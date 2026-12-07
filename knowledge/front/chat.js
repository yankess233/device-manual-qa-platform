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

  // 默认同源；单独以 file:// 打开时退回本机 8001
  var API_BASE = (location.protocol === 'http:' || location.protocol === 'https:')
    ? location.protocol + '//' + location.host
    : 'http://127.0.0.1:8001';

  var chatEl = document.getElementById('chat');
  var inputEl = document.getElementById('input');
  var sendBtn = document.getElementById('send');
  var btnClear = document.getElementById('btnClear');
  var streamToggle = document.getElementById('streamToggle');
  var sessionLabel = document.getElementById('sessionLabel');
  var navImport = document.getElementById('navImport');

  try {
    if (location.protocol === 'http:' || location.protocol === 'https:') {
      var u = new URL(location.href);
      if (u.port === '8001') u.port = '8000';
      u.pathname = '/import'; u.search = ''; u.hash = '';
      navImport.href = u.toString();
    }
  } catch (_) {}

  var sessionId = localStorage.getItem('kb_session_id');
  if (!sessionId) {
    sessionId = 'sess-' + Math.random().toString(36).slice(2) + Date.now().toString(36);
    localStorage.setItem('kb_session_id', sessionId);
  }
  if (sessionLabel) {
    sessionLabel.textContent = sessionId.length > 18
      ? sessionId.slice(0, 8) + '…' + sessionId.slice(-6)
      : sessionId;
  }

  function scrollToBottom() {
    chatEl.scrollTop = chatEl.scrollHeight;
  }
  function nowTime() {
    return new Date().toLocaleTimeString('zh-CN', { hour: '2-digit', minute: '2-digit' });
  }
  function formatTime(ts) {
    if (!ts) return nowTime();
    var d = new Date(Number(ts) * 1000);
    if (Number.isNaN(d.getTime())) return nowTime();
    return d.toLocaleTimeString('zh-CN', { hour: '2-digit', minute: '2-digit' });
  }
  function escapeHtml(str) {
    return String(str)
      .replaceAll('&', '&amp;')
      .replaceAll('<', '&lt;')
      .replaceAll('>', '&gt;')
      .replaceAll('"', '&quot;')
      .replaceAll("'", '&#039;');
  }

  function isImageUrl(url) {
    try {
      var u = new URL(url);
      return /\.(png|jpe?g|gif|webp|bmp|svg)$/i.test(u.pathname);
    } catch (e) {
      return /\.(png|jpe?g|gif|webp|bmp|svg)(\?|#|$)/i.test(url || '');
    }
  }
  function normalizeUrl(rawUrl) {
    var s = String(rawUrl || '').trim();
    if (!s) return '';
    return s.replace(/\s/g, '%20');
  }
  function dedupeKeepOrder(arr) {
    var seen = new Set();
    var out = [];
    for (var i = 0; i < (Array.isArray(arr) ? arr.length : 0); i++) {
      var v = String(arr[i] || '');
      if (!v || seen.has(v)) continue;
      seen.add(v);
      out.push(v);
    }
    return out;
  }
  function extractUrlsLoose(text) {
    var s = String(text || '');
    var matches = s.match(/(https?:\/\/[^\s]+)/g) || [];
    var tail = /[)\]}>，。；;、]+$/g;
    var head = /^[<(\[{"']+/g;
    var urls = [];
    for (var i = 0; i < matches.length; i++) {
      var u = matches[i].replace(tail, '').replace(head, '');
      if (u) urls.push(u);
    }
    return dedupeKeepOrder(urls);
  }
  function findLastImageMarkerIndex(raw) {
    var s = String(raw || '');
    var re = /【\s*图片\s*】|\[\s*图片\s*\]/g;
    var m;
    var lastIdx = -1;
    var lastLen = 0;
    while ((m = re.exec(s)) !== null) {
      lastIdx = m.index;
      lastLen = m[0].length;
    }
    return { idx: lastIdx, len: lastLen };
  }
  function parseAnswerAndImages(text) {
    var raw = String(text || '');
    var marker = findLastImageMarkerIndex(raw);
    if (marker.idx === -1) return { text: raw, images: [] };
    var before = raw.slice(0, marker.idx).trimEnd();
    var after = raw.slice(marker.idx + marker.len).trim();
    var urls = [];
    var lines = after.split(/\r?\n/).map(function (l) { return l.trim(); }).filter(Boolean);
    for (var i = 0; i < lines.length; i++) {
      var line = lines[i];
      if (line.indexOf('http://') === 0 || line.indexOf('https://') === 0) {
        urls.push(line);
      } else {
        var found = extractUrlsLoose(line);
        for (var j = 0; j < found.length; j++) urls.push(found[j]);
      }
    }
    var seen = new Set();
    var images = [];
    for (var k = 0; k < urls.length; k++) {
      var normalized = normalizeUrl(urls[k]);
      if (!isImageUrl(normalized) || seen.has(normalized)) continue;
      seen.add(normalized);
      images.push(normalized);
    }
    return { text: before, images: images };
  }

  function renderAnswerWithImages(containerEl, answerText, candidateImageUrls) {
    var parsed = parseAnswerAndImages(answerText);
    var candidates = Array.isArray(candidateImageUrls)
      ? candidateImageUrls.map(normalizeUrl).filter(isImageUrl)
      : [];
    var looseImages = extractUrlsLoose(answerText).map(normalizeUrl).filter(isImageUrl);
    var all = new Set();
    parsed.images.forEach(function (x) { all.add(x); });
    candidates.forEach(function (x) { all.add(x); });
    looseImages.forEach(function (x) { all.add(x); });
    var images = Array.from(all);

    containerEl.textContent = '';
    var textEl = document.createElement('div');
    textEl.className = 'answer-text';
    textEl.textContent = (parsed.text || '').trim().length > 0
      ? parsed.text
      : '（已完成，但未返回答案）';
    containerEl.appendChild(textEl);

    if (images.length > 0) {
      var imgWrap = document.createElement('div');
      imgWrap.className = 'answer-images';
      for (var i = 0; i < images.length; i++) {
        var safeUrl = normalizeUrl(images[i]);
        var img = document.createElement('img');
        img.loading = 'lazy';
        img.src = safeUrl;
        img.alt = '参考图片';
        img.referrerPolicy = 'no-referrer';
        img.addEventListener('error', function () { this.style.display = 'none'; });
        imgWrap.appendChild(img);

        var link = document.createElement('a');
        link.href = safeUrl;
        link.target = '_blank';
        link.rel = 'noopener noreferrer';
        link.textContent = images[i];
        imgWrap.appendChild(link);
      }
      containerEl.appendChild(imgWrap);
    }
  }

  function addUserMsg(text) {
    var html = '<div class="msg user">' +
      '<div class="msg-body">' +
        '<div class="bubble">' + escapeHtml(text) + '</div>' +
        '<div class="meta">' + nowTime() + '</div>' +
      '</div>' +
      '<div class="avatar">我</div>' +
    '</div>';
    chatEl.insertAdjacentHTML('beforeend', html);
    scrollToBottom();
  }
  function addUserMsgWithTime(text, ts) {
    var html = '<div class="msg user">' +
      '<div class="msg-body">' +
        '<div class="bubble">' + escapeHtml(text) + '</div>' +
        '<div class="meta">' + formatTime(ts) + '</div>' +
      '</div>' +
      '<div class="avatar">我</div>' +
    '</div>';
    chatEl.insertAdjacentHTML('beforeend', html);
    scrollToBottom();
  }
  function addBotMsgWithTime(text, ts, imageUrls) {
    var id = 'bot-his-' + Math.random().toString(36).slice(2);
    var html = '<div class="msg bot" id="' + id + '">' +
      '<div class="avatar bot">问</div>' +
      '<div class="msg-body">' +
        '<div class="bubble"><div class="answer"></div></div>' +
        '<div class="meta">' + formatTime(ts) + '</div>' +
      '</div>' +
    '</div>';
    chatEl.insertAdjacentHTML('beforeend', html);
    var el = document.getElementById(id);
    if (el) {
      renderAnswerWithImages(el.querySelector('.answer'), text || '', imageUrls || []);
    }
    scrollToBottom();
  }
  function addBotMsgSkeleton() {
    var id = 'bot-' + Math.random().toString(36).slice(2);
    var html = '<div class="msg bot" id="' + id + '">' +
      '<div class="avatar bot">问</div>' +
      '<div class="msg-body" style="min-width:200px;">' +
        '<div class="bubble">' +
          '<span class="typing"><span class="dot"></span><span class="dot"></span><span class="dot"></span></span>' +
          '<details class="progress" open>' +
            '<summary>阶段进度（等待中）</summary>' +
            '<ul></ul>' +
          '</details>' +
        '</div>' +
        '<div class="meta">' + nowTime() + '</div>' +
      '</div>' +
    '</div>';
    chatEl.insertAdjacentHTML('beforeend', html);
    scrollToBottom();
    return document.getElementById(id);
  }

  function renderProgress(botMsgEl, doneList, runningList, status) {
    var details = botMsgEl.querySelector('details.progress');
    if (!details) return;
    var summary = details.querySelector('summary');
    var ul = details.querySelector('ul');
    var done = Array.isArray(doneList) ? doneList : [];
    var running = Array.isArray(runningList) ? runningList : [];
    var statusMap = { processing: '处理中', completed: '已完成', failed: '失败', pending: '等待中' };
    var displayStatus = statusMap[status] || status || 'unknown';
    summary.textContent = '阶段进度（已完成' + done.length + '，进行中' + running.length + '，状态：' + displayStatus + '）';

    var lines = [];
    done.forEach(function (x) { lines.push('✅ ' + x); });
    running.forEach(function (x) { lines.push('⏳ ' + x); });
    ul.innerHTML = '';
    if (lines.length === 0) {
      ul.insertAdjacentHTML('beforeend', '<li>暂无进度</li>');
    } else {
      lines.forEach(function (line) {
        ul.insertAdjacentHTML('beforeend', '<li>' + escapeHtml(line) + '</li>');
      });
    }
  }

  function finalizeBotAnswer(botMsgEl, answer, error, imageUrls) {
    var bubble = botMsgEl.querySelector('.bubble');
    var progress = botMsgEl.querySelector('details.progress');
    var err = (error || '').trim();
    if (err) {
      if (progress) progress.removeAttribute('open');
      bubble.textContent = '';
      var errEl = document.createElement('div');
      errEl.className = 'answer';
      errEl.textContent = '抱歉，本次处理失败：\n' + err;
      bubble.appendChild(errEl);
      if (progress) bubble.appendChild(progress);
      return;
    }
    if (progress) progress.removeAttribute('open');
    bubble.textContent = '';
    var answerEl = document.createElement('div');
    answerEl.className = 'answer';
    bubble.appendChild(answerEl);
    renderAnswerWithImages(answerEl, answer || '', imageUrls || []);
    if (progress) bubble.appendChild(progress);
  }

  function loadHistory() {
    return fetch(withKey(API_BASE + '/history/' + sessionId), { headers: authHeaders() })
      .then(function (res) {
        if (!res.ok) return null;
        return res.json();
      })
      .then(function (data) {
        if (!data) return;
        var items = Array.isArray(data.items) ? data.items : [];
        if (items.length === 0) return;
        var nodes = Array.from(chatEl.querySelectorAll('.msg'));
        for (var i = 1; i < nodes.length; i++) nodes[i].remove();
        items.forEach(function (item) {
          if (item.role === 'user') addUserMsgWithTime(item.text || '', item.ts);
          else addBotMsgWithTime(item.text || '', item.ts, item.image_urls || []);
        });
        scrollToBottom();
      })
      .catch(function () {});
  }

  function submitQuery(text) {
    return fetch(API_BASE + '/query', {
      method: 'POST',
      headers: authHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify({ query: text, session_id: sessionId, is_stream: streamToggle.checked })
    }).then(function (res) {
      if (!res.ok) return res.text().then(function (msg) { throw new Error(msg || '请求失败'); });
      return res.json();
    });
  }

  function onSend() {
    var text = (inputEl.value || '').trim();
    if (!text) return;
    inputEl.value = '';
    autoResize();
    addUserMsg(text);
    var botMsgEl = addBotMsgSkeleton();
    sendBtn.disabled = true;

    submitQuery(text).then(function (data) {
      renderProgress(botMsgEl, [], [], 'pending');
      if (!streamToggle.checked) {
        renderProgress(botMsgEl, data.done_list || [], [], 'completed');
        finalizeBotAnswer(botMsgEl, data.answer, data.error, data.image_urls || []);
        sendBtn.disabled = false;
        return;
      }

      var taskId = data.task_id;
      var bubble = botMsgEl.querySelector('.bubble');
      var answerEl = bubble.querySelector('.answer');
      if (!answerEl) {
        answerEl = document.createElement('div');
        answerEl.className = 'answer';
        bubble.insertBefore(answerEl, bubble.firstChild);
      }

      var es = new EventSource(withKey(API_BASE + '/stream/' + taskId));
      var rawAnswerText = '';

      es.addEventListener('progress', function (e) {
        try {
          var d = JSON.parse(e.data || '{}');
          renderProgress(botMsgEl, d.done_list, d.running_list, d.status);
          if (d && d.status === 'completed') {
            var typing = botMsgEl.querySelector('.typing');
            if (typing) typing.remove();
            sendBtn.disabled = false;
          }
        } catch (_) {}
      });

      es.addEventListener('delta', function (e) {
        try {
          var d = JSON.parse(e.data || '{}');
          var delta = d.delta || '';
          if (delta) {
            rawAnswerText += delta;
            renderAnswerWithImages(answerEl, rawAnswerText, []);
            scrollToBottom();
          }
        } catch (_) {}
      });

      function handleFinalEvent(e) {
        var typing = botMsgEl.querySelector('.typing');
        if (typing) typing.remove();
        var details = botMsgEl.querySelector('details.progress');
        if (details) {
          var ul = details.querySelector('ul');
          if (ul) {
            ul.querySelectorAll('li').forEach(function (li) {
              if (li.textContent.indexOf('⏳') >= 0) {
                li.textContent = li.textContent.replace('⏳', '✅');
              }
            });
          }
          var summary = details.querySelector('summary');
          if (summary) {
            var totalDone = details.querySelectorAll('li').length;
            summary.textContent = '阶段进度（已完成' + totalDone + '，进行中0，状态：已完成）';
          }
          details.removeAttribute('open');
        }
        try {
          var d = JSON.parse(e.data || '{}');
          var finalText = (d && typeof d.answer === 'string' && d.answer.trim().length > 0)
            ? d.answer
            : (rawAnswerText || answerEl.textContent || '');
          renderAnswerWithImages(answerEl, finalText, d.image_urls || []);
        } catch (_) {}
        es.close();
        sendBtn.disabled = false;
      }

      es.addEventListener('final', handleFinalEvent);
      es.addEventListener('final_answer', handleFinalEvent);

      es.addEventListener('error', function (e) {
        var typing = botMsgEl.querySelector('.typing');
        if (typing) typing.remove();
        var progress = botMsgEl.querySelector('details.progress');
        if (progress) progress.removeAttribute('open');
        try {
          var msg = e && e.data ? (JSON.parse(e.data).error || 'SSE 连接中断/失败') : 'SSE 连接中断/失败';
          rawAnswerText += '\n\n（错误：' + msg + '）';
        } catch (_) {
          rawAnswerText += '\n\n（错误：SSE 连接中断/失败）';
        }
        renderAnswerWithImages(answerEl, rawAnswerText, []);
        es.close();
        sendBtn.disabled = false;
      });
    }).catch(function (e) {
      var bubble = botMsgEl.querySelector('.bubble');
      var progress = botMsgEl.querySelector('details.progress');
      var typing = botMsgEl.querySelector('.typing');
      if (typing) typing.remove();
      bubble.innerHTML = '请求失败：' + escapeHtml(e.message || e) + '\n\n' + (progress ? progress.outerHTML : '');
      sendBtn.disabled = false;
    });
  }

  function autoResize() {
    inputEl.style.height = 'auto';
    inputEl.style.height = Math.min(inputEl.scrollHeight, 150) + 'px';
  }

  sendBtn.addEventListener('click', onSend);
  inputEl.addEventListener('input', autoResize);
  inputEl.addEventListener('keydown', function (e) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      onSend();
    }
  });
  btnClear.addEventListener('click', function () {
    if (!confirm('确定要清空当前会话的历史记录吗？这将无法恢复。')) return;
    fetch(withKey(API_BASE + '/history/' + sessionId), { method: 'DELETE', headers: authHeaders() })
      .then(function (res) {
        if (!res.ok) {
          console.error('Failed to clear history backend, status:', res.status);
          alert('服务端清空失败，仅清空本地显示');
        }
      })
      .catch(function (e) {
        console.error('Failed to clear history backend', e);
        alert('服务端清空失败，仅清空本地显示');
      })
      .finally(function () {
        var nodes = Array.from(chatEl.querySelectorAll('.msg'));
        for (var i = 1; i < nodes.length; i++) nodes[i].remove();
        scrollToBottom();
      });
  });

  document.querySelectorAll('.example').forEach(function (btn) {
    btn.addEventListener('click', function () {
      inputEl.value = btn.dataset.q || btn.textContent || '';
      autoResize();
      inputEl.focus();
    });
  });

  loadHistory();
  setTimeout(function () { inputEl.focus(); autoResize(); }, 200);
})();
