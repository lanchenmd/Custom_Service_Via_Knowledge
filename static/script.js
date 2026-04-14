const chatEl = document.getElementById('chat');
const inputEl = document.getElementById('messageInput');
const sendBtn = document.getElementById('sendBtn');
const statusDot = document.getElementById('statusDot');
const statusText = document.getElementById('statusText');
const suggestionsEl = document.getElementById('suggestions');

let isStreaming = false;
let conversationHistory = [];

// --- Init ---

async function init() {
  try {
    const res = await fetch('/api/health');
    const data = await res.json();
    statusDot.classList.add('header__dot--online');
    statusText.textContent = `就绪 · ${data.documents_count} 条知识`;
  } catch {
    statusText.textContent = '连接失败';
  }

  // Suggestion buttons
  document.querySelectorAll('.chat__suggestion-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      inputEl.value = btn.dataset.msg;
      sendMessage();
    });
  });

  // Enter to send
  inputEl.addEventListener('keydown', e => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  });
}

// --- Send Message ---

async function sendMessage() {
  const message = inputEl.value.trim();
  if (!message || isStreaming) return;

  // Hide welcome/suggestions on first message
  const welcome = chatEl.querySelector('.chat__welcome');
  if (welcome) welcome.remove();

  // Add user message to history
  conversationHistory.push({ role: 'user', content: message });

  // Add user message to UI
  appendMessage('user', message);
  inputEl.value = '';

  // Show typing
  const typingEl = showTyping();

  isStreaming = true;
  sendBtn.disabled = true;

  try {
    await streamChat(message, typingEl);
  } catch (err) {
    removeTyping(typingEl);
    appendMessage('system', '请求失败，请稍后重试');
    console.error(err);
  }

  isStreaming = false;
  sendBtn.disabled = false;
  inputEl.focus();
}

// --- Stream Chat ---

async function streamChat(message, typingEl) {
  const response = await fetch('/api/chat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ message, history: conversationHistory }),
  });

  if (!response.ok) {
    removeTyping(typingEl);
    const err = await response.json().catch(() => ({}));
    appendMessage('system', err.detail || '服务异常');
    return;
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let bubbleEl = null;
  let contentEl = null;
  let fullContent = '';
  let sources = null;
  let suggestions = null;
  let buffer = '';

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split('\n');
    buffer = lines.pop(); // keep incomplete line

    let currentEvent = '';
    for (const line of lines) {
      if (line.startsWith('event:')) {
        currentEvent = line.slice(6).trim();
      } else if (line.startsWith('data:')) {
        const dataStr = line.slice(5).trim();
        if (!dataStr) continue;

        try {
          const data = JSON.parse(dataStr);

          if (currentEvent === 'token') {
            if (!bubbleEl) {
              removeTyping(typingEl);
              const els = createAssistantBubble();
              bubbleEl = els.bubble;
              contentEl = els.content;
            }
            fullContent += data.content;
            contentEl.innerHTML = formatMessage(fullContent);
            autoScroll();
          } else if (currentEvent === 'sources') {
            sources = data.sources;
          } else if (currentEvent === 'suggestions') {
            suggestions = data.suggestions;
          } else if (currentEvent === 'error') {
            removeTyping(typingEl);
            appendMessage('system', data.message || '处理出错');
          }
        } catch {
          // ignore parse errors
        }
        currentEvent = '';
      }
    }
  }

  // Append sources after stream ends
  if (sources && sources.length > 0 && bubbleEl) {
    const sourcesEl = renderSources(sources);
    bubbleEl.appendChild(sourcesEl);
  }

  // Append suggestions after stream ends
  if (suggestions && bubbleEl) {
    const suggestionsEl = renderSuggestions(suggestions);
    bubbleEl.appendChild(suggestionsEl);
  }

  // Add assistant response to history
  if (fullContent) {
    conversationHistory.push({ role: 'assistant', content: fullContent });
  }

  autoScroll();
}

// --- UI Helpers ---

function appendMessage(type, text) {
  const msgEl = document.createElement('div');
  msgEl.className = `chat-message chat-message--${type}`;

  if (type === 'user') {
    msgEl.innerHTML = `
      <div class="chat-message__avatar">我</div>
      <div class="chat-message__bubble">${escapeHtml(text)}</div>
    `;
  } else if (type === 'system') {
    msgEl.innerHTML = `
      <div class="chat-message__bubble">${escapeHtml(text)}</div>
    `;
  }

  chatEl.appendChild(msgEl);
  autoScroll();
}

function createAssistantBubble() {
  const msgEl = document.createElement('div');
  msgEl.className = 'chat-message chat-message--assistant';

  const avatarEl = document.createElement('div');
  avatarEl.className = 'chat-message__avatar';
  avatarEl.textContent = '🤖';

  const bubbleEl = document.createElement('div');
  bubbleEl.className = 'chat-message__bubble';

  const contentEl = document.createElement('div');
  contentEl.className = 'chat-message__content';

  bubbleEl.appendChild(contentEl);
  msgEl.appendChild(avatarEl);
  msgEl.appendChild(bubbleEl);
  chatEl.appendChild(msgEl);

  return { bubble: bubbleEl, content: contentEl };
}

function showTyping() {
  const msgEl = document.createElement('div');
  msgEl.className = 'chat-message chat-message--assistant';
  msgEl.innerHTML = `
    <div class="chat-message__avatar">🤖</div>
    <div class="chat-message__bubble">
      <div class="typing-indicator">
        <span></span><span></span><span></span>
      </div>
    </div>
  `;
  chatEl.appendChild(msgEl);
  autoScroll();
  return msgEl;
}

function removeTyping(el) {
  if (el && el.parentNode) el.parentNode.removeChild(el);
}

function renderSources(sources) {
  const wrapper = document.createElement('div');
  wrapper.className = 'chat-message__sources';

  const toggle = document.createElement('div');
  toggle.className = 'sources__toggle';
  toggle.innerHTML = `<span class="sources__arrow">▶</span> 参考资料 (${sources.length}条)`;

  const list = document.createElement('div');
  list.className = 'sources__list';

  sources.forEach(s => {
    const item = document.createElement('div');
    item.className = 'sources__item';
    const pct = Math.round(s.score * 100);
    const level = pct >= 80 ? 'high' : pct >= 60 ? 'medium' : 'low';
    item.innerHTML = `
      <span class="sources__score sources__score--${level}">${pct}%</span>
      <span>${escapeHtml(s.question)}</span>
    `;
    list.appendChild(item);
  });

  toggle.addEventListener('click', () => {
    const arrow = toggle.querySelector('.sources__arrow');
    const isOpen = list.classList.toggle('sources__list--open');
    arrow.classList.toggle('sources__arrow--open', isOpen);
  });

  wrapper.appendChild(toggle);
  wrapper.appendChild(list);
  return wrapper;
}

function renderSuggestions(suggestions) {
  const wrapper = document.createElement('div');
  wrapper.className = 'chat-message__suggestions';

  const title = document.createElement('div');
  title.className = 'suggestions__title';
  title.textContent = '您可能想追问：';
  wrapper.appendChild(title);

  const list = document.createElement('div');
  list.className = 'suggestions__list';

  suggestions.forEach(s => {
    const btn = document.createElement('button');
    btn.className = 'suggestions__btn';
    btn.textContent = s;
    btn.addEventListener('click', () => {
      inputEl.value = s;
      sendMessage();
    });
    list.appendChild(btn);
  });

  wrapper.appendChild(list);
  return wrapper;
}

function formatMessage(text) {
  let html = escapeHtml(text);
  // Bold
  html = html.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
  // Newlines
  html = html.replace(/\n/g, '<br>');
  return html;
}

function escapeHtml(text) {
  const div = document.createElement('div');
  div.textContent = text;
  return div.innerHTML;
}

function autoScroll() {
  requestAnimationFrame(() => {
    chatEl.scrollTop = chatEl.scrollHeight;
  });
}

// --- Start ---
init();
