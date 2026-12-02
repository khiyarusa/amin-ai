"use strict";

/* Amin AI — front-end. No external dependencies, no telemetry, no storage of
   conversations. History lives in memory only and is cleared on refresh. */

const els = {
  chat: document.getElementById("chat-area"),
  messages: document.getElementById("messages"),
  welcome: document.getElementById("welcome"),
  suggestions: document.getElementById("suggestions"),
  form: document.getElementById("composer"),
  input: document.getElementById("composer-input"),
  send: document.getElementById("send-button"),
  stop: document.getElementById("stop-button"),
  status: document.getElementById("status"),
  statusText: document.getElementById("status-text"),
  speed: document.getElementById("speed"),
  newChat: document.getElementById("new-chat-button"),
  theme: document.getElementById("theme-button"),
  aboutButton: document.getElementById("about-button"),
  aboutDialog: document.getElementById("about-dialog"),
  aboutClose: document.getElementById("about-close"),
  toast: document.getElementById("toast"),
  webToggle: document.getElementById("web-toggle"),
  webHint: document.getElementById("web-hint"),
  today: document.getElementById("today"),
};

const state = {
  messages: [],
  busy: false,
  controller: null,
  streamText: "",
  generation: 0,
  web: localStorage.getItem("amin-web") !== "off",
  pendingSources: [],
  pendingWarning: "",
};

const faNumber = new Intl.NumberFormat("fa-IR", { maximumFractionDigits: 1 });

function n(value) {
  return faNumber.format(value);
}

function escapeHtml(text) {
  return text
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

/* A deliberately small, safe Markdown subset: paragraphs, lists, headings,
   fenced code, bold and inline code. Raw HTML is never injected. */
function renderMarkdown(text) {
  const lines = text.replace(/\r\n/g, "\n").split("\n");
  const out = [];
  let paragraph = [];
  let list = null;
  let code = null;

  const flushParagraph = () => {
    if (!paragraph.length) return;
    const html = paragraph.map((line) => inline(line)).join("<br>");
    out.push(`<p>${html}</p>`);
    paragraph = [];
  };
  const flushList = () => {
    if (!list) return;
    out.push(`<${list.tag}>${list.items.map((i) => `<li>${inline(i)}</li>`).join("")}</${list.tag}>`);
    list = null;
  };

  for (const line of lines) {
    if (line.trim().startsWith("```")) {
      if (code === null) {
        flushParagraph();
        flushList();
        code = [];
      } else {
        out.push(`<pre><code>${escapeHtml(code.join("\n"))}</code></pre>`);
        code = null;
      }
      continue;
    }
    if (code !== null) {
      code.push(line);
      continue;
    }
    if (!line.trim()) {
      flushParagraph();
      flushList();
      continue;
    }
    const heading = line.match(/^(#{1,3})\s+(.*)$/);
    if (heading) {
      flushParagraph();
      flushList();
      out.push(`<h${heading[1].length}>${inline(heading[2])}</h${heading[1].length}>`);
      continue;
    }
    const ordered = line.match(/^\s*\d+[.)]\s+(.*)$/);
    const bullet = line.match(/^\s*[-*•]\s+(.*)$/);
    if (ordered || bullet) {
      flushParagraph();
      const tag = ordered ? "ol" : "ul";
      if (!list || list.tag !== tag) {
        flushList();
        list = { tag, items: [] };
      }
      list.items.push((ordered || bullet)[1]);
      continue;
    }
    flushList();
    paragraph.push(line);
  }

  if (code !== null) {
    out.push(`<pre><code>${escapeHtml(code.join("\n"))}</code></pre>`);
  }
  flushParagraph();
  flushList();
  return out.join("");
}

function inline(text) {
  let safe = escapeHtml(text);
  safe = safe.replace(/`([^`]+)`/g, "<code>$1</code>");
  safe = safe.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  // Source markers are plain superscripts; the source list below the answer
  // carries the actual links, so duplicate IDs across messages are impossible.
  safe = safe.replace(/\[(\d{1,2})\]/g, '<sup class="cite">$1</sup>');
  return safe;
}

function nearBottom() {
  return els.chat.scrollHeight - els.chat.scrollTop - els.chat.clientHeight < 140;
}

function scrollToBottom(force = false) {
  if (force || nearBottom()) {
    els.chat.scrollTop = els.chat.scrollHeight;
  }
}

function showToast(message) {
  els.toast.textContent = message;
  els.toast.hidden = false;
  clearTimeout(showToast.timer);
  showToast.timer = setTimeout(() => {
    els.toast.hidden = true;
  }, 2200);
}

function hideWelcome() {
  if (!els.welcome.hidden) els.welcome.hidden = true;
}

const AVATAR_SVG =
  '<svg viewBox="0 0 48 48" aria-hidden="true"><path d="M24 5 29.2 16.8 42 19.2 32.6 28.2 35 41 24 34.8 13 41l2.4-12.8L6 19.2l12.8-2.4Z" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"/></svg>';

function addMessage(role, content) {
  const article = document.createElement("article");
  article.className = `msg ${role}`;
  const label = role === "user" ? "شما" : "امین";
  const avatar = role === "user" ? "ش" : AVATAR_SVG;
  article.innerHTML = `
    <div class="msg-avatar" aria-hidden="true">${avatar}</div>
    <div class="msg-body">
      <div class="msg-role">${label}</div>
      <div class="msg-status" hidden></div>
      <div class="msg-content"></div>
      <div class="msg-sources" hidden></div>
      <div class="msg-footer"></div>
    </div>`;
  const body = article.querySelector(".msg-content");
  if (role === "assistant") {
    body.innerHTML = renderMarkdown(content);
  } else {
    const p = document.createElement("p");
    p.textContent = content;
    body.appendChild(p);
  }
  els.messages.appendChild(article);
  scrollToBottom(true);
  return article;
}

function setTyping(article) {
  const body = article.querySelector(".msg-content");
  body.innerHTML = '<span class="typing" aria-label="امین در حال نوشتن است"><span></span><span></span><span></span></span>';
}

function setMessageStatus(article, text) {
  const status = article.querySelector(".msg-status");
  status.textContent = text || "";
  status.hidden = !text;
}

function hideMessageStatus(article) {
  const status = article.querySelector(".msg-status");
  if (status) {
    status.hidden = true;
    status.textContent = "";
  }
}

function safeUrl(value) {
  try {
    const url = new URL(value);
    return url.protocol === "http:" || url.protocol === "https:" ? url : null;
  } catch {
    return null;
  }
}

function addSources(article, sources) {
  const box = article.querySelector(".msg-sources");
  if (!box || !sources.length) return;
  box.innerHTML = "";
  const title = document.createElement("div");
  title.className = "sources-title";
  title.textContent = "منابع";
  box.appendChild(title);
  const list = document.createElement("ol");
  list.className = "sources-list";
  for (const source of sources) {
    const url = safeUrl(source.url);
    if (!url) continue;
    const item = document.createElement("li");
    const link = document.createElement("a");
    link.href = url.href;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    link.title = source.snippet || "";
    const num = document.createElement("span");
    num.className = "source-num";
    num.textContent = n(source.id || list.children.length + 1);
    const label = document.createElement("span");
    label.className = "source-title";
    label.textContent = source.title || url.hostname;
    const host = document.createElement("span");
    host.className = "source-host";
    host.textContent = source.kind === "knowledge" ? "دانش امین" : url.hostname.replace(/^www\./, "");
    link.append(num, label, host);
    item.appendChild(link);
    list.appendChild(item);
  }
  if (list.children.length) {
    box.appendChild(list);
    box.hidden = false;
  }
}

function addWarning(article, text) {
  if (!text) return;
  const body = article.querySelector(".msg-body");
  const footer = article.querySelector(".msg-footer");
  const box = document.createElement("div");
  box.className = "warning-box";
  box.textContent = text;
  body.insertBefore(box, footer);
}

function updateAssistant(article, text) {
  const body = article.querySelector(".msg-content");
  body.innerHTML = renderMarkdown(text);
}

function addFooter(article, { ms, tokens, done, webUsed }) {
  const footer = article.querySelector(".msg-footer");
  footer.innerHTML = "";
  const meta = document.createElement("span");
  const parts = [];
  if (typeof tokens === "number" && tokens > 0) parts.push(`${n(tokens)} توکن`);
  if (typeof ms === "number" && ms > 0) parts.push(`${n(ms / 1000)} ثانیه`);
  if (typeof tokens === "number" && tokens > 0 && ms > 0) {
    parts.push(`${n(tokens / (ms / 1000))} توکن بر ثانیه`);
  }
  if (webUsed) parts.push("با منبع وب");
  meta.textContent = parts.join(" · ");
  footer.appendChild(meta);

  if (done) {
    const copy = document.createElement("button");
    copy.type = "button";
    copy.className = "msg-action";
    copy.textContent = "کپی";
    copy.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(article.dataset.raw || "");
        showToast("پاسخ کپی شد.");
      } catch {
        showToast("کپی ممکن نشد.");
      }
    });
    footer.appendChild(copy);
  }
}

function showError(article, message) {
  const body = article.querySelector(".msg-content");
  body.innerHTML = "";
  const box = document.createElement("div");
  box.className = "error-box";
  box.textContent = message;
  body.appendChild(box);
  const footer = article.querySelector(".msg-footer");
  footer.innerHTML = "";
  const retry = document.createElement("button");
  retry.type = "button";
  retry.className = "msg-action";
  retry.textContent = "تلاش دوباره";
  retry.addEventListener("click", () => {
    if (state.busy) return;
    article.remove();
    runAssistant();
  });
  footer.appendChild(retry);
}

function setBusy(busy) {
  state.busy = busy;
  els.send.disabled = busy;
  els.send.hidden = busy;
  els.stop.hidden = !busy;
  els.input.setAttribute("aria-busy", String(busy));
}

function autoSize() {
  els.input.style.height = "auto";
  els.input.style.height = `${Math.min(els.input.scrollHeight, 170)}px`;
}

async function readSse(response, onEvent) {
  if (!response.ok) {
    let detail = "درخواست ناموفق بود.";
    try {
      const data = await response.json();
      if (data.detail) detail = typeof data.detail === "string" ? data.detail : detail;
    } catch {
      /* keep generic message */
    }
    throw new Error(detail);
  }
  if (!response.body) throw new Error("مرورگر از پاسخ جریانی پشتیبانی نمی‌کند.");

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");
    let index;
    while ((index = buffer.indexOf("\n\n")) !== -1) {
      const block = buffer.slice(0, index);
      buffer = buffer.slice(index + 2);
      for (const line of block.split("\n")) {
        if (!line.startsWith("data:")) continue;
        const payload = line.slice(5).trim();
        if (!payload) continue;
        let event;
        try {
          event = JSON.parse(payload);
        } catch {
          continue;
        }
        await onEvent(event);
      }
    }
  }
}

async function runAssistant() {
  if (state.busy || state.messages.at(-1)?.role !== "user") return;

  hideWelcome();
  setBusy(true);
  state.streamText = "";
  state.pendingSources = [];
  state.pendingWarning = "";
  const generation = state.generation;
  const article = addMessage("assistant", "");
  article.dataset.raw = "";
  setTyping(article);
  els.speed.textContent = "";

  const controller = new AbortController();
  state.controller = controller;

  let finalMeta = { tokens: 0, ms: 0 };
  let failed = false;

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ messages: state.messages, web: state.web }),
      signal: controller.signal,
    });

    await readSse(response, async (event) => {
      if (generation !== state.generation) return;
      if (event.type === "delta") {
        hideMessageStatus(article);
        state.streamText += event.text;
        article.dataset.raw = state.streamText;
        updateAssistant(article, state.streamText);
        scrollToBottom();
      } else if (event.type === "status") {
        setMessageStatus(article, event.message || "در حال جست‌وجو…");
      } else if (event.type === "sources") {
        state.pendingSources = Array.isArray(event.sources) ? event.sources : [];
      } else if (event.type === "warning") {
        state.pendingWarning = event.message || "";
        setMessageStatus(article, event.message || "");
      } else if (event.type === "done") {
        const usage = event.usage || {};
        finalMeta = {
          tokens: usage.completion_tokens || 0,
          ms: event.elapsed_ms || 0,
          webUsed: Boolean(event.web_used),
        };
      } else if (event.type === "error") {
        throw new Error(event.message || "خطا در دریافت پاسخ.");
      }
    });

    const text = state.streamText.trim();
    if (!text) throw new Error("پاسخی دریافت نشد. لطفاً دوباره تلاش کنید.");

    article.dataset.raw = text;
    hideMessageStatus(article);
    addWarning(article, state.pendingWarning);
    addSources(article, state.pendingSources);
    state.messages.push({ role: "assistant", content: text });
    addFooter(article, { ...finalMeta, done: true });
    if (finalMeta.tokens && finalMeta.ms) {
      els.speed.textContent = `سرعت: ${n(finalMeta.tokens / (finalMeta.ms / 1000))} توکن بر ثانیه`;
    }
  } catch (error) {
    if (generation !== state.generation) return;
    if (error.name === "AbortError") {
      const text = state.streamText.trim();
      if (text) {
        article.dataset.raw = text;
        hideMessageStatus(article);
        addWarning(article, state.pendingWarning);
        addSources(article, state.pendingSources);
        state.messages.push({ role: "assistant", content: text });
        addFooter(article, { ...finalMeta, done: true });
        const note = document.createElement("span");
        note.textContent = "متوقف شد";
        article.querySelector(".msg-footer").prepend(note);
      } else {
        article.remove();
      }
    } else {
      failed = true;
      showError(article, error.message || "ارتباط با سرور برقرار نشد.");
      setStatus("down");
    }
  } finally {
    if (generation !== state.generation) return;
    state.controller = null;
    setBusy(false);
    if (!failed) els.input.focus();
  }
}

async function sendPrompt(text) {
  const content = text.trim();
  if (!content || state.busy) return;
  hideWelcome();
  state.messages.push({ role: "user", content });
  addMessage("user", content);
  els.input.value = "";
  autoSize();
  await runAssistant();
}

els.form.addEventListener("submit", (event) => {
  event.preventDefault();
  sendPrompt(els.input.value);
});

els.input.addEventListener("input", autoSize);
els.input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    sendPrompt(els.input.value);
  }
});

els.stop.addEventListener("click", () => {
  state.controller?.abort();
});

els.suggestions.addEventListener("click", (event) => {
  const button = event.target.closest(".suggestion");
  if (button) sendPrompt(button.dataset.prompt || button.textContent);
});

els.newChat.addEventListener("click", () => {
  state.generation += 1;
  if (state.busy) state.controller?.abort();
  state.messages = [];
  state.streamText = "";
  state.pendingSources = [];
  state.pendingWarning = "";
  state.controller = null;
  setBusy(false);
  els.messages.innerHTML = "";
  els.welcome.hidden = false;
  els.speed.textContent = "";
  els.input.value = "";
  autoSize();
  els.input.focus();
  els.chat.scrollTop = 0;
});

function setStatus(kind, text) {
  els.status.classList.remove("is-ready", "is-down");
  if (kind === "ready") els.status.classList.add("is-ready");
  if (kind === "down") els.status.classList.add("is-down");
  els.statusText.textContent = text;
}

async function checkHealth() {
  try {
    const response = await fetch("/api/health", { cache: "no-store" });
    const data = await response.json();
    if (data.status === "ok") setStatus("ready", "متصل");
    else if (data.engine === "loading") setStatus("loading", "در حال بارگذاری");
    else setStatus("down", "قطع");
  } catch {
    setStatus("down", "قطع");
  }
}

function applyWebToggle() {
  els.webToggle.setAttribute("aria-pressed", String(state.web));
  els.webToggle.classList.toggle("is-on", state.web);
  els.webHint.textContent = state.web
    ? "برای پاسخ‌های تازه، از منابع وب استفاده می‌شود."
    : "جست‌وجوی وب خاموش است؛ پاسخ‌ها فقط از دانش مدل می‌آیند.";
}

els.webToggle.addEventListener("click", () => {
  state.web = !state.web;
  localStorage.setItem("amin-web", state.web ? "on" : "off");
  applyWebToggle();
});

function setToday() {
  try {
    els.today.textContent = new Intl.DateTimeFormat("fa-IR-u-ca-persian", {
      dateStyle: "full",
    }).format(new Date());
  } catch {
    els.today.textContent = "";
  }
}

function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  document.querySelector('meta[name="theme-color"]').content =
    theme === "dark" ? "#0c1411" : "#f4efe4";
}

const savedTheme = localStorage.getItem("amin-theme");
const prefersDark = window.matchMedia("(prefers-color-scheme: dark)").matches;
applyTheme(savedTheme || (prefersDark ? "dark" : "light"));
applyWebToggle();
setToday();

els.theme.addEventListener("click", () => {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  applyTheme(next);
  localStorage.setItem("amin-theme", next);
});

els.aboutButton.addEventListener("click", () => els.aboutDialog.showModal());
els.aboutClose.addEventListener("click", () => els.aboutDialog.close());
els.aboutDialog.addEventListener("click", (event) => {
  if (event.target === els.aboutDialog) els.aboutDialog.close();
});

async function loadInfo() {
  try {
    const response = await fetch("/api/info", { cache: "no-store" });
    if (!response.ok) return;
    const info = await response.json();
    document.getElementById("about-model").textContent = info.base_model;
    document.getElementById("about-license").textContent = info.base_model_license;
    document.getElementById("about-version").textContent = `۰.${info.version.split(".")[1] || "۱"}`;
    document.getElementById("about-backend").textContent =
      info.backend === "vulkan" ? "پردازنده گرافیکی (Vulkan)" : "پردازنده مرکزی";
    const link = document.getElementById("about-link");
    link.href = info.base_model_url;
  } catch {
    /* the about dialog still works with defaults */
  }
}

checkHealth();
loadInfo();
setInterval(checkHealth, 15000);
autoSize();
els.input.focus();
