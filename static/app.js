const messages = document.querySelector("#messages");
const form = document.querySelector("#chat-form");
const input = document.querySelector("#message-input");
const sendButton = document.querySelector("#send-button");
const clearButton = document.querySelector("#clear-button");
const topNewChatButton = document.querySelector("#new-chat-top");
const sessionLabel = document.querySelector("#session-label");
const sessionKey = "local-rag-session";
let sessionId = localStorage.getItem(sessionKey) || crypto.randomUUID();

localStorage.setItem(sessionKey, sessionId);
sessionLabel.textContent = sessionId.slice(0, 8);
const welcomeTemplate = document.querySelector(".welcome-message")?.cloneNode(true);

function renderHistory(sessions) {
  const historyList = document.querySelector("#history-list");
  historyList.replaceChildren();
  if (!sessions.length) {
    const empty = document.createElement("p");
    empty.className = "history-empty";
    empty.textContent = "No saved conversations";
    historyList.appendChild(empty);
    return;
  }
  sessions.forEach(({ session_id, messages }) => {
    const item = document.createElement("div");
    item.className = "history-item";
    if (session_id === sessionId) item.classList.add("active");
    const title = messages.find((message) => message.startsWith("User:"))?.slice(5).trim() || "New conversation";
    item.innerHTML = '<button class="history-select" type="button"><span class="history-icon">◷</span><span class="history-title"></span></button><button class="history-delete" type="button" aria-label="Delete conversation" title="Delete conversation">×</button>';
    item.querySelector(".history-title").textContent = title;
    item.querySelector(".history-select").addEventListener("click", () => selectSession(session_id));
    item.querySelector(".history-delete").addEventListener("click", () => deleteSession(session_id));
    historyList.appendChild(item);
  });
}

async function refreshHistory() {
  const response = await fetch("/history");
  if (!response.ok) throw new Error("Could not load conversation history.");
  renderHistory(await response.json());
}

function renderWelcome() {
  messages.replaceChildren();
  if (welcomeTemplate) messages.appendChild(welcomeTemplate.cloneNode(true));
  setupPromptButtons();
}

async function selectSession(selectedSessionId) {
  if (selectedSessionId === sessionId) return;
  const response = await fetch(`/history/${encodeURIComponent(selectedSessionId)}`);
  if (!response.ok) return;
  const data = await response.json();
  sessionId = selectedSessionId;
  localStorage.setItem(sessionKey, sessionId);
  sessionLabel.textContent = sessionId.slice(0, 8);
  messages.replaceChildren();
  data.messages.forEach((message) => {
    const separator = message.indexOf(":");
    addMessage(message.slice(0, separator).toLowerCase(), message.slice(separator + 1).trim());
  });
  if (!data.messages.length) renderWelcome();
  renderHistory((await (await fetch("/history")).json()));
}

async function deleteSession(targetSessionId) {
  const response = await fetch(`/history/${encodeURIComponent(targetSessionId)}`, { method: "DELETE" });
  if (!response.ok) return;
  if (targetSessionId === sessionId) {
    sessionId = crypto.randomUUID();
    localStorage.setItem(sessionKey, sessionId);
    sessionLabel.textContent = sessionId.slice(0, 8);
    renderWelcome();
  }
  await refreshHistory();
}

refreshHistory().catch(() => renderHistory([]));
setupPromptButtons();

function addMessage(role, text) {
  const message = document.createElement("div");
  message.className = `message ${role}`;
  message.innerHTML = `<div class="avatar">${role === "user" ? "YOU" : "AI"}</div><div class="bubble"></div>`;
  message.querySelector(".bubble").textContent = text;
  messages.appendChild(message);
  messages.scrollTop = messages.scrollHeight;
}

function setupPromptButtons() {
  document.querySelectorAll(".quick-prompts button").forEach((button) => {
    button.addEventListener("click", () => {
      const prompt = button.getAttribute("data-prompt");
      input.value = prompt;
      input.style.height = "auto";
      input.style.height = input.scrollHeight + "px";
      input.focus();
      input.select();
    });
  });
}

function setLoading(isLoading) {
  sendButton.disabled = isLoading;
  input.disabled = isLoading;
  if (isLoading) {
    const typing = document.createElement("div");
    typing.className = "message typing";
    typing.id = "typing-indicator";
    typing.innerHTML = '<div class="avatar">AI</div><div class="bubble">Thinking<span class="typing-dots">...</span></div>';
    messages.appendChild(typing);
    messages.scrollTop = messages.scrollHeight;
  } else {
    document.querySelector("#typing-indicator")?.remove();
  }
}

async function sendMessage(message) {
  const cleanMessage = message.trim();
  if (!cleanMessage || sendButton.disabled) return;
  addMessage("user", cleanMessage);
  input.value = "";
  input.style.height = "auto";
  setLoading(true);
  try {
    const response = await fetch("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: cleanMessage, session_id: sessionId }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "The assistant could not answer.");
    addMessage("assistant", data.reply);
  } catch (error) {
    addMessage("assistant", `Connection error: ${error.message}`);
  } finally {
    setLoading(false);
    refreshHistory().catch(() => {});
    input.focus();
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  sendMessage(input.value);
});

input.addEventListener("input", () => {
  input.style.height = "auto";
  input.style.height = `${Math.min(input.scrollHeight, 130)}px`;
});

input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    form.requestSubmit();
  }
});

document.querySelectorAll("[data-prompt]").forEach((button) => {
  button.addEventListener("click", () => sendMessage(button.dataset.prompt));
});

async function startNewChat() {
  sessionId = crypto.randomUUID();
  localStorage.setItem(sessionKey, sessionId);
  sessionLabel.textContent = sessionId.slice(0, 8);
  renderWelcome();
  await refreshHistory();
}

clearButton.addEventListener("click", startNewChat);
topNewChatButton.addEventListener("click", startNewChat);
