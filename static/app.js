const messages = document.querySelector("#messages");
const form = document.querySelector("#chat-form");
const input = document.querySelector("#message-input");
const sendButton = document.querySelector("#send-button");
const clearButton = document.querySelector("#clear-button");
const topNewChatButton = document.querySelector("#new-chat-top");
const sessionLabel = document.querySelector("#session-label");
const authForm = document.querySelector("#auth-form");
const authPanel = document.querySelector("#auth-panel");
const authMessage = document.querySelector("#auth-message");
const verificationPanel = document.querySelector("#verification-panel");
const verificationMessage = document.querySelector("#verification-message");
const verificationEmailRow = document.querySelector("#verification-email-row");
const verificationEmail = document.querySelector("#verification-email");
const verificationResend = document.querySelector("#verification-resend");
const verificationBack = document.querySelector("#verification-back");
const verificationStatus = document.querySelector("#verification-status");
const documentsContent = document.querySelector("#documents-content");
const documentPicker = document.querySelector("#document-picker");
const addDocumentButton = document.querySelector("#add-document-button");
const documentList = document.querySelector("#document-list");
const documentMessage = document.querySelector("#document-message");
const uploadProgress = document.querySelector("#upload-progress");
const authStorageKey = "local-rag-access-token";
const sessionKey = "local-rag-session";
let accessToken = localStorage.getItem(authStorageKey);
let documentPollTimer = null;
let supportedDocumentExtensions = new Set();
let activeUserId = null;
let sessionId = localStorage.getItem(sessionKey) || crypto.randomUUID();
let resendCooldownTimer = null;
let resendCountdownTimer = null;

localStorage.setItem(sessionKey, sessionId);
sessionLabel.textContent = sessionId.slice(0, 8);
const welcomeTemplate = document.querySelector(".welcome-message")?.cloneNode(true);

function sessionStorageKey(userId = activeUserId) {
  return userId ? `${sessionKey}:${userId}` : sessionKey;
}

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
  const response = await fetch("/history", { headers: authHeaders() });
  if (!response.ok) throw new Error("Could not load conversation history.");
  renderHistory(await response.json());
}

function renderWelcome() {
  messages.replaceChildren();
  if (welcomeTemplate) messages.appendChild(welcomeTemplate.cloneNode(true));
  setupPromptButtons();
}

async function selectSession(selectedSessionId) {
  const response = await fetch(`/history/${encodeURIComponent(selectedSessionId)}`, { headers: authHeaders() });
  if (!response.ok) return;
  const data = await response.json();
  sessionId = selectedSessionId;
  localStorage.setItem(sessionStorageKey(), sessionId);
  sessionLabel.textContent = sessionId.slice(0, 8);
  messages.replaceChildren();
  data.messages.forEach((message) => {
    const separator = message.indexOf(":");
    addMessage(message.slice(0, separator).toLowerCase(), message.slice(separator + 1).trim());
  });
  if (!data.messages.length) renderWelcome();
  renderHistory((await (await fetch("/history", { headers: authHeaders() })).json()));
}

async function deleteSession(targetSessionId) {
  const response = await fetch(`/history/${encodeURIComponent(targetSessionId)}`, {
    method: "DELETE",
    headers: authHeaders(),
  });
  if (!response.ok) return;
  if (targetSessionId === sessionId) {
    sessionId = crypto.randomUUID();
    localStorage.setItem(sessionStorageKey(), sessionId);
    sessionLabel.textContent = sessionId.slice(0, 8);
    renderWelcome();
  }
  await refreshHistory();
}

refreshHistory().catch(() => renderHistory([]));
setupPromptButtons();

function addMessage(role, text, sources = [], citations = []) {
  const message = document.createElement("div");
  message.className = `message ${role}`;
  message.innerHTML = `<div class="avatar">${role === "user" ? "YOU" : "AI"}</div><div class="bubble"></div>`;
  message.querySelector(".bubble").textContent = text;
  const citationLabels = citations.map((citation) => {
    const location = citation.slide_number
      ? `slide ${citation.slide_number}`
      : citation.page_number
        ? `page ${citation.page_number}`
        : "";
    return location ? `${citation.filename} (${location})` : citation.filename;
  });
  const sourceLabels = citationLabels.length ? citationLabels : sources;
  if (role === "assistant" && sourceLabels.length) {
    const sourceList = document.createElement("div");
    sourceList.className = "message-sources";
    sourceList.textContent = `Source${sourceLabels.length === 1 ? "" : "s"}: ${sourceLabels.join(", ")}`;
    message.querySelector(".bubble").appendChild(sourceList);
  }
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

function setMessage(element, text, kind = "") {
  element.textContent = text;
  element.className = `document-message${kind ? ` ${kind}` : ""}`;
}

function showVerificationPanel(message, email = "", options = {}) {
  const { keepForm = false, showBack = true, kind = "" } = options;
  // Invalid-link recovery keeps the form visible so the user can enter an email.
  authForm.hidden = !keepForm;
  verificationPanel.hidden = false;
  verificationPanel.className = `verification-panel${kind ? ` ${kind}` : ""}`;
  verificationMessage.textContent = message;
  verificationEmailRow.hidden = !email;
  verificationEmail.textContent = email;
  verificationBack.hidden = !showBack;
  verificationPanel.dataset.email = email;
  setMessage(verificationStatus, "");
  setMessage(authMessage, "");
}

function showAuthForm() {
  authForm.hidden = false;
  verificationPanel.hidden = true;
  setMessage(authMessage, "");
  setMessage(verificationStatus, "");
}

function authHeaders(headers = {}) {
  return accessToken ? { ...headers, Authorization: `Bearer ${accessToken}` } : headers;
}

async function readApiResponse(response) {
  const body = await response.text();
  try {
    return body ? JSON.parse(body) : {};
  } catch {
    throw new Error(`Server returned an unreadable response (${response.status}). Check the server logs.`);
  }
}

// Keep document access bound to the current account after browser reloads.
function setAuthenticated(user) {
  const nextUserId = user?.id ?? null;
  if (nextUserId !== activeUserId) {
    activeUserId = nextUserId;
    sessionId = localStorage.getItem(sessionStorageKey()) || crypto.randomUUID();
    localStorage.setItem(sessionStorageKey(), sessionId);
    sessionLabel.textContent = sessionId.slice(0, 8);
    renderWelcome();
  }
  accessToken = user ? accessToken : null;
  if (accessToken) localStorage.setItem(authStorageKey, accessToken);
  else localStorage.removeItem(authStorageKey);
  authPanel.hidden = Boolean(user);
  documentsContent.hidden = !user;
  if (user) {
    document.querySelector("#signed-in-user").textContent = user.email;
    setMessage(authMessage, "");
    refreshHistory().catch(() => renderHistory([]));
    refreshDocuments().catch((error) => setMessage(documentMessage, error.message, "error"));
  } else {
    renderHistory([]);
    documentList.replaceChildren();
    setMessage(documentMessage, "");
    if (documentPollTimer) clearInterval(documentPollTimer);
    documentPollTimer = null;
  }
}

function formatBytes(size) {
  if (size < 1024) return `${size} B`;
  if (size < 1024 * 1024) return `${(size / 1024).toFixed(1)} KB`;
  return `${(size / (1024 * 1024)).toFixed(1)} MB`;
}

async function configureDocumentPicker() {
  const response = await fetch("/api/documents/supported-types");
  const config = await readApiResponse(response);
  if (!response.ok) throw new Error(config.detail || "Could not load supported file types.");
  supportedDocumentExtensions = new Set(config.extensions);
  documentPicker.accept = config.accept;
  document.querySelector("#supported-document-types").textContent =
    `${config.labels.join(", ")} · up to ${config.max_size_mb} MB each · ${config.max_docs_per_user} documents / ${config.max_user_storage_mb} MB total`;
}

function renderDocuments(documents) {
  // Poll while background indexing runs so status changes appear without a reload.
  documentList.replaceChildren();
  documents.forEach((record) => {
    const item = document.createElement("li");
    item.className = "document-row";
    const name = document.createElement("div");
    name.className = "document-name";
    name.textContent = record.filename;
    if (record.error) {
      const error = document.createElement("span");
      error.className = "document-error";
      error.textContent = record.error;
      name.appendChild(error);
    }
    const detail = document.createElement("span");
    detail.className = "document-detail";
    detail.textContent = `${formatBytes(record.size)} · ${record.status}`;
    const deleteButton = document.createElement("button");
    deleteButton.type = "button";
    deleteButton.className = "document-secondary-button document-delete-button";
    deleteButton.textContent = "Delete";
    deleteButton.setAttribute("aria-label", `Delete ${record.filename}`);
    deleteButton.addEventListener("click", () => deleteDocument(record.id, deleteButton));
    item.append(name, detail, deleteButton);
    documentList.appendChild(item);
  });
  const processing = documents.some((record) => record.status === "processing");
  if (processing && !documentPollTimer) {
    documentPollTimer = setInterval(() => {
      refreshDocuments().catch((error) => setMessage(documentMessage, error.message, "error"));
    }, 2000);
  } else if (!processing && documentPollTimer) {
    clearInterval(documentPollTimer);
    documentPollTimer = null;
  }
}

async function refreshDocuments() {
  // Always fetch under the active bearer token to keep the list account-scoped.
  const response = await fetch("/api/documents", { headers: authHeaders() });
  const data = await readApiResponse(response);
  if (!response.ok) throw new Error(data.detail || "Could not load documents.");
  renderDocuments(data);
}

async function deleteDocument(documentId, button) {
  if (!window.confirm("Delete this document and its indexed content?")) return;
  button.disabled = true;
  try {
    const response = await fetch(`/api/documents/${encodeURIComponent(documentId)}`, {
      method: "DELETE",
      headers: authHeaders(),
    });
    const data = await readApiResponse(response);
    if (!response.ok) throw new Error(data.detail || "Could not delete document.");
    await refreshDocuments();
    setMessage(documentMessage, "Document deleted.", "success");
  } catch (error) {
    setMessage(documentMessage, error.message, "error");
  } finally {
    button.disabled = false;
  }
}

async function deleteMyAccount() {
  if (!window.confirm("Delete your account, documents, and chat history? This cannot be undone.")) return;
  const button = document.querySelector("#delete-account-button");
  button.disabled = true;
  try {
    const response = await fetch("/api/auth/me", {
      method: "DELETE",
      headers: authHeaders(),
    });
    const data = await readApiResponse(response);
    if (!response.ok) throw new Error(data.detail || "Could not delete account.");
    accessToken = null;
    setAuthenticated(null);
    setMessage(authMessage, "Account and its data deleted.", "success");
  } catch (error) {
    setMessage(documentMessage, error.message, "error");
  } finally {
    button.disabled = false;
  }
}

async function authenticate(action) {
  // Share one form for sign-in and registration without duplicating account UI.
  const buttons = authForm.querySelectorAll("button");
  buttons.forEach((item) => { item.disabled = true; });
  setMessage(authMessage, action === "login" ? "Signing in..." : "Creating account...");
  try {
    const response = await fetch(`/api/auth/${action === "login" ? "login" : "register"}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        email: document.querySelector("#auth-email").value,
        password: document.querySelector("#auth-password").value,
      }),
    });
    const data = await readApiResponse(response);
    if (!response.ok) {
      if (
        action === "login"
        && response.status === 403
        && data.detail === "Please verify your email"
      ) {
        showVerificationPanel(data.detail, document.querySelector("#auth-email").value.trim());
        return;
      }
      throw new Error(data.detail || "Authentication failed.");
    }
    if (data.access_token) {
      accessToken = data.access_token;
      setAuthenticated(data.user);
      authForm.reset();
      return;
    }
    if (data.message) {
      showVerificationPanel(data.message, document.querySelector("#auth-email").value.trim());
      authForm.reset();
      return;
    }
    throw new Error("Authentication failed.");
  } catch (error) {
    setMessage(authMessage, error.message, "error");
  } finally {
    buttons.forEach((item) => { item.disabled = false; });
  }
}

function startResendCooldown() {
  // Cool down every click, including failed resend requests.
  if (resendCooldownTimer) clearTimeout(resendCooldownTimer);
  if (resendCountdownTimer) clearInterval(resendCountdownTimer);
  verificationResend.disabled = true;
  let seconds = 30;
  verificationResend.textContent = `Resend email (${seconds}s)`;
  resendCountdownTimer = setInterval(() => {
    seconds -= 1;
    verificationResend.textContent = seconds > 0
      ? `Resend email (${seconds}s)`
      : "Resend email";
  }, 1000);
  resendCooldownTimer = setTimeout(() => {
    clearInterval(resendCountdownTimer);
    resendCountdownTimer = null;
    resendCooldownTimer = null;
    verificationResend.disabled = false;
    verificationResend.textContent = "Resend email";
  }, 30000);
}

async function resendVerification() {
  const email = verificationPanel.dataset.email || document.querySelector("#auth-email").value.trim();
  if (!email) {
    setMessage(verificationStatus, "Enter your email above.", "error");
    return;
  }
  startResendCooldown();
  setMessage(verificationStatus, "Sending...");
  try {
    const response = await fetch("/api/auth/resend-verification", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ email }),
    });
    const data = await readApiResponse(response);
    if (response.status === 429) {
      setMessage(verificationStatus, "Too many requests, please wait a moment", "error");
      return;
    }
    if (!response.ok) {
      setMessage(verificationStatus, "Could not resend. Please try again.", "error");
      return;
    }
    setMessage(verificationStatus, data.message || "Verification email sent.", "success");
  } catch {
    setMessage(verificationStatus, "Could not resend. Please try again.", "error");
  }
}

function uploadSelectedDocuments(files) {
  // XHR exposes upload byte progress, which fetch does not provide here.
  if (!files.length || !accessToken) return;
  const unsupported = files.filter((file) => {
    const dot = file.name.lastIndexOf(".");
    return dot < 0 || !supportedDocumentExtensions.has(file.name.slice(dot).toLowerCase());
  });
  if (unsupported.length) {
    setMessage(
      documentMessage,
      `Unsupported file type: ${unsupported.map((file) => file.name).join(", ")}. Upload will be rejected and recorded as failed.`,
      "error",
    );
  }
  const formData = new FormData();
  files.forEach((file) => formData.append("files", file));
  const request = new XMLHttpRequest();
  request.open("POST", "/api/documents/upload");
  request.setRequestHeader("Authorization", `Bearer ${accessToken}`);
  addDocumentButton.disabled = true;
  uploadProgress.hidden = false;
  uploadProgress.value = 0;
  setMessage(documentMessage, `Uploading ${files.length} file${files.length === 1 ? "" : "s"}...`);
  request.upload.addEventListener("progress", (event) => {
    if (event.lengthComputable) {
      uploadProgress.value = Math.round((event.loaded / event.total) * 100);
      setMessage(documentMessage, `Uploading... ${uploadProgress.value}%`);
    }
  });
  request.addEventListener("load", () => {
    let data;
    try {
      data = JSON.parse(request.responseText);
    } catch {
      data = {};
    }
    if (request.status < 200 || request.status >= 300) {
      setMessage(documentMessage, data.detail || "Upload failed.", "error");
      refreshDocuments().catch((error) => setMessage(documentMessage, error.message, "error"));
      return;
    }
    const duplicates = data.documents.filter((item) => item.duplicate).length;
    setMessage(
      documentMessage,
      duplicates ? `${duplicates} duplicate file${duplicates === 1 ? "" : "s"} skipped; processing new uploads.` : "Upload complete. Documents are processing.",
      "success",
    );
    refreshDocuments().catch((error) => setMessage(documentMessage, error.message, "error"));
  });
  request.addEventListener("error", () => {
    setMessage(documentMessage, "Network error while uploading documents.", "error");
  });
  request.addEventListener("loadend", () => {
    addDocumentButton.disabled = false;
    uploadProgress.hidden = true;
    documentPicker.value = "";
  });
  request.send(formData);
}

authForm.addEventListener("submit", (event) => {
  event.preventDefault();
  authenticate(event.submitter?.dataset.authAction || "login");
});

verificationResend.addEventListener("click", resendVerification);
verificationBack.addEventListener("click", (event) => {
  event.preventDefault();
  showAuthForm();
});

addDocumentButton.addEventListener("click", () => documentPicker.click());
documentPicker.addEventListener("change", () => uploadSelectedDocuments([...documentPicker.files]));
configureDocumentPicker().catch((error) => {
  document.querySelector("#supported-document-types").textContent = error.message;
  setMessage(documentMessage, error.message, "error");
});
document.querySelector("#sign-out-button").addEventListener("click", () => setAuthenticated(null));
document.querySelector("#delete-account-button").addEventListener("click", deleteMyAccount);

if (accessToken) {
  fetch("/api/auth/me", { headers: authHeaders() })
    .then(async (response) => {
      const user = await response.json();
      if (!response.ok) throw new Error(user.detail || "Sign in again to continue.");
      setAuthenticated(user);
    })
    .catch((error) => {
      setAuthenticated(null);
      setMessage(authMessage, error.message, "error");
    });
} else {
  setAuthenticated(null);
}

function handleVerificationQuery() {
  const url = new URL(window.location.href);
  const verify = url.searchParams.get("verify");
  if (verify === "success") {
    setMessage(authMessage, "Email verified. You can now sign in.", "success");
  } else if (verify === "invalid") {
    showVerificationPanel(
      "This link is invalid or expired. Enter your email to get a new one.",
      "",
      { keepForm: true, showBack: false, kind: "error" },
    );
  }
  if (verify) {
    // Preserve unrelated query parameters while removing only the verification result.
    url.searchParams.delete("verify");
    history.replaceState({}, "", `${url.pathname}${url.search}${url.hash}`);
  }
}

handleVerificationQuery();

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
      headers: authHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({ message: cleanMessage, session_id: sessionId }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "The assistant could not answer.");
    addMessage("assistant", data.reply, data.sources || [], data.citations || []);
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
  localStorage.setItem(sessionStorageKey(), sessionId);
  sessionLabel.textContent = sessionId.slice(0, 8);
  renderWelcome();
  await refreshHistory();
}

clearButton.addEventListener("click", startNewChat);
topNewChatButton.addEventListener("click", startNewChat);
