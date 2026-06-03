/**
 * DocChat — Persistent PDF Conversation Frontend (v3)
 *
 * Architecture:
 *  - state.conversationId is always restored from localStorage on load
 *  - All messages are stored in DB; UI loads them via GET /api/conversations/<id>
 *  - Switching conversations restores all messages + docs without any data loss
 *  - Upload goes to /api/conversations/<id>/upload
 *  - Chat goes to /api/conversations/<id>/chat
 *  - History is read from DB on the backend; we don't send it from the client
 */

// ── State ───────────────────────────────────────────────────
const state = {
    conversationId: null,       // Current conversation ID (persisted in localStorage)
    conversationTitle: "New Conversation",
    conversations: [],          // Sidebar list
    convDocuments: [],          // Docs in current conversation
    globalDocuments: [],        // Permanent KB docs
    isProcessing: false,        // File upload in progress
    isChatting: false,          // Awaiting LLM response
    debugMode: false,
    docsPanelOpen: true,        // Right docs panel visibility
};

// ── DOM refs ────────────────────────────────────────────────
const $ = (sel) => document.querySelector(sel);
const conversationsList = $("#conversationsList");
const newChatBtn        = $("#newChatBtn");
const welcomeNewBtn     = $("#welcomeNewBtn");
const welcomeScreen     = $("#welcomeScreen");
const convView          = $("#convView");
const convTitle         = $("#convTitle");
const mobileTitle       = $("#mobileTitle");
const renameBtn         = $("#renameBtn");
const docCountBadge     = $("#docCountBadge");
const chatMessages      = $("#chatMessages");
const chatInput         = $("#chatInput");
const sendBtn           = $("#sendBtn");
const docsToggleBtn     = $("#docsToggleBtn");
const closeDocsBtn      = $("#closeDocsBtn");
const docsPanel         = $("#docsPanel");
const dropzone          = $("#dropzone");
const fileInput         = $("#fileInput");
const uploadProgress    = $("#uploadProgress");
const progressFill      = $("#progressFill");
const progressText      = $("#progressText");
const convDocsList      = $("#convDocsList");
const globalDocsList    = $("#globalDocsList");
const debugCheckbox     = $("#debugCheckbox");
const sidebar           = $("#sidebar");
const toastContainer    = $("#toastContainer");

// ── Initialise ───────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", async () => {
    setupChat();
    setupDropzone();
    setupMobileSidebar();
    setupDebugToggle();
    setupDocsPanel();

    // Load conversation list
    await loadConversationList();
    await loadGlobalDocuments();

    // Restore last active conversation from localStorage
    const lastId = localStorage.getItem("lastConversationId");
    if (lastId) {
        const exists = state.conversations.find(c => c.id === lastId);
        if (exists) {
            await openConversation(lastId);
            return;
        }
    }
    showWelcome();
});

// ── Welcome ──────────────────────────────────────────────────
function showWelcome() {
    welcomeScreen.style.display = "flex";
    convView.style.display = "none";
    state.conversationId = null;
    localStorage.removeItem("lastConversationId");
}

function showConvView() {
    welcomeScreen.style.display = "none";
    convView.style.display = "flex";
}

// ── Conversation List ────────────────────────────────────────
async function loadConversationList() {
    try {
        const res  = await fetch("/api/conversations");
        const data = await res.json();
        state.conversations = data.conversations || [];
        renderConversationList();
    } catch (e) {
        console.error("Failed to load conversations:", e);
    }
}

function renderConversationList() {
    if (state.conversations.length === 0) {
        conversationsList.innerHTML = '<p class="empty-state">No conversations yet</p>';
        return;
    }
    conversationsList.innerHTML = state.conversations.map(conv => {
        const isActive = conv.id === state.conversationId;
        const date = new Date(conv.updated_at).toLocaleDateString(undefined, {
            month: "short", day: "numeric"
        });
        const count = conv.message_count || 0;
        return `
        <div class="conv-item ${isActive ? "active" : ""}"
             data-id="${conv.id}"
             onclick="openConversation('${conv.id}')">
            <div class="conv-item-body">
                <div class="conv-item-title">${escapeHtml(conv.title)}</div>
                <div class="conv-item-meta">${date} · ${count} msg${count !== 1 ? "s" : ""}</div>
            </div>
            <button class="conv-delete-btn"
                    onclick="event.stopPropagation(); deleteConversation('${conv.id}')"
                    title="Delete conversation">
                <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                    <polyline points="3 6 5 6 21 6"/>
                    <path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/>
                </svg>
            </button>
        </div>`;
    }).join("");
}

// ── Open / Create Conversations ──────────────────────────────
async function openConversation(convId) {
    try {
        const res  = await fetch(`/api/conversations/${convId}`);
        if (!res.ok) { showToast("Conversation not found", "error"); return; }
        const conv = await res.json();

        state.conversationId = convId;
        state.conversationTitle = conv.title;
        state.convDocuments = conv.documents || [];
        localStorage.setItem("lastConversationId", convId);

        // Update UI
        convTitle.textContent = conv.title;
        mobileTitle.textContent = conv.title;
        docCountBadge.textContent = state.convDocuments.length;

        showConvView();
        renderConvDocs();

        // Render stored messages
        chatMessages.innerHTML = "";
        if (conv.messages.length === 0) {
            addSystemMessage("Conversation ready. Upload a PDF or start asking questions.");
        } else {
            for (const msg of conv.messages) {
                addMessage(msg.role, msg.content, msg.sources, msg.confidence, null, false);
            }
        }
        scrollToBottom();

        // Refresh sidebar highlight
        renderConversationList();
        closeMobileSidebar();
    } catch (e) {
        console.error("Failed to open conversation:", e);
        showToast("Failed to load conversation", "error");
    }
}

async function createNewConversation() {
    try {
        const res  = await fetch("/api/conversations", { method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ title: "New Conversation" }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error);

        // Reload list then open
        await loadConversationList();
        await openConversation(data.conversation.id);
        showToast("New conversation started", "success");
    } catch (e) {
        showToast(`Failed to create conversation: ${e.message}`, "error");
    }
}

async function deleteConversation(convId) {
    if (!confirm("Delete this conversation and all its data? This cannot be undone.")) return;
    try {
        const res  = await fetch(`/api/conversations/${convId}`, { method: "DELETE" });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error);
        showToast(data.message, "success");
        if (state.conversationId === convId) {
            showWelcome();
            state.convDocuments = [];
            renderConvDocs();
        }
        await loadConversationList();
    } catch (e) {
        showToast(`Delete failed: ${e.message}`, "error");
    }
}

// ── Rename ───────────────────────────────────────────────────
renameBtn.addEventListener("click", async () => {
    const current = state.conversationTitle;
    const newTitle = prompt("Rename conversation:", current);
    if (!newTitle || newTitle.trim() === current) return;
    try {
        const res = await fetch(`/api/conversations/${state.conversationId}/title`, {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ title: newTitle.trim() }),
        });
        if (!res.ok) throw new Error("Rename failed");
        state.conversationTitle = newTitle.trim();
        convTitle.textContent = newTitle.trim();
        mobileTitle.textContent = newTitle.trim();
        await loadConversationList();
        showToast("Conversation renamed", "success");
    } catch (e) {
        showToast(e.message, "error");
    }
});

// ── Buttons ──────────────────────────────────────────────────
newChatBtn.addEventListener("click", createNewConversation);
welcomeNewBtn.addEventListener("click", createNewConversation);

// ── Documents Panel ──────────────────────────────────────────
function setupDocsPanel() {
    docsToggleBtn.addEventListener("click", () => {
        state.docsPanelOpen = !state.docsPanelOpen;
        docsPanel.classList.toggle("open", state.docsPanelOpen);
    });
    closeDocsBtn.addEventListener("click", () => {
        state.docsPanelOpen = false;
        docsPanel.classList.remove("open");
    });
    $("#mobileDocsBtn")?.addEventListener("click", () => {
        state.docsPanelOpen = true;
        docsPanel.classList.add("open");
    });
    // Docs panel open by default on desktop
    docsPanel.classList.add("open");
}

function renderConvDocs() {
    const docs = state.convDocuments;
    docCountBadge.textContent = docs.length;
    if (docs.length === 0) {
        convDocsList.innerHTML = '<p class="empty-state">No files uploaded yet</p>';
        return;
    }
    convDocsList.innerHTML = docs.map(doc => {
        const kb = (doc.file_size / 1024).toFixed(0);
        const statusIcon = doc.processing_status === "processed" ? "✓" :
                           doc.processing_status === "failed"    ? "✗" : "⏳";
        return `
        <div class="doc-item" data-doc-id="${doc.id}">
            <div class="doc-icon">
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                    <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
                    <polyline points="14 2 14 8 20 8"/>
                </svg>
            </div>
            <div class="doc-info">
                <div class="doc-name" title="${doc.filename}">${doc.filename}</div>
                <div class="doc-meta">${doc.page_count || "?"} pages · ${kb} KB
                    <span class="doc-status ${doc.processing_status}">${statusIcon}</span>
                </div>
            </div>
            <button class="doc-delete"
                    onclick="deleteConvDocument(${doc.id})"
                    title="Remove from conversation">
                <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                    <line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/>
                </svg>
            </button>
        </div>`;
    }).join("");
}

async function deleteConvDocument(convDocId) {
    if (!confirm("Remove this document from the conversation?")) return;
    try {
        const res = await fetch(
            `/api/conversations/${state.conversationId}/documents/${convDocId}`,
            { method: "DELETE" }
        );
        const data = await res.json();
        if (!res.ok) throw new Error(data.error);
        state.convDocuments = state.convDocuments.filter(d => d.id !== convDocId);
        renderConvDocs();
        showToast("Document removed", "success");
    } catch (e) {
        showToast(`Failed: ${e.message}`, "error");
    }
}

// ── Global KB Documents ──────────────────────────────────────
async function loadGlobalDocuments() {
    try {
        const res  = await fetch("/api/documents");
        const data = await res.json();
        state.globalDocuments = data.documents || [];
        renderGlobalDocs();
    } catch (e) {
        console.error("Failed to load global docs:", e);
    }
}

function renderGlobalDocs() {
    const docs = state.globalDocuments;
    if (docs.length === 0) {
        globalDocsList.innerHTML = '<p class="empty-state-sm">No global documents</p>';
        return;
    }
    globalDocsList.innerHTML = docs.map(doc => {
        const kb = doc.file_size ? (doc.file_size / 1024).toFixed(0) : "?";
        return `
        <div class="global-doc-item">
            <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
                <polyline points="14 2 14 8 20 8"/>
            </svg>
            <span title="${doc.filename}">${doc.filename}</span>
            <span class="global-doc-meta">${doc.page_count || "?"}p · ${kb}KB</span>
        </div>`;
    }).join("");
}

// ── Dropzone / Upload ────────────────────────────────────────
function setupDropzone() {
    dropzone.addEventListener("click", () => fileInput.click());
    dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.classList.add("drag-over"); });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("drag-over"));
    dropzone.addEventListener("drop", (e) => {
        e.preventDefault(); dropzone.classList.remove("drag-over");
        const file = e.dataTransfer.files[0];
        if (file) uploadFile(file);
    });
    fileInput.addEventListener("change", () => {
        const file = fileInput.files[0];
        if (file) uploadFile(file);
        fileInput.value = "";
    });
}

async function uploadFile(file) {
    if (!file.name.toLowerCase().endsWith(".pdf")) {
        showToast("Only PDF files are allowed", "error"); return;
    }
    if (file.size > 3 * 1024 * 1024) {
        showToast("File too large. Maximum size is 3 MB.", "error"); return;
    }
    if (state.isProcessing) {
        showToast("Already processing a file. Please wait.", "error"); return;
    }

    // If no active conversation, create one first
    if (!state.conversationId) {
        await createNewConversation();
        if (!state.conversationId) return; // failed
    }

    state.isProcessing = true;
    uploadProgress.style.display = "block";
    progressFill.style.width = "0%";
    progressText.textContent = "Uploading…";

    let progress = 0;
    const iv = setInterval(() => {
        if (progress < 85) { progress += Math.random() * 7; progressFill.style.width = `${Math.min(progress, 85)}%`; }
    }, 400);

    const formData = new FormData();
    formData.append("file", file);

    try {
        progressText.textContent = "Extracting text, running OCR & embedding…";
        const res  = await fetch(`/api/conversations/${state.conversationId}/upload`, {
            method: "POST", body: formData
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "Upload failed");

        clearInterval(iv);
        progressFill.style.width = "100%";
        progressText.textContent = "Ready!";

        if (data.already_exists) {
            showToast(`"${data.document.filename}" already uploaded to this conversation`, "info");
        } else {
            showToast(
                `"${data.document.filename}" — ${data.document.page_count} pages, ` +
                `${data.document.total_chunks} chunks, ${data.document.embeddings} embeddings`,
                "success"
            );
        }

        // Reload conversation docs (don't clear chat!)
        const convData = await (await fetch(`/api/conversations/${state.conversationId}`)).json();
        state.convDocuments = convData.documents || [];
        renderConvDocs();

        // Auto-rename conversation based on first doc if still "New Conversation"
        if (state.conversationTitle === "New Conversation" && !data.already_exists) {
            const newTitle = file.name.replace(/\.pdf$/i, "");
            await fetch(`/api/conversations/${state.conversationId}/title`, {
                method: "PATCH",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ title: newTitle }),
            });
            state.conversationTitle = newTitle;
            convTitle.textContent = newTitle;
            mobileTitle.textContent = newTitle;
            await loadConversationList();
        }

        setTimeout(() => { uploadProgress.style.display = "none"; }, 1500);
    } catch (err) {
        clearInterval(iv);
        progressFill.style.width = "0%";
        progressText.textContent = "Failed";
        showToast(err.message, "error");
        setTimeout(() => { uploadProgress.style.display = "none"; }, 2000);
    } finally {
        state.isProcessing = false;
    }
}

// ── Chat ─────────────────────────────────────────────────────
function setupChat() {
    sendBtn.addEventListener("click", sendMessage);
    chatInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); sendMessage(); }
    });
    chatInput.addEventListener("input", () => {
        chatInput.style.height = "auto";
        chatInput.style.height = Math.min(chatInput.scrollHeight, 120) + "px";
    });
}

async function sendMessage() {
    const query = chatInput.value.trim();
    if (!query || state.isChatting) return;

    // If no active conversation, create one first
    if (!state.conversationId) {
        await createNewConversation();
        if (!state.conversationId) return;
    }

    state.isChatting = true;
    sendBtn.disabled = true;
    chatInput.value = "";
    chatInput.style.height = "auto";

    addMessage("user", query, null, null, null, false);
    const typingEl = addTypingIndicator();

    try {
        const res = await fetch(`/api/conversations/${state.conversationId}/chat`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ query, debug: state.debugMode }),
        });
        const data = await res.json();
        typingEl.remove();
        if (!res.ok) throw new Error(data.error || "Failed to get response");

        addMessage("assistant", data.answer, data.sources, data.confidence, data.debug, false);

        // Refresh conv list (message count updated)
        await loadConversationList();
    } catch (err) {
        typingEl.remove();
        addMessage("assistant", `⚠️ Error: ${err.message}`, null, null, null, false);
        showToast(err.message, "error");
    } finally {
        state.isChatting = false;
        sendBtn.disabled = false;
        chatInput.focus();
    }
}

// ── Message Rendering ────────────────────────────────────────
function addMessage(role, content, sources = null, confidence = null,
                    debug = null, scroll = true) {
    const el = document.createElement("div");
    el.className = `message ${role}`;

    const avatarLabel = role === "user" ? "U" :
        `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <path d="M12 2a4 4 0 0 1 4 4v2a4 4 0 0 1-8 0V6a4 4 0 0 1 4-4z"/>
            <path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/>
         </svg>`;

    let html = `<div class="message-avatar">${avatarLabel}</div><div class="message-content">`;

    if (role === "assistant" && confidence) html += renderConfidenceBadge(confidence);
    html += renderMarkdown(content);
    if (role === "assistant" && sources && sources.length > 0) html += renderCitations(sources);
    if (role === "assistant" && debug) html += renderDebugPanel(debug);

    html += "</div>";
    el.innerHTML = html;
    chatMessages.appendChild(el);
    if (scroll) scrollToBottom();
    return el;
}

function addSystemMessage(content) {
    const el = document.createElement("div");
    el.className = "system-message";
    el.innerHTML = renderMarkdown(content);
    chatMessages.appendChild(el);
    scrollToBottom();
}

function addTypingIndicator() {
    const el = document.createElement("div");
    el.className = "message assistant";
    el.innerHTML = `
        <div class="message-avatar">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                <path d="M12 2a4 4 0 0 1 4 4v2a4 4 0 0 1-8 0V6a4 4 0 0 1 4-4z"/>
                <path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/>
            </svg>
        </div>
        <div class="message-content">
            <div class="typing-indicator">
                <div class="typing-dot"></div><div class="typing-dot"></div><div class="typing-dot"></div>
            </div>
        </div>`;
    chatMessages.appendChild(el);
    scrollToBottom();
    return el;
}

function scrollToBottom() {
    requestAnimationFrame(() => { chatMessages.scrollTop = chatMessages.scrollHeight; });
}

// ── UI Sub-renders ───────────────────────────────────────────
function renderConfidenceBadge(confidence) {
    if (!confidence) return "";
    const level = confidence.level || "Medium";
    const score = confidence.score != null ? (confidence.score * 100).toFixed(0) : "?";
    return `<span class="confidence-badge ${level.toLowerCase()}" title="${confidence.explanation || ''}">${level} (${score}%)</span>`;
}

function renderCitations(sources) {
    if (!sources || sources.length === 0) return "";
    let html = '<div class="citations-block"><div class="citations-title">📑 Sources</div>';
    for (const s of sources) {
        const section = s.section ? ` — ${s.section}` : "";
        const layer   = s._source_layer ? ` [${s._source_layer}]` : "";
        html += `<div class="citation-item">[${s.index}] ${s.filename} — Page ${s.page}${section} (${s.chunk_type})${layer}</div>`;
    }
    return html + "</div>";
}

function renderDebugPanel(debug) {
    if (!debug) return "";
    return `<details class="debug-panel">
        <summary class="debug-summary">🔧 Debug Info</summary>
        <div class="debug-content"><pre>${JSON.stringify(debug, null, 2)}</pre></div>
    </details>`;
}

// ── Markdown ─────────────────────────────────────────────────
function renderMarkdown(text) {
    if (!text) return "";
    let h = escapeHtml(text);
    h = h.replace(/```(\w*)\n([\s\S]*?)```/g, (_, lang, code) => `<pre><code>${code.trim()}</code></pre>`);
    h = h.replace(/`([^`]+)`/g, "<code>$1</code>");
    h = h.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
    h = h.replace(/\*(.+?)\*/g, "<em>$1</em>");
    h = h.replace(/^### (.+)$/gm, "<h4>$1</h4>");
    h = h.replace(/^## (.+)$/gm,  "<h3>$1</h3>");
    h = renderMarkdownTables(h);
    h = h.replace(/^[-*] (.+)$/gm, "<li>$1</li>");
    h = h.replace(/(<li>.*<\/li>)/s, "<ul>$1</ul>");
    h = h.replace(/^\d+\. (.+)$/gm, "<li>$1</li>");
    h = h.replace(/\n\n+/g, "</p><p>");
    h = h.replace(/\n/g, "<br>");
    h = `<p>${h}</p>`;
    h = h.replace(/<p>\s*<\/p>/g, "");
    h = h.replace(/<p>\s*(<h[34]>)/g, "$1").replace(/(<\/h[34]>)\s*<\/p>/g, "$1");
    h = h.replace(/<p>\s*(<pre>)/g, "$1").replace(/(<\/pre>)\s*<\/p>/g, "$1");
    h = h.replace(/<p>\s*(<table>)/g, "$1").replace(/(<\/table>)\s*<\/p>/g, "$1");
    h = h.replace(/<p>\s*(<ul>)/g, "$1").replace(/(<\/ul>)\s*<\/p>/g, "$1");
    return h;
}

function renderMarkdownTables(html) {
    return html.replace(/(\|.+\|[\r\n]+\|[\s\-\|:]+\|[\r\n]+(?:\|.+\|[\r\n]*)+)/g, tableBlock => {
        const lines = tableBlock.trim().split("\n").filter(l => l.trim());
        if (lines.length < 2) return tableBlock;
        const headers  = lines[0].split("|").filter(c => c.trim()).map(c => `<th>${c.trim()}</th>`);
        const bodyRows = lines.slice(2).map(line => {
            const cells = line.split("|").filter(c => c.trim() !== "" || c.includes(" ")).map(c => `<td>${c.trim()}</td>`);
            return `<tr>${cells.join("")}</tr>`;
        });
        return `<table><thead><tr>${headers.join("")}</tr></thead><tbody>${bodyRows.join("")}</tbody></table>`;
    });
}

function escapeHtml(text) {
    const div = document.createElement("div");
    div.textContent = text;
    return div.innerHTML;
}

// ── Toast ────────────────────────────────────────────────────
function showToast(message, type = "info") {
    const toast = document.createElement("div");
    toast.className = `toast ${type}`;
    toast.textContent = message;
    toastContainer.appendChild(toast);
    setTimeout(() => toast.remove(), 4500);
}

// ── Debug Toggle ─────────────────────────────────────────────
function setupDebugToggle() {
    if (debugCheckbox) {
        debugCheckbox.addEventListener("change", () => {
            state.debugMode = debugCheckbox.checked;
            showToast(state.debugMode ? "Debug mode enabled" : "Debug mode disabled", "info");
        });
    }
}

// ── Mobile Sidebar ───────────────────────────────────────────
function setupMobileSidebar() {
    const overlay = document.createElement("div");
    overlay.className = "sidebar-overlay";
    overlay.id = "sidebarOverlay";
    document.body.appendChild(overlay);
    $("#menuBtn")?.addEventListener("click", () => {
        sidebar.classList.toggle("open");
        overlay.classList.toggle("visible");
    });
    overlay.addEventListener("click", closeMobileSidebar);
}

function closeMobileSidebar() {
    sidebar.classList.remove("open");
    document.getElementById("sidebarOverlay")?.classList.remove("visible");
}
