/* ================================================
   RAG Console — Application Logic
   Wired to FastAPI backend at localhost:8000
   ================================================ */

const API_BASE = 'http://localhost:8000/api';

// ---- State ----
const state = {
    projects: [],
    currentProject: null,
    chats: JSON.parse(localStorage.getItem('rag_chats')) || {}, // Load from localStorage
    currentChat: null,
    currentView: 'chat', // 'chat' | 'pipeline-settings' | 'project-settings'
    citationOpen: false,
    uploadedFiles: [],
    ingesting: false,
    ingestProgress: 0,
    isGenerating: false,
};

// ---- DOM References ----
const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => document.querySelectorAll(sel);

// ---- Initialization ----
document.addEventListener('DOMContentLoaded', async () => {
    await loadProjects();
    updateProjectSelectors();
    renderProjectDropdown();
    renderSidebar();
    renderChatView();
    bindEvents();
    updateSliderProgress();
    
    // Load API key
    const savedKey = localStorage.getItem('gemini_api_key') || '';
    const apiKeyInput = $('#api-key-input');
    if (apiKeyInput) apiKeyInput.value = savedKey;
});

// ---- State Persistence ----
function saveChats() {
    localStorage.setItem('rag_chats', JSON.stringify(state.chats));
}

// ---- API Helpers ----

async function apiFetch(path, options = {}) {
    const url = `${API_BASE}${path}`;
    try {
        const res = await fetch(url, {
            headers: { 'Content-Type': 'application/json', ...options.headers },
            ...options,
        });
        if (!res.ok) {
            const err = await res.json().catch(() => ({ detail: res.statusText }));
            throw new Error(err.detail || `HTTP ${res.status}`);
        }
        if (res.status === 204) return null;
        return await res.json();
    } catch (e) {
        console.error(`API error (${path}):`, e);
        throw e;
    }
}

async function loadProjects() {
    try {
        const data = await apiFetch('/projects');
        state.projects = data.projects || [];
    } catch {
        state.projects = [];
    }

    if (state.projects.length === 0) {
        // Create a default project
        try {
            const newProj = await apiFetch('/projects', {
                method: 'POST',
                body: JSON.stringify({ name: 'Default_Project' }),
            });
            state.projects = [newProj];
        } catch {
            state.projects = [{ id: 'local', name: 'Default_Project' }];
        }
    }

    state.currentProject = state.projects[0];

    // Initialize chat storage per project
    state.projects.forEach(p => {
        if (!state.chats[p.id]) state.chats[p.id] = [];
    });
    saveChats();

    // Auto-create a first chat for the active project if empty
    if (!state.chats[state.currentProject.id]?.length) {
        createNewChat();
    }
    
    // Default to the first chat
    state.currentChat = state.chats[state.currentProject.id][0];
}

function createNewChat() {
    const pid = state.currentProject.id;
    if (!state.chats[pid]) state.chats[pid] = [];

    const chat = {
        id: 'chat_' + Date.now(),
        title: 'New Chat',
        date: 'today',
        time: new Date().toLocaleTimeString('en-GB'),
        messages: [],
    };
    state.chats[pid].unshift(chat);
    state.currentChat = chat;
    saveChats();
    return chat;
}

// ---- Render Functions ----

function updateProjectSelectors() {
    $$('.project-name').forEach(el => {
        el.textContent = state.currentProject ? state.currentProject.name : 'No Project';
    });
}

function renderProjectDropdown() {
    $$('.project-dropdown-menu').forEach(menu => {
        let html = '';
        state.projects.forEach(p => {
            html += `<div class="dropdown-item" data-id="${p.id}">${p.name}</div>`;
        });
        html += `<div class="dropdown-item dropdown-action" id="manage-project-btn">⇪ UPLOAD DOCS / MANAGE</div>`;
        html += `<div class="dropdown-item dropdown-action" id="create-new-project-btn">+ CREATE NEW PROJECT</div>`;
        menu.innerHTML = html;

        menu.querySelectorAll('.dropdown-item:not(.dropdown-action)').forEach(item => {
            item.addEventListener('click', (e) => {
                e.stopPropagation();
                const pid = item.dataset.id;
                const proj = state.projects.find(p => p.id === pid);
                if (proj) {
                    state.currentProject = proj;
                    updateProjectSelectors();
                    renderProjectDropdown();
                    renderSidebar();
                    renderChatView();
                    menu.classList.remove('show');
                    if(state.currentView === 'project-settings') {
                        loadExistingDocuments();
                    }
                }
            });
        });

        const manageBtn = menu.querySelector('#manage-project-btn');
        if(manageBtn) {
            manageBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                menu.classList.remove('show');
                switchView('project-settings');
            });
        }

        const createBtn = menu.querySelector('#create-new-project-btn');
        if(createBtn) {
            createBtn.addEventListener('click', async (e) => {
                e.stopPropagation();
                const name = prompt("Enter new project name:");
                if(name) {
                    try {
                        const newProj = await apiFetch('/projects', {
                            method: 'POST',
                            body: JSON.stringify({ name: name })
                        });
                        state.projects.push(newProj);
                        state.currentProject = newProj;
                        createNewChat();
                        updateProjectSelectors();
                        renderProjectDropdown();
                        renderSidebar();
                        renderChatView();
                        if(state.currentView === 'project-settings') loadExistingDocuments();
                    } catch(err) {
                        showToast("ERROR CREATING PROJECT");
                    }
                }
                menu.classList.remove('show');
            });
        }
    });
}

async function loadExistingDocuments() {
    const list = $('#existing-docs-list');
    if(!list || !state.currentProject) return;
    
    list.innerHTML = `<div class="existing-doc-item" style="opacity:0.5;"><span class="existing-doc-name">Loading...</span></div>`;
    
    try {
        const docs = await apiFetch(`/projects/${state.currentProject.id}/documents`);
        if(!docs || docs.length === 0) {
            list.innerHTML = `<div class="existing-doc-item" style="opacity:0.5;"><span class="existing-doc-name">No documents found.</span></div>`;
            return;
        }
        
        let html = '';
        docs.forEach(doc => {
            const isMd = doc.markdown_path ? ' (Parsed)' : '';
            html += `
                <div class="existing-doc-item">
                    <span class="existing-doc-name">
                        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
                            <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
                            <polyline points="14 2 14 8 20 8"/>
                        </svg>
                        ${doc.filename}
                    </span>
                    <span class="existing-doc-status">${doc.status}${isMd}</span>
                </div>
            `;
        });
        list.innerHTML = html;
    } catch(e) {
        list.innerHTML = `<div class="existing-doc-item" style="opacity:0.5;"><span class="existing-doc-name">Error loading documents.</span></div>`;
    }
}


function renderSidebar() {
    const container = $('#sidebar-chats');
    if (!state.currentProject) return;

    const projectChats = state.chats[state.currentProject.id] || [];

    // Group by date
    const groups = {};
    projectChats.forEach(chat => {
        const label = chat.date === 'today' ? 'TODAY' : 'YESTERDAY';
        if (!groups[label]) groups[label] = [];
        groups[label].push(chat);
    });

    let html = '';
    for (const [label, chats] of Object.entries(groups)) {
        html += `<div class="chat-date-group">`;
        html += `<div class="chat-date-label">${label}</div>`;
        chats.forEach(chat => {
            const isActive = state.currentChat && state.currentChat.id === chat.id;
            html += `
                <div class="chat-item ${isActive ? 'active' : ''}" data-chat-id="${chat.id}">
                    <span class="chat-item-title">${chat.title}</span>
                    ${chat.time ? `<span class="chat-item-time">${chat.time}</span>` : ''}
                </div>
            `;
        });
        html += `</div>`;
    }

    container.innerHTML = html;

    // Bind chat item clicks
    container.querySelectorAll('.chat-item').forEach(el => {
        el.addEventListener('click', () => {
            const chatId = el.dataset.chatId;
            const chat = projectChats.find(c => c.id === chatId);
            if (chat) {
                state.currentChat = chat;
                switchView('chat');
                renderSidebar();
                renderChatView();
                closeCitationPanel();
            }
        });
    });

    // Update project selector
    updateProjectSelectors();
}

function renderChatView() {
    if (!state.currentProject) return;

    // Update breadcrumb
    $('#breadcrumb-project').textContent = state.currentProject.name.toUpperCase();
    $('#breadcrumb-chat').textContent = 'chat';

    // Render messages
    const container = $('#chat-messages');

    if (!state.currentChat || state.currentChat.messages.length === 0) {
        container.innerHTML = `
            <div style="display:flex;align-items:center;justify-content:center;height:100%;opacity:0.3;font-family:var(--font-mono);font-size:13px;letter-spacing:2px;">
                ASK A QUESTION ABOUT YOUR DOCUMENTS
            </div>
        `;
        return;
    }

    let html = '';

    state.currentChat.messages.forEach(msg => {
        if (msg.role === 'user') {
            html += `
                <div class="message user">
                    <div class="message-content">${escapeHtml(msg.content)}</div>
                </div>
            `;
        } else {
            // Parse citations from content
            const processedContent = msg.content.replace(
                /<cite[^>]*data-ref="(\d+)"[^>]*>(\d+)<\/cite>/g,
                (match, ref, num) => {
                    const docMatch = match.match(/data-doc="([^"]*)"/);
                    const pageMatch = match.match(/data-page="([^"]*)"/);
                    const paraMatch = match.match(/data-para="([^"]*)"/);
                    const relMatch = match.match(/data-relevance="([^"]*)"/);
                    const textMatch = match.match(/data-text="([^"]*)"/);

                    return `<span class="citation-ref" 
                        data-doc="${docMatch ? docMatch[1] : ''}"
                        data-page="${pageMatch ? pageMatch[1] : ''}"
                        data-para="${paraMatch ? paraMatch[1] : ''}"
                        data-relevance="${relMatch ? relMatch[1] : ''}"
                        data-text="${textMatch ? textMatch[1] : ''}"
                    >${num}</span>`;
                }
            );

            html += `
                <div class="message assistant">
                    <div class="message-header">
                        <div class="ai-icon">
                            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
                                <polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"/>
                            </svg>
                        </div>
                    </div>
                    <div class="message-content">${processedContent}</div>
                </div>
            `;
        }
    });

    // Show typing indicator if generating
    if (state.isGenerating) {
        html += `
            <div class="message assistant" id="typing-indicator">
                <div class="message-header">
                    <div class="ai-icon">
                        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
                            <polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"/>
                        </svg>
                    </div>
                </div>
                <div class="message-content" style="opacity:0.5;font-family:var(--font-mono);letter-spacing:2px;">
                    RETRIEVING CONTEXT & GENERATING<span class="typing-dots">...</span>
                </div>
            </div>
        `;
    }

    container.innerHTML = html;

    // Scroll to bottom
    container.scrollTop = container.scrollHeight;

    // Bind citation clicks
    container.querySelectorAll('.citation-ref').forEach(el => {
        el.addEventListener('click', () => openCitationPanel(el));
    });
}

function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

function openCitationPanel(citationEl) {
    const doc = citationEl.dataset.doc || 'Document.pdf';
    const page = citationEl.dataset.page || '1';
    const para = citationEl.dataset.para || '1';
    const relevance = citationEl.dataset.relevance || '95';
    const text = citationEl.dataset.text || '';

    const ext = doc.split('.').pop().toUpperCase();
    const docType = ext === 'PDF' ? 'PDF DOCUMENT' : ext + ' DOCUMENT';

    $('#citation-doc-name').textContent = doc;
    $('#citation-doc-location').textContent = `PAGE ${page}, PARAGRAPH ${para}`;
    $('#citation-relevance').innerHTML = `
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/>
            <polyline points="22 4 12 14.01 9 11.01"/>
        </svg>
        ${relevance}% RELEVANCE
    `;
    $('#citation-doctype').textContent = docType;

    let sourceText = `"${text}"`;
    sourceText = sourceText.replace(
        /(\d+%\s+increase\s+in\s+[\w\s]+)/gi,
        '<mark>$1</mark>'
    );

    $('#citation-source-text').innerHTML = sourceText;
    $('#citation-panel').classList.add('open');
    state.citationOpen = true;
}

function closeCitationPanel() {
    $('#citation-panel').classList.remove('open');
    state.citationOpen = false;
}

function switchView(viewName) {
    state.currentView = viewName;
    $$('.view').forEach(v => v.classList.remove('active'));

    switch (viewName) {
        case 'chat':
            $('#view-chat').classList.add('active');
            break;
        case 'pipeline-settings':
            $('#view-pipeline-settings').classList.add('active');
            break;
        case 'project-settings':
            $('#view-project-settings').classList.add('active');
            loadExistingDocuments();
            break;
    }
}

function showToast(message) {
    let toast = $('.toast');
    if (!toast) {
        toast = document.createElement('div');
        toast.className = 'toast';
        document.body.appendChild(toast);
    }
    toast.textContent = message;
    toast.classList.add('show');
    setTimeout(() => toast.classList.remove('show'), 2500);
}

function updateSliderProgress() {
    const slider = $('#topk-slider');
    if (!slider) return;
    const val = slider.value;
    const min = slider.min;
    const max = slider.max;
    const percent = ((val - min) / (max - min)) * 100;
    slider.style.setProperty('--slider-progress', percent + '%');
    $('#topk-value').textContent = `K=${val}`;
}

function renderUploadedFiles() {
    const container = $('#uploaded-files');
    if (!state.uploadedFiles.length) {
        container.innerHTML = '';
        return;
    }

    let html = '';
    state.uploadedFiles.forEach((file, idx) => {
        const sizeKB = (file.size / 1024).toFixed(1);
        html += `
            <div class="uploaded-file-item">
                <span class="uploaded-file-name">
                    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
                        <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
                        <polyline points="14 2 14 8 20 8"/>
                    </svg>
                    ${file.name}
                </span>
                <span class="uploaded-file-size">${sizeKB} KB</span>
                <button class="uploaded-file-remove" data-idx="${idx}" title="Remove">&times;</button>
            </div>
        `;
    });
    container.innerHTML = html;

    container.querySelectorAll('.uploaded-file-remove').forEach(btn => {
        btn.addEventListener('click', () => {
            const idx = parseInt(btn.dataset.idx);
            state.uploadedFiles.splice(idx, 1);
            renderUploadedFiles();
        });
    });
}

// ── Real Document Upload + Ingestion ─────────────────

async function uploadAndIngest(files) {
    if (!state.currentProject || !files.length) return;

    const progressEl = $('#ingestion-progress');
    progressEl.classList.add('active');
    state.ingesting = true;
    state.ingestProgress = 0;
    $('#progress-percent').textContent = '0%';
    $('#progress-bar-fill').style.width = '0%';

    for (const file of files) {
        try {
            // Upload via API
            const formData = new FormData();
            formData.append('file', file);
            // Gemini key for knowledge-graph extraction during ingestion
            const graphKey = localStorage.getItem('gemini_api_key') || '';
            if (graphKey) formData.append('api_key', graphKey);

            const uploadRes = await fetch(
                `${API_BASE}/projects/${state.currentProject.id}/documents`,
                { method: 'POST', body: formData }
            );

            if (!uploadRes.ok) {
                const err = await uploadRes.json().catch(() => ({}));
                showToast(`UPLOAD FAILED: ${err.detail || 'Unknown error'}`);
                continue;
            }

            const uploadData = await uploadRes.json();
            const jobId = uploadData.job.id;

            showToast(`UPLOADED: ${file.name}`);

            // Poll ingestion progress
            await pollIngestion(jobId);

        } catch (e) {
            console.error('Upload error:', e);
            showToast(`ERROR: ${e.message}`);
        }
    }

    progressEl.classList.remove('active');
    state.ingesting = false;
    loadExistingDocuments();
}

async function pollIngestion(jobId) {
    return new Promise((resolve) => {
        const interval = setInterval(async () => {
            try {
                const job = await apiFetch(`/ingestion/${jobId}/status`);

                state.ingestProgress = job.progress || 0;
                $('#progress-percent').textContent = Math.round(state.ingestProgress) + '%';
                $('#progress-bar-fill').style.width = state.ingestProgress + '%';

                if (job.status === 'completed') {
                    clearInterval(interval);
                    showToast('INGESTION COMPLETE');
                    resolve();
                } else if (job.status === 'failed') {
                    clearInterval(interval);
                    showToast(`INGESTION FAILED: ${job.error_message}`);
                    resolve();
                }
            } catch {
                clearInterval(interval);
                resolve();
            }
        }, 2000);
    });
}

// ── Send Message to RAG Backend ──────────────────────

async function sendMessageToBackend(text) {
    if (!state.currentProject || !state.currentChat) return;

    // Add user message
    state.currentChat.messages.push({ role: 'user', content: text });

    // Update chat title from first message
    if (state.currentChat.messages.length === 1) {
        state.currentChat.title = text.length > 50 ? text.slice(0, 47) + '...' : text;
        renderSidebar();
    }

    state.isGenerating = true;
    saveChats();
    renderChatView();

    try {
        // Build history (exclude current message)
        const history = state.currentChat.messages
            .slice(0, -1)
            .map(m => ({ role: m.role, content: m.content }));

        // Get top-K from slider
        const topKSlider = $('#topk-slider');
        const topK = topKSlider ? parseInt(topKSlider.value) : 5;

        const apiKey = localStorage.getItem('gemini_api_key') || '';

        const result = await apiFetch(`/projects/${state.currentProject.id}/chat`, {
            method: 'POST',
            body: JSON.stringify({
                message: text,
                top_k: topK,
                include_images: true,
                history: history,
                api_key: apiKey
            }),
        });

        // The answer from Gemini — add it to chat
        state.currentChat.messages.push({
            role: 'assistant',
            content: result.answer,
            citations: result.citations,
        });
        saveChats();

    } catch (e) {
        console.error('Chat error:', e);
        state.currentChat.messages.push({
            role: 'assistant',
            content: `⚠ Error: ${e.message}. Make sure your GEMINI_API_KEY is set and documents are uploaded.`,
        });
        saveChats();
    }

    state.isGenerating = false;
    renderChatView();
    renderSidebar();
}


// ---- Event Bindings ----

function bindEvents() {
    // Citation close
    $('#citation-close-btn').addEventListener('click', closeCitationPanel);

    // Settings button -> Pipeline Settings
    $('#sidebar-settings-btn').addEventListener('click', () => {
        switchView('pipeline-settings');
        closeCitationPanel();
    });

    // Chat send — wired to real backend
    const chatInput = $('#chat-input');
    const chatSendBtn = $('#chat-send-btn');

    function sendMessage() {
        const text = chatInput.value.trim();
        if (!text || state.isGenerating) return;
        chatInput.value = '';
        sendMessageToBackend(text);
    }

    chatSendBtn.addEventListener('click', sendMessage);
    chatInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            sendMessage();
        }
    });

    // New chat button
    const newChatBtn = $('#new-chat-btn');
    if (newChatBtn) {
        newChatBtn.addEventListener('click', () => {
            createNewChat();
            renderSidebar();
            renderChatView();
        });
    }

    // Top-K slider
    $('#topk-slider').addEventListener('input', updateSliderProgress);

    // Pipeline settings back
    $('#pipeline-back-btn').addEventListener('click', () => {
        switchView('chat');
    });

    // Chat back button
    $('#chat-back-btn').addEventListener('click', () => {
        switchView('pipeline-settings');
    });

    // Project settings back
    $('#project-settings-back-btn').addEventListener('click', () => {
        switchView('chat');
    });

    // Project settings close [X]
    $('#project-settings-close').addEventListener('click', () => {
        switchView('chat');
    });

    // File upload zone — wired to real upload
    const uploadZone = $('#file-upload-zone');
    const fileInput = $('#file-input');

    uploadZone.addEventListener('click', () => fileInput.click());

    uploadZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadZone.classList.add('drag-over');
    });

    uploadZone.addEventListener('dragleave', () => {
        uploadZone.classList.remove('drag-over');
    });

    uploadZone.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadZone.classList.remove('drag-over');
        const files = Array.from(e.dataTransfer.files).filter(f => f.type === 'application/pdf');
        state.uploadedFiles.push(...files);
        renderUploadedFiles();
        if (files.length) uploadAndIngest(files);
    });

    fileInput.addEventListener('change', () => {
        const files = Array.from(fileInput.files);
        state.uploadedFiles.push(...files);
        renderUploadedFiles();
        if (files.length) uploadAndIngest(files);
        fileInput.value = '';
    });

    // Save config button (Pipeline Settings)
    $('#btn-save-config').addEventListener('click', () => {
        const apiKeyInput = $('#api-key-input');
        if (apiKeyInput) {
            localStorage.setItem('gemini_api_key', apiKeyInput.value.trim());
        }
        showToast('CONFIGURATION SAVED');
    });

    // Cancel button (project settings)
    $('#btn-cancel').addEventListener('click', () => {
        switchView('chat');
    });

    // Save settings button
    $('#btn-save-settings').addEventListener('click', () => {
        showToast('SETTINGS SAVED');
        setTimeout(() => switchView('chat'), 600);
    });

    // Dropdown toggle and project settings navigation
    $$('.project-selector').forEach(el => {
        el.addEventListener('click', (e) => {
            e.stopPropagation();
            const menu = el.nextElementSibling;
            if(menu && menu.classList.contains('project-dropdown-menu')) {
                $$('.project-dropdown-menu').forEach(m => {
                    if(m !== menu) m.classList.remove('show');
                });
                menu.classList.toggle('show');
            } else {
                // If it doesn't have a dropdown, just act as a settings button
                switchView('project-settings');
            }
        });
    });

    document.addEventListener('click', () => {
        $$('.project-dropdown-menu').forEach(m => m.classList.remove('show'));
    });
}
