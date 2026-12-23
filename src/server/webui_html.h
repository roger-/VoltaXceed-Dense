#pragma once
// Modern Zero-CDN Bilingual (KO / EN) Browser WebUI for VoltaXceed-Dense (`vxd serve`).
// Split into <8 KB chunks to stay well under MSVC C2026 (16,380-byte raw string literal limit).
#include <string>
#include <string_view>

namespace axd::server {

inline const std::string& webui_playground_html() {
  static const std::string html = []() {
    static constexpr std::string_view kPart1 = R"HTML(<!doctype html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover"/>
<title>VoltaXceed-Dense WebUI</title>
<style>
:root{
  --bg:#0b0f17;--bg2:#101623;--panel:#131b2b;--panel2:#192338;--border:#24324c;
  --txt:#e6edf7;--muted:#8fa2bf;--acc:#38bdf8;--acc2:#2563eb;--ok:#22c55e;--warn:#f59e0b;--err:#ef4444;
  --code-bg:#0a0f19;--user-bg:#172554;--user-bd:#1e3a8a;--shadow:0 6px 24px rgba(0,0,0,.35);
}
[data-theme="light"]{
  --bg:#f4f7fb;--bg2:#eaf0f8;--panel:#ffffff;--panel2:#f1f5f9;--border:#d5dfed;
  --txt:#0f172a;--muted:#52637d;--acc:#0284c7;--acc2:#2563eb;--ok:#16a34a;--warn:#d97706;--err:#dc2626;
  --code-bg:#f8fafc;--user-bg:#dbeafe;--user-bd:#93c5fd;--shadow:0 4px 18px rgba(15,23,42,.08);
}
*{box-sizing:border-box}
html,body{margin:0;padding:0;height:100dvh;background:var(--bg);color:var(--txt);font:14px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Noto Sans KR",sans-serif;overflow:hidden}
.app{display:flex;height:100dvh;width:100%}
.sidebar{width:260px;background:var(--panel);border-right:1px solid var(--border);display:flex;flex-direction:column;flex-shrink:0;transition:transform .2s ease}
.side-top{padding:12px;border-bottom:1px solid var(--border);display:flex;gap:8px;align-items:center}
.chat-list{flex:1;overflow-y:auto;padding:8px;display:flex;flex-direction:column;gap:4px}
.chat-item{display:flex;align-items:center;justify-content:space-between;gap:6px;padding:8px 10px;border-radius:8px;cursor:pointer;border:1px solid transparent;font-size:13px;color:var(--txt)}
.chat-item:hover{background:var(--panel2)}
.chat-item.active{background:var(--panel2);border-color:var(--acc)}
.chat-title{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.chat-del{background:none;border:none;color:var(--muted);padding:2px 5px;border-radius:4px;font-size:13px;cursor:pointer}
.chat-del:hover{color:var(--err);background:rgba(239,68,68,.12)}
.side-foot{padding:10px 12px;border-top:1px solid var(--border);display:flex;gap:6px;flex-wrap:wrap}
.main{flex:1;display:flex;flex-direction:column;min-width:0;height:100dvh}
header{padding:10px 16px;background:var(--panel);border-bottom:1px solid var(--border);display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
.hdr-left,.hdr-right{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.brand{font-weight:700;font-size:15px;letter-spacing:-.2px}
.pill{font-size:11.5px;padding:2px 9px;border-radius:999px;background:var(--panel2);border:1px solid var(--border);color:var(--acc);font-family:ui-monospace,Consolas,monospace;display:inline-flex;align-items:center;gap:5px}
.pill.ok{color:var(--ok)}
.pill.warn{color:var(--warn)}
.pill.err{color:var(--err)}
.dot{width:7px;height:7px;border-radius:50%;background:currentColor;display:inline-block}
.kv-bar{width:64px;height:6px;background:var(--bg);border-radius:999px;overflow:hidden;border:1px solid var(--border);display:inline-block;vertical-align:middle}
.kv-fill{height:100%;background:var(--acc);width:0%;transition:width .3s}
button{background:var(--acc2);color:#fff;border:none;border-radius:8px;padding:7px 12px;font-weight:600;cursor:pointer;font-size:12.5px;display:inline-flex;align-items:center;gap:5px}
button:hover{filter:brightness(1.08)}
button:disabled{opacity:.5;cursor:not-allowed}
button.sec{background:var(--panel2);color:var(--txt);border:1px solid var(--border)}
button.danger{background:var(--err);color:#fff}
button.icon-btn{padding:6px 9px;background:var(--panel2);color:var(--txt);border:1px solid var(--border)}
select,input[type=number],input[type=password],input[type=text]{background:var(--bg2);color:var(--txt);border:1px solid var(--border);border-radius:7px;padding:5px 8px;font-size:12.5px}
.body-wrap{flex:1;display:flex;min-height:0;position:relative}
#chat{flex:1;overflow-y:auto;padding:18px 20px;display:flex;flex-direction:column;gap:14px;max-width:960px;width:100%;margin:0 auto}
.empty{margin:auto;text-align:center;color:var(--muted);max-width:520px;padding:24px}
.empty h2{margin:0 0 8px;color:var(--txt);font-size:19px}
.msg{padding:13px 16px;border-radius:12px;border:1px solid var(--border);background:var(--panel);word-break:break-word;box-shadow:var(--shadow)}
.msg.user{align-self:flex-end;background:var(--user-bg);border-color:var(--user-bd);max-width:86%}
.msg.assistant{align-self:flex-start;width:100%}
.msg-head{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:6px;font-size:11.5px;color:var(--muted)}
.msg-actions{display:flex;gap:4px;opacity:.75}
.msg:hover .msg-actions{opacity:1}
.msg-act{background:none;border:1px solid var(--border);color:var(--muted);padding:2px 7px;border-radius:5px;font-size:11px;cursor:pointer}
.msg-act:hover{color:var(--txt);border-color:var(--acc)}
.md p{margin:0 0 8px}.md p:last-child{margin-bottom:0}
.md h1,.md h2,.md h3{margin:10px 0 6px;line-height:1.3}.md h1{font-size:18px}.md h2{font-size:16px}.md h3{font-size:14.5px}
.md ul,.md ol{margin:4px 0 8px;padding-left:22px}
.md blockquote{margin:6px 0;padding:4px 12px;border-left:3px solid var(--acc);color:var(--muted);background:var(--bg2);border-radius:0 6px 6px 0}
.md code{background:var(--code-bg);border:1px solid var(--border);padding:1px 5px;border-radius:4px;font-family:ui-monospace,Consolas,monospace;font-size:12.5px}
.code-wrap{margin:8px 0;border:1px solid var(--border);border-radius:8px;overflow:hidden;background:var(--code-bg)}
.code-bar{display:flex;justify-content:space-between;align-items:center;padding:5px 10px;background:var(--panel2);border-bottom:1px solid var(--border);font-size:11.5px;color:var(--muted);font-family:ui-monospace,Consolas,monospace}
.code-wrap pre{margin:0;padding:10px 12px;overflow-x:auto;font:12.5px/1.5 ui-monospace,Consolas,monospace}
.code-wrap pre code{background:none;border:none;padding:0}
.md table{border-collapse:collapse;width:100%;margin:8px 0;font-size:12.5px}
.md th,.md td{border:1px solid var(--border);padding:5px 8px;text-align:left}
.md th{background:var(--panel2)}
details.think{margin-bottom:10px;border:1px solid var(--border);border-radius:8px;background:var(--bg2);padding:6px 10px}
details.think summary{cursor:pointer;font-size:12px;color:var(--muted);font-weight:600;user-select:none}
.think-body{margin-top:6px;font-size:12.5px;color:var(--muted);white-space:pre-wrap;border-top:1px dashed var(--border);padding-top:6px}
.toolcall{font-size:12px;color:var(--acc);background:var(--code-bg);border:1px solid var(--border);border-radius:7px;padding:8px 10px;margin-top:8px;font-family:ui-monospace,Consolas,monospace;white-space:pre-wrap}
.meta{margin-top:9px;padding-top:7px;border-top:1px dashed var(--border);font-size:11.5px;color:var(--muted);font-family:ui-monospace,Consolas,monospace;display:flex;gap:12px;flex-wrap:wrap}
.meta .hit{color:var(--ok);font-weight:600}
.img-strip{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:6px}
.img-thumb{position:relative;border:1px solid var(--border);border-radius:8px;overflow:hidden;width:64px;height:64px;background:var(--bg2)}
.img-thumb img{width:100%;height:100%;object-fit:cover;display:block}
.img-thumb button{position:absolute;top:2px;right:2px;padding:0 5px;font-size:11px;border-radius:999px;background:rgba(0,0,0,.75);color:#fff}
.msg-imgs{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:8px}
.msg-imgs img{max-height:160px;max-width:240px;border-radius:8px;border:1px solid var(--border)}
.settings{width:300px;background:var(--panel);border-left:1px solid var(--border);padding:14px;overflow-y:auto;display:none;flex-direction:column;gap:11px;flex-shrink:0}
.settings.open{display:flex}
.field{display:flex;flex-direction:column;gap:4px;font-size:12px;color:var(--muted)}
.field label{display:flex;justify-content:space-between;align-items:center}
.field textarea{background:var(--bg2);color:var(--txt);border:1px solid var(--border);border-radius:7px;padding:7px 9px;font:12px/1.45 ui-monospace,Consolas,monospace;min-height:66px;resize:vertical}
.field-grid{display:grid;grid-template-columns:1fr 1fr;gap:8px}
footer{background:var(--panel);border-top:1px solid var(--border);padding:10px 16px}
.composer{max-width:960px;margin:0 auto;display:flex;flex-direction:column;gap:7px}
.comp-row{display:flex;gap:8px;align-items:flex-end}
#promptBox{flex:1;background:var(--bg2);color:var(--txt);border:1px solid var(--border);border-radius:10px;padding:10px 12px;font:inherit;resize:none;min-height:46px;max-height:200px}
#promptBox.dragover{border-color:var(--acc);box-shadow:0 0 0 2px rgba(56,189,248,.25)}
.banner{background:rgba(245,158,11,.15);border-bottom:1px solid var(--warn);color:var(--warn);padding:7px 16px;font-size:12.5px;display:none;text-align:center}
.banner.show{display:block}
.edit-banner{display:none;align-items:center;justify-content:space-between;gap:8px;padding:6px 10px;border-radius:8px;background:rgba(56,189,248,.12);border:1px solid var(--acc);color:var(--acc);font-size:12px}
.edit-banner.show{display:flex}
.mobile-only{display:none}
@media(max-width:860px){
  .mobile-only{display:inline-flex}
  .sidebar{position:fixed;left:0;top:0;bottom:0;z-index:30;transform:translateX(-100%);box-shadow:var(--shadow)}
  .sidebar.open{transform:translateX(0)}
  .settings{position:fixed;right:0;top:0;bottom:0;z-index:30;box-shadow:var(--shadow)}
}
</style>
</head>
<body>
<div class="app">
  <aside class="sidebar" id="sidebar">
    <div class="side-top">
      <button id="newChatBtn" style="flex:1">+ New Chat</button>
      <button class="icon-btn mobile-only" id="closeSideBtn">&times;</button>
    </div>
    <div class="chat-list" id="chatList"></div>
    <div class="side-foot">
      <button class="sec" id="exportMdBtn" style="flex:1">Export .md</button>
      <button class="sec" id="exportJsonBtn" style="flex:1">Export .json</button>
    </div>
  </aside>
  <div class="main">
    <header>
      <div class="hdr-left">
        <button class="icon-btn mobile-only" id="menuBtn">&#9776;</button>
        <span class="brand">VoltaXceed-Dense</span>
        <select id="modelSelect" title="Model"></select>
        <span class="pill" id="statusPill"><span class="dot"></span><span id="statusTxt">connecting...</span></span>
      </div>
      <div class="hdr-right">
        <span class="pill" id="kvPill" title="KV Pool"><span id="kvTxt">KV --</span> <span class="kv-bar"><span class="kv-fill" id="kvFill"></span></span></span>
        <button class="icon-btn" id="langBtn">KO/EN</button>
        <button class="icon-btn" id="themeBtn">Theme</button>
        <button class="icon-btn" id="settingsBtn">Settings</button>
      </div>
    </header>
    <div class="banner" id="loadBanner"></div>
    <div class="body-wrap">
      <main id="chat"></main>
      <aside class="settings" id="settingsPane">
        <div style="display:flex;justify-content:space-between;align-items:center">
          <strong data-i18n="settings">Settings</strong>
          <button class="icon-btn" id="closeSettingsBtn">&times;</button>
        </div>
        <div class="field"><label data-i18n="systemPrompt">System Prompt</label><textarea id="sysPrompt" placeholder="You are a helpful assistant."></textarea></div>
        <div class="field-grid">
          <div class="field"><label>Temp</label><input id="temp" type="number" step="0.05" min="0" max="2" value="0.0"/></div>
          <div class="field"><label>Max Tokens</label><input id="maxTok" type="number" step="64" min="16" max="131072" value="4096"/></div>
          <div class="field"><label>Top-P</label><input id="topP" type="number" step="0.05" min="0.01" max="1" value="1.0"/></div>
          <div class="field"><label>Top-K</label><input id="topK" type="number" step="1" min="0" max="1000" value="0"/></div>
          <div class="field"><label>Min-P</label><input id="minP" type="number" step="0.01" min="0" max="0.99" value="0.0"/></div>
          <div class="field"><label>Repeat Pen.</label><input id="repPen" type="number" step="0.05" min="0.5" max="2.5" value="1.0"/></div>
          <div class="field"><label>Seed</label><input id="seedBox" type="number" placeholder="auto"/></div>
          <div class="field"><label>Reasoning</label>
            <select id="reasonSel">
              <option value="auto" selected>auto</option><option value="low">low</option>
              <option value="medium">medium</option><option value="high">high</option>
              <option value="xhigh">xhigh</option><option value="none">none</option>
            </select>
          </div>
        </div>
        <div class="field"><label>API Key (Bearer / x-api-key)</label><input id="apiKey" type="password" placeholder="optional"/></div>
        <div class="field"><label data-i18n="jsonSchema">JSON Schema (Structured Outputs)</label>
          <textarea id="schemaBox" placeholder='{"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"]}'></textarea>
        </div>
      </aside>
    </div>
    <footer>
      <div class="composer">
        <div class="edit-banner" id="editBanner"></div>
        <div class="img-strip" id="imgStrip"></div>
        <div class="comp-row">
          <input id="imgFile" type="file" accept="image/*" multiple style="display:none"/>
          <button class="sec" id="attachBtn" title="Attach image">Img</button>
          <textarea id="promptBox" rows="1" placeholder="Send a message... (Enter to send, Shift+Enter newline, Ctrl+V paste image)"></textarea>
          <button id="sendBtn">Send</button>
        </div>
      </div>
    </footer>
  </div>
</div>
)HTML";

    static constexpr std::string_view kPart2 = R"HTML(<script>
const I18N = {
  en: {
    newChat: "+ New Chat", settings: "Settings", systemPrompt: "System Prompt",
    jsonSchema: "JSON Schema (Structured Outputs)", send: "Send", stop: "Stop",
    placeholder: "Message... (Enter to send, Shift+Enter newline, Ctrl+V paste image)",
    emptyTitle: "VoltaXceed-Dense Local Playground",
    emptyDesc: "Zero-dependency Volta/Ampere inference UI with OpenAI / Anthropic / Ollama APIs, Paged KV prefix cache, Vision paste/drop, and live telemetry.",
    thinking: "Thinking", copy: "Copy", copied: "Copied", regen: "Regenerate", edit: "Edit",
    editing: "Editing message — send to fork from here or cancel", cancel: "Cancel",
    storageFull: "Browser storage full: chat history could not be saved locally (export .json to back up).",
    loadingModel: "Loading model weights into GPU VRAM...", ready: "ready", offline: "offline"
  },
  ko: {
    newChat: "+ 새 대화", settings: "설정", systemPrompt: "시스템 프롬프트",
    jsonSchema: "JSON Schema (구조화 출력)", send: "전송", stop: "중단",
    placeholder: "메시지 입력... (Enter 전송, Shift+Enter 줄바꿈, Ctrl+V 이미지 붙여넣기)",
    emptyTitle: "VoltaXceed-Dense 로컬 플레이그라운드",
    emptyDesc: "OpenAI / Anthropic / Ollama API, Paged KV 프리픽스 캐시, 비전 이미지 드래그·붙여넣기, 실시간 속도를 지원하는 오프라인 WebUI입니다.",
    thinking: "추론 과정", copy: "복사", copied: "복사됨", regen: "재생성", edit: "편집",
    editing: "메시지 편집 중 — 전송 시 이 위치부터 분기하거나 취소할 수 있습니다", cancel: "취소",
    storageFull: "브라우저 저장 공간이 가득 차 대화 기록을 저장하지 못했습니다 (.json 내보내기로 백업하세요).",
    loadingModel: "GPU VRAM에 모델 가중치를 불러오는 중입니다...", ready: "준비됨", offline: "오프라인"
  }
};

let lang = localStorage.getItem("vxd_lang") || ((navigator.language || "").toLowerCase().startsWith("ko") ? "ko" : "en");
let theme = localStorage.getItem("vxd_theme") || "dark";
const CHAT_INDEX_KEY = "vxd_chat_index";
const CHAT_KEY_PREFIX = "vxd_chat_";
const LEGACY_CHATS_KEY = "vxd_chats";
const CHAT_MIGRATED_KEY = "vxd_chat_migrated_v2";
const IDB_MIGRATED_META_KEY = "migrated_v2";
const FB_KEY_PREFIX = "vxd_fb_";
const FB_SAVE_PREFIX = "vxd_fb_save_";
const FB_DEL_PREFIX = "vxd_fb_del_";
const FB_KEYS_INDEX = "vxd_fb_keys";
const DEL_MIRROR_KEY = "vxd_del_mirror";
const RESCUE_MIRROR_KEY = "vxd_rescue_mirror";
const IDB_NAME = "vxd_chat_db";
const IDB_VER = 1;
let msgIdSeq = 0;
let fbWriteSeq = 0;
let reqIdSeq = 0;
function makeChatId(){ return "c_" + Date.now() + "_" + Math.random().toString(36).slice(2, 7); }
function makeMsgId(){ return "m_" + Date.now() + "_" + (++msgIdSeq) + "_" + Math.random().toString(36).slice(2, 7); }
function makeReqId(){ return "r_" + Date.now().toString(36) + "_" + (++reqIdSeq) + "_" + Math.random().toString(36).slice(2, 6); }
function normalizeChatMessages(chatId, msgs){
  const list = Array.isArray(msgs) ? msgs : [];
  return list.map((m, i) => {
    const obj = (m && typeof m === "object") ? Object.assign({}, m) : { role: "user", text: "" };
    if (!obj.id) obj.id = "m_leg_" + String(chatId || "0") + "_" + i;
    return obj;
  });
}
function normalizeDeletedMsgIds(ids){
  if (!Array.isArray(ids)) return [];
  const seen = new Set();
  const out = [];
  for (const x of ids){
    if (typeof x === "string" && x && !seen.has(x)){ seen.add(x); out.push(x); }
  }
  return out.length > 512 ? out.slice(out.length - 512) : out;
}
function attachChatMeta(chat, persistedIds){
  chat.messages = normalizeChatMessages(chat.id, chat.messages);
  chat.deletedMsgIds = normalizeDeletedMsgIds(chat.deletedMsgIds);
  chat.persistedIds = Array.isArray(persistedIds) ? persistedIds.slice() : chat.messages.map(m => m.id).filter(Boolean);
  chat.unsavedIds = Array.isArray(chat.unsavedIds) ? chat.unsavedIds.slice() : [];
  chat.pendingEditDeleteIds = Array.isArray(chat.pendingEditDeleteIds) ? chat.pendingEditDeleteIds.slice() : [];
  chat.saveFailed = Boolean(chat.saveFailed);
  chat.saveErrorMsg = chat.saveErrorMsg || "";
  return chat;
}
function makeBlankChat(){
  const now = Date.now();
  return attachChatMeta({ id: makeChatId(), title: "", messages: [], deletedMsgIds: [], rev: 1, updatedAt: now }, []);
}
function serializeChatRecord(c){
  return {
    id: String(c.id),
    title: c.title || "",
    messages: normalizeChatMessages(c.id, c.messages),
    deletedMsgIds: normalizeDeletedMsgIds(c.deletedMsgIds),
    rev: c.rev || 1,
    updatedAt: c.updatedAt || 0
  };
}
function readChatIndex(){
  try {
    const raw = localStorage.getItem(CHAT_INDEX_KEY);
    if (raw){
      const parsed = JSON.parse(raw);
      if (parsed && Array.isArray(parsed.ids)){
        return { ids: parsed.ids.filter(x => typeof x === "string" && x), tombstones: (parsed.tombstones && typeof parsed.tombstones === "object") ? parsed.tombstones : {} };
      }
    }
  } catch {}
  return { ids: [], tombstones: {} };
}
function readStoredChat(chatId){
  try {
    const raw = localStorage.getItem(CHAT_KEY_PREFIX + chatId);
    if (!raw) return null;
    const c = JSON.parse(raw);
    if (!c || !c.id) return null;
    return attachChatMeta(serializeChatRecord(c));
  } catch {
    return null;
  }
}
function readLegacyChatsRaw(){
  try {
    const raw = localStorage.getItem(LEGACY_CHATS_KEY);
    if (!raw) return [];
    const old = JSON.parse(raw);
    if (!Array.isArray(old)) return [];
    const now = Date.now();
    const out = [];
    for (let i = 0; i < old.length; i++){
      const c = old[i];
      if (!c || !c.id) continue;
      const cid = String(c.id);
      out.push(attachChatMeta({
        id: cid,
        title: c.title || "",
        messages: normalizeChatMessages(cid, c.messages),
        deletedMsgIds: normalizeDeletedMsgIds(c.deletedMsgIds),
        rev: c.rev || 1,
        updatedAt: c.updatedAt || (now - i)
      }));
    }
    return out;
  } catch {
    return [];
  }
}
function isQuotaError(err){
  if (!err) return false;
  if (err.name === "QuotaExceededError" || err.code === 22 || err.code === 1014) return true;
  return String(err.message || "").toLowerCase().includes("quota");
}
let _idbPromise = null;
let _idbDisabled = false;
function openChatDb(){
  if (_idbDisabled || typeof indexedDB === "undefined" || !indexedDB || typeof indexedDB.open !== "function"){
    return Promise.resolve(null);
  }
  if (_idbPromise) return _idbPromise;
  _idbPromise = new Promise(resolve => {
    try {
      const req = indexedDB.open(IDB_NAME, IDB_VER);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains("chats")) db.createObjectStore("chats", { keyPath: "id" });
        if (!db.objectStoreNames.contains("meta")) db.createObjectStore("meta", { keyPath: "key" });
      };
      req.onsuccess = () => {
        const db = req.result;
        db.onversionchange = () => { try { db.close(); } catch {} _idbPromise = null; };
        resolve(db);
      };
      req.onerror = () => { _idbDisabled = true; _idbPromise = null; resolve(null); };
      req.onblocked = () => { _idbDisabled = true; _idbPromise = null; resolve(null); };
    } catch {
      _idbDisabled = true; _idbPromise = null; resolve(null);
    }
  });
  return _idbPromise;
}
// P0-2: Atomic origin-wide IndexedDB readwrite transaction (strictly serialized across tabs even over plain HTTP LAN without navigator.locks!).
function runIdbTx(mode, workFn){
  return openChatDb().then(db => {
    if (!db) return { useFallback: true };
    return new Promise(resolve => {
      let tx;
      let resVal;
      let errObj = null;
      try {
        tx = db.transaction(["chats", "meta"], mode);
      } catch (e) {
        resolve({ useFallback: true, error: e });
        return;
      }
      const chatStore = tx.objectStore("chats");
      const metaStore = tx.objectStore("meta");
      tx.oncomplete = () => resolve({ ok: true, value: resVal });
      tx.onabort = () => {
        const e = errObj || tx.error;
        resolve({ ok: false, reason: isQuotaError(e) ? "quota" : "abort", error: e });
      };
      tx.onerror = () => { if (!errObj) errObj = tx.error; };
      try {
        workFn(chatStore, metaStore, v => { resVal = v; }, e => { errObj = e; try { tx.abort(); } catch {} });
      } catch (e) {
        errObj = e;
        try { tx.abort(); } catch {}
      }
    });
  });
}
let _chatBc = null;
const remoteDeletedChats = new Map();
function initChatSyncChannel(){
  if (_chatBc || typeof BroadcastChannel === "undefined") return;
  try {
    _chatBc = new BroadcastChannel("vxd_chat_sync");
    _chatBc.onmessage = ev => {
      const d = ev && ev.data;
      if (d && d.type === "chat_deleted" && d.chatId){
        const cid = String(d.chatId);
        const ts = Number(d.ts) || Date.now();
        remoteDeletedChats.set(cid, Math.max(remoteDeletedChats.get(cid) || 0, ts));
        // R15 P0-2: Route BroadcastChannel delete notifications through the unified eligibility check —
        // NEVER abort an eligible post-delete Regenerate/request or wipe its draft+images before checking timestamps!
        if (chats.some(x => x.id === cid) && !hasEligibleNonMirrorWork(cid, ts, true)){
          removeDeletedChatFromUi(cid);
        }
      }
      syncChatsFromStorage();
    };
  } catch {}
}
function notifyOtherTabs(chatId, type, ts){
  if (_chatBc){
    try { _chatBc.postMessage({ type: type || "sync", chatId: chatId ? String(chatId) : "", ts: ts || Date.now() }); } catch {}
  }
}
let _localStoreQueue = Promise.resolve();
let legacyMigrationAttempted = false;
function withChatStoreLock(fn){
  if (typeof navigator !== "undefined" && navigator.locks && typeof navigator.locks.request === "function"){
    return navigator.locks.request("vxd_chat_store", async () => await fn());
  }
  const run = _localStoreQueue.then(() => fn(), () => fn());
  _localStoreQueue = run.then(() => {}, () => {});
  return run;
}
)HTML";

    static constexpr std::string_view kPart2e = R"HTML(function readDelMirror(){
  const out = {};
  const cutoff = Date.now() - 30 * 86400 * 1000;
  try {
    const raw = localStorage.getItem(DEL_MIRROR_KEY);
    if (raw){
      const parsed = JSON.parse(raw);
      if (parsed && typeof parsed === "object"){
        for (const k of Object.keys(parsed)){
          const ts = Number(parsed[k]) || 0;
          if (ts >= cutoff) out[k] = ts;
        }
      }
    }
  } catch {}
  for (const [k, ts] of remoteDeletedChats.entries()){
    if (ts >= cutoff) out[k] = Math.max(out[k] || 0, ts);
  }
  return out;
}
const pendingDelMirror = new Map();
function flushPendingDelMirror(){
  if (!pendingDelMirror.size) return true;
  const now = Date.now();
  const cutoff = now - 30 * 86400 * 1000;
  for (const [k, ts] of Array.from(pendingDelMirror.entries())){
    if (ts < cutoff) pendingDelMirror.delete(k);
  }
  if (!pendingDelMirror.size) return true;
  try {
    const cur = readDelMirror();
    for (const [k, ts] of pendingDelMirror.entries()){
      cur[k] = Math.max(cur[k] || 0, ts);
    }
    for (const k of Object.keys(cur)) if (cur[k] < cutoff) delete cur[k];
    localStorage.setItem(DEL_MIRROR_KEY, JSON.stringify(cur));
    pendingDelMirror.clear();
    return true;
  } catch {
    return false;
  }
}
function recordDelMirror(chatId, ts){
  const cid = String(chatId);
  const now = Number(ts) || Date.now();
  remoteDeletedChats.set(cid, Math.max(remoteDeletedChats.get(cid) || 0, now));
  pendingDelMirror.set(cid, Math.max(pendingDelMirror.get(cid) || 0, now));
  return flushPendingDelMirror();
}
// R12 P0-2 + R14 P0-5: Compact `localStorage` mirror of active `rescuedFrom` mappings (carrying exact IDB `tombTs`
// alongside `rescueId`) so outage tabs know BOTH the deletion timestamp AND rescue mapping without mutating `c.id` early!
function readRescueMirrorEntries(){
  const out = {};
  try {
    const raw = localStorage.getItem(RESCUE_MIRROR_KEY);
    if (raw){
      const parsed = JSON.parse(raw);
      if (parsed && typeof parsed === "object"){
        for (const k of Object.keys(parsed)){
          const v = parsed[k];
          if (typeof v === "string" && v){
            out[k] = { id: v, tombTs: 0 };
          } else if (v && typeof v === "object" && typeof v.id === "string" && v.id){
            out[k] = { id: v.id, tombTs: Number(v.tombTs) || 0 };
          }
        }
      }
    }
  } catch {}
  return out;
}
function readRescueMirror(){
  const entries = readRescueMirrorEntries();
  const out = {};
  for (const k of Object.keys(entries)) out[k] = entries[k].id;
  return out;
}
function syncRescueMirror(rescuedFromObj, tombstonesObj){
  try {
    const cur = readRescueMirrorEntries();
    if (rescuedFromObj && typeof rescuedFromObj === "object"){
      for (const orig of Object.keys(rescuedFromObj)){
        const r = rescuedFromObj[orig];
        if (typeof r === "string" && r && !(tombstonesObj && tombstonesObj[r])){
          const prevTs = (cur[orig] && Number(cur[orig].tombTs)) || 0;
          const nextTs = Number(tombstonesObj && tombstonesObj[orig]) || 0;
          cur[orig] = { id: r, tombTs: Math.max(prevTs, nextTs) };
        } else {
          delete cur[orig];
        }
      }
    }
    if (tombstonesObj && typeof tombstonesObj === "object"){
      for (const orig of Object.keys(cur)){
        const r = cur[orig] && cur[orig].id;
        if (!r || tombstonesObj[r]) delete cur[orig];
      }
    }
    if (Object.keys(cur).length) localStorage.setItem(RESCUE_MIRROR_KEY, JSON.stringify(cur));
    else if (localStorage.getItem(RESCUE_MIRROR_KEY) !== null) localStorage.removeItem(RESCUE_MIRROR_KEY);
    return true;
  } catch {
    return false;
  }
}
function clearRescueMirrorForTargets(targetIds){
  try {
    const tSet = new Set(Array.from(targetIds || []).map(String));
    const cur = readRescueMirrorEntries();
    let changed = false;
    for (const orig of Object.keys(cur)){
      if (tSet.has(orig) || (cur[orig] && tSet.has(cur[orig].id))){
        delete cur[orig];
        changed = true;
      }
    }
    if (!changed) return true;
    if (Object.keys(cur).length) localStorage.setItem(RESCUE_MIRROR_KEY, JSON.stringify(cur));
    else if (localStorage.getItem(RESCUE_MIRROR_KEY) !== null) localStorage.removeItem(RESCUE_MIRROR_KEY);
    return true;
  } catch {
    return false;
  }
}
// R12 P0-4: Single bidirectional target resolver shared by direct IDB delete, fallback delete, AND fallback replay!
// Deleting EITHER `origId` OR `rescueId` collects BOTH endpoints transitively so neither survives in IDB!
function resolveBidirectionalDeleteTargets(cid, idxObj, extraRescueMirror){
  const targets = new Set([String(cid)]);
  const maps = [];
  if (idxObj && idxObj.rescuedFrom && typeof idxObj.rescuedFrom === "object") maps.push(idxObj.rescuedFrom);
  if (extraRescueMirror && typeof extraRescueMirror === "object") maps.push(extraRescueMirror);
  let grew = true;
  while (grew){
    grew = false;
    for (const mp of maps){
      for (const orig of Object.keys(mp)){
        const raw = mp[orig];
        const r = (raw && typeof raw === "object") ? String(raw.id || "") : String(raw || "");
        if (!r) continue;
        if (targets.has(orig) && !targets.has(r)){ targets.add(r); grew = true; }
        if (targets.has(r) && !targets.has(orig)){ targets.add(orig); grew = true; }
      }
    }
  }
  return Array.from(targets);
}
// R14 P0-1..P0-5: UNIFIED per-chat outage provenance store (OUTSIDE replaceable chat objects so intermediate
// storage events / partial fallback re-wraps NEVER wipe protection state!) + ONE single rescue-eligibility &
// message-filtering engine shared by fallback compaction, fallback replay, direct IDB save, AND sync!
)HTML";

    static constexpr std::string_view kPart2i = R"HTML(const outageStateByChatId = new Map();
const idbBaselineByChatId = new Map();
function normalizeIdArr(arr){
  const out = [];
  const seen = new Set();
  for (const x of (Array.isArray(arr) ? arr : [])){
    if (typeof x === "string" && x && !seen.has(x)){ seen.add(x); out.push(x); }
  }
  return out;
}
function cloneReqMeta(r){
  if (!r || typeof r !== "object") return null;
  return {
    reqId: String(r.reqId || makeReqId()),
    requestStartedAt: Number(r.requestStartedAt) || 0,
    isUserInitiated: Boolean(r.isUserInitiated),
    isRegenerate: Boolean(r.isRegenerate),
    hadMirrorAtStart: Boolean(r.hadMirrorAtStart),
    createdUserMsgId: r.createdUserMsgId ? String(r.createdUserMsgId) : "",
    parentUserMsgId: r.parentUserMsgId ? String(r.parentUserMsgId) : "",
    ownedIds: normalizeIdArr(r.ownedIds),
    deletedMsgIds: normalizeIdArr(r.deletedMsgIds),
    legacyRawDeletedMsgIds: normalizeIdArr(r.legacyRawDeletedMsgIds),
    legacyAsstMaxTs: Number(r.legacyAsstMaxTs) || 0,
    archivedMsgs: Array.isArray(r.archivedMsgs) ? r.archivedMsgs.filter(m => m && m.id).map(m => Object.assign({}, m)) : [],
    baselineMsgIds: normalizeIdArr(r.baselineMsgIds),
    fromOutage: Boolean(r.fromOutage),
    isLegacy: Boolean(r.isLegacy)
  };
}
function upsertReqMetaList(list, incoming){
  const out = [];
  for (const item of (Array.isArray(list) ? list : [])){
    const cl = cloneReqMeta(item);
    if (cl) out.push(cl);
  }
  const inc = cloneReqMeta(incoming);
  if (!inc) return out;
  const idx = out.findIndex(x => x.reqId === inc.reqId);
  if (idx >= 0){
    const cur = out[idx];
    // R14 P0-1: Keep original `requestStartedAt` STRICTLY IMMUTABLE once stamped at click time!
    if (cur.requestStartedAt <= 0 && inc.requestStartedAt > 0) cur.requestStartedAt = inc.requestStartedAt;
    cur.isUserInitiated = cur.isUserInitiated || inc.isUserInitiated;
    cur.isRegenerate = cur.isRegenerate || inc.isRegenerate;
    cur.fromOutage = cur.fromOutage || inc.fromOutage;
    if (!cur.createdUserMsgId && inc.createdUserMsgId) cur.createdUserMsgId = inc.createdUserMsgId;
    if (!cur.parentUserMsgId && inc.parentUserMsgId) cur.parentUserMsgId = inc.parentUserMsgId;
    if (!cur.baselineMsgIds.length && inc.baselineMsgIds.length) cur.baselineMsgIds = inc.baselineMsgIds.slice();
    cur.ownedIds = normalizeIdArr(cur.ownedIds.concat(inc.ownedIds));
    cur.deletedMsgIds = normalizeIdArr(cur.deletedMsgIds.concat(inc.deletedMsgIds));
    cur.legacyRawDeletedMsgIds = normalizeIdArr(cur.legacyRawDeletedMsgIds.concat(inc.legacyRawDeletedMsgIds));
    cur.legacyAsstMaxTs = Math.max(cur.legacyAsstMaxTs || 0, inc.legacyAsstMaxTs || 0);
    cur.archivedMsgs = mergeArchivedMsgs(cur.archivedMsgs, inc.archivedMsgs);
    cur.isLegacy = cur.isLegacy && inc.isLegacy;
  } else {
    out.push(inc);
  }
  return out;
}
function mergeReqMetaLists(listA, listB){
  let out = [];
  for (const r of (Array.isArray(listA) ? listA : [])) out = upsertReqMetaList(out, r);
  for (const r of (Array.isArray(listB) ? listB : [])) out = upsertReqMetaList(out, r);
  return out;
}
function recordOutageReq(cid, reqMeta){
  if (!cid || !reqMeta) return;
  const key = String(cid);
  const prev = outageStateByChatId.get(key) || [];
  outageStateByChatId.set(key, upsertReqMetaList(prev, reqMeta));
}
function removeOutageReq(cid, reqId){
  if (!cid || !reqId) return;
  const key = String(cid);
  const prev = outageStateByChatId.get(key);
  if (!prev) return;
  const next = prev.filter(r => r.reqId !== reqId);
  if (next.length) outageStateByChatId.set(key, next);
  else outageStateByChatId.delete(key);
}
function getOutageReqs(cid){
  const list = outageStateByChatId.get(String(cid));
  return list ? list.map(cloneReqMeta).filter(Boolean) : [];
}
function migrateOutageState(origCid, rescueId){
  const oKey = String(origCid), rKey = String(rescueId);
  if (outageStateByChatId.has(oKey)){
    const moved = mergeReqMetaLists(outageStateByChatId.get(rKey), outageStateByChatId.get(oKey));
    outageStateByChatId.delete(oKey);
    if (moved.length) outageStateByChatId.set(rKey, moved);
  }
  if (idbBaselineByChatId.has(oKey)){
    const b = idbBaselineByChatId.get(oKey);
    idbBaselineByChatId.delete(oKey);
    if (!idbBaselineByChatId.has(rKey)) idbBaselineByChatId.set(rKey, b);
  }
}
function clearOutageState(cid){
  if (!cid) return;
  outageStateByChatId.delete(String(cid));
}
)HTML";

    static constexpr std::string_view kPart2l = R"HTML(// R17 P0-6 + R18 P0-5: Match verified replacement target IDs in `candidateDelIds` against existing saved/archived
// assistant messages sharing the exact same `parentUserMsgId` (re-used BOTH on first legacy synthesis AND during
// final IDB replay after another tab re-compacted a legacy fallback without `storedRec`!).
function findMatchedDeletedTargets(asstId, pid, aTs, candidateDelIds, storedMsgs, archivedMsgs){
  const delSet = new Set(normalizeIdArr(candidateDelIds));
  if (!pid || !delSet.size) return [];
  const matched = [];
  const seen = new Set();
  const scanArr = arr => {
    let prevUid = "";
    for (const m of (Array.isArray(arr) ? arr : [])){
      if (!m || !m.id) continue;
      if (m.role === "user"){ prevUid = String(m.id); continue; }
      if (m.role !== "assistant" || m.id === asstId || !delSet.has(m.id) || seen.has(m.id)) continue;
      const mPid = m.parentUserMsgId ? String(m.parentUserMsgId) : prevUid;
      if (mPid !== pid) continue;
      const mTs = (typeof m.createdAt === "number" && m.createdAt > 0) ? m.createdAt : 0;
      if (aTs > 0 && mTs > 0 && aTs < mTs) continue;
      seen.add(m.id);
      matched.push(String(m.id));
    }
  };
  scanArr(storedMsgs);
  scanArr(archivedMsgs);
  return matched;
}
function synthesizeLegacyReqMeta(e, storedRec){
  if (!e) return [];
  const storedMsgs = (storedRec && Array.isArray(storedRec.messages)) ? storedRec.messages : [];
  if (Array.isArray(e.requests) && e.requests.length){
    const recMsgs = (e.rec && Array.isArray(e.rec.messages)) ? e.rec.messages : [];
    const recMsgById = new Map();
    for (const m of recMsgs) if (m && m.id) recMsgById.set(String(m.id), m);
    const topDelIds = normalizeIdArr(e.deletedMsgIds);
    return e.requests.map(r => {
      const cl = cloneReqMeta(r);
      if (!cl) return null;
      cl.fromOutage = true;
      // R18 P0-5 + R19 P0-6 + R20 P0-5: Re-match preserved `legacyRawDeletedMsgIds` AND top-level `e.deletedMsgIds`
      // for ALL `cl.isLegacy` requests (including `eed5feb`-recompacted `ownedUsers` requests lacking
      // `legacyRawDeletedMsgIds`/`legacyAsstMaxTs`!) using actual owned assistant `parentUserMsgId` & `createdAt`!
      if (cl.isLegacy && (storedMsgs.length || (Array.isArray(e.archivedMsgs) && e.archivedMsgs.length))){
        const rawCands = normalizeIdArr(cl.legacyRawDeletedMsgIds.concat(topDelIds));
        if (rawCands.length){
          const pid = cl.parentUserMsgId || cl.createdUserMsgId || "";
          const asstCands = (cl.ownedIds || []).filter(id => id && id !== cl.createdUserMsgId);
          const archPool = mergeArchivedMsgs(e.archivedMsgs, cl.archivedMsgs);
          const matchedAll = [];
          for (const aid of (asstCands.length ? asstCands : [""])){
            const aMsg = aid ? recMsgById.get(aid) : null;
            const aPid = (aMsg && aMsg.parentUserMsgId) ? String(aMsg.parentUserMsgId) : pid;
            const aTs = (aMsg && typeof aMsg.createdAt === "number" && aMsg.createdAt > 0)
              ? aMsg.createdAt
              : (cl.legacyAsstMaxTs || cl.requestStartedAt);
            const mDel = findMatchedDeletedTargets(aid, aPid, aTs, rawCands, storedMsgs, archPool);
            for (const did of mDel) if (!matchedAll.includes(did)) matchedAll.push(did);
          }
          if (matchedAll.length) cl.deletedMsgIds = normalizeIdArr(cl.deletedMsgIds.concat(matchedAll));
        }
      }
      return cl;
    }).filter(Boolean);
  }
  const ownedIds = normalizeIdArr(e.ownedIds);
  const ownedSet = new Set(ownedIds);
  const msgs = (e.rec && Array.isArray(e.rec.messages)) ? e.rec.messages : [];
  const msgById = new Map();
  for (const m of msgs) if (m && m.id) msgById.set(String(m.id), m);
  const storedIds = new Set(storedMsgs.map(m => m && m.id).filter(Boolean));
  const keyBase = "leg_" + String(e.key || e.seq || "0");
  const recDelIds = normalizeIdArr(e.deletedMsgIds);
  const recReqTs = Number(e.requestStartedAt) || 0;
  const recUserTs = Number(e.lastUserTurnTs) || 0;

  // R15 P0-7 + R16 P0-5 + R17 P0-5/P0-6 + R18 P0-4/P0-5: Partition compacted legacy (`7f67d27`) fallback entries
  // into INDEPENDENT per-request turn groups (each owned user turn + paired assistant(s), plus standalone assistants)!
  const ownedUsers = [];
  const ownedAsstsByParent = new Map();
  const standaloneOwnedAssts = [];
  let lastUserIdSeen = "";
  for (const m of msgs){
    if (!m || !m.id) continue;
    if (m.role === "user"){
      lastUserIdSeen = String(m.id);
      if (ownedSet.has(m.id)) ownedUsers.push(m);
    } else if (m.role === "assistant" && ownedSet.has(m.id)){
      const pid = m.parentUserMsgId ? String(m.parentUserMsgId) : lastUserIdSeen;
      if (pid && ownedSet.has(pid)){
        if (!ownedAsstsByParent.has(pid)) ownedAsstsByParent.set(pid, []);
        ownedAsstsByParent.get(pid).push(m);
      } else {
        standaloneOwnedAssts.push({ msg: m, pid });
      }
    }
  }
  const totalGroups = ownedUsers.length + standaloneOwnedAssts.length;
  const out = [];

  for (const u of ownedUsers){
    const uid = String(u.id);
    const paired = ownedAsstsByParent.get(uid) || [];
    const gOwned = [uid].concat(paired.map(a => String(a.id)));
    const uTs = (typeof u.createdAt === "number" && u.createdAt > 0) ? u.createdAt : 0;
    let aMinTs = 0, aMaxTs = 0;
    const uMatchedDel = [];
    for (const a of paired){
      const ats = (typeof a.createdAt === "number" && a.createdAt > 0) ? a.createdAt : 0;
      if (ats > 0){
        aMinTs = (aMinTs > 0) ? Math.min(aMinTs, ats) : ats;
        aMaxTs = Math.max(aMaxTs, ats);
      }
      const mDel = findMatchedDeletedTargets(String(a.id), uid, ats, recDelIds, storedMsgs, e.archivedMsgs);
      for (const did of mDel) if (!uMatchedDel.includes(did)) uMatchedDel.push(did);
    }
    let startTs = 0;
    if (uTs > 0){
      startTs = (aMinTs > 0) ? Math.min(uTs, aMinTs) : uTs;
      if (totalGroups === 1){
        if (recUserTs > 0) startTs = Math.min(startTs, recUserTs);
        if (recReqTs > 0) startTs = Math.min(startTs, recReqTs);
      }
    } else if (aMinTs > 0){
      startTs = aMinTs;
    } else if (totalGroups === 1 && !paired.length){
      startTs = Number(e.lastUserTurnTs || e.ts || 0);
    }
    const gDelIds = uMatchedDel.length ? uMatchedDel : ((totalGroups === 1) ? recDelIds : []);
    const unresolvedLegacyDel = (!uMatchedDel.length && paired.length && totalGroups > 1 && recDelIds.length)
      ? recDelIds.slice()
      : [];
    out.push(cloneReqMeta({
      reqId: keyBase + "_u_" + uid,
      requestStartedAt: startTs,
      isUserInitiated: true,
      isRegenerate: false,
      hadMirrorAtStart: false,
      createdUserMsgId: uid,
      parentUserMsgId: uid,
      ownedIds: gOwned,
      deletedMsgIds: gDelIds,
      legacyRawDeletedMsgIds: unresolvedLegacyDel,
      legacyAsstMaxTs: aMaxTs,
      baselineMsgIds: [],
      fromOutage: true,
      isLegacy: true
    }));
  }

  for (const item of standaloneOwnedAssts){
    const a = item.msg;
    const aid = String(a.id);
    const pid = item.pid || (e.parentUserMsgId ? String(e.parentUserMsgId) : "");
    const pMsg = pid ? msgById.get(pid) : null;
    const aTs = (typeof a.createdAt === "number" && a.createdAt > 0) ? a.createdAt : 0;
    const pTs = (pMsg && typeof pMsg.createdAt === "number" && pMsg.createdAt > 0) ? pMsg.createdAt : 0;
    const matchedDel = findMatchedDeletedTargets(aid, pid, aTs, recDelIds, storedMsgs, e.archivedMsgs);
    // R17 P0-5 + R18 P0-4: Real `7f67d27` normal Send stamps IDENTICAL `reqStartedAt` on both `uMsg.createdAt`
    // and `aMsg.createdAt` (`aTs === pTs`). NEVER use a loose 2-second window that backdates rapid post-delete
    // Regenerates (`e.isRegenerate === true`, `aTs > pTs`) onto `Q1.createdAt < tombTs`!
    const hasOtherNonOwnedAsstForPid = Boolean(pid && (
      msgs.some(m => m && m.id !== aid && m.role === "assistant" && m.parentUserMsgId === pid && !ownedSet.has(m.id)) ||
      storedMsgs.some(m => m && m.id !== aid && m.role === "assistant" && m.parentUserMsgId === pid)
    ));
    const explicitSingleRegen = Boolean(e.isRegenerate && totalGroups === 1);
    const isSameReqLegacyPair = Boolean(
      !explicitSingleRegen && !matchedDel.length && pMsg && !storedIds.has(pid) && !hasOtherNonOwnedAsstForPid &&
      pTs > 0 && aTs > 0 && aTs === pTs
    );
    const isRegen = Boolean(explicitSingleRegen || matchedDel.length > 0 || (Boolean(e.isRegenerate) && !isSameReqLegacyPair));
    let startTs = 0;
    if (isRegen){
      if (aTs > 0){
        startTs = (totalGroups === 1 && recReqTs > 0) ? Math.min(aTs, recReqTs) : aTs;
      }
    } else {
      startTs = (pTs > 0 && aTs > 0) ? Math.min(pTs, aTs) : (pTs || aTs || 0);
    }
    const gOwned = (!isRegen && isSameReqLegacyPair) ? [pid, aid] : [aid];
    const gDelIds = isRegen ? (matchedDel.length ? matchedDel : (totalGroups === 1 ? recDelIds : [])) : [];
    // R18 P0-5: Preserve unresolved `recDelIds` when `!storedRec` so re-compaction before IDB replay can still
    // resolve the exact replacement target once authoritative `storedRec` is read!
    const unresolvedLegacyDel = (isRegen && !matchedDel.length && totalGroups > 1 && recDelIds.length)
      ? recDelIds.slice()
      : [];
    out.push(cloneReqMeta({
      reqId: keyBase + "_a_" + aid,
      requestStartedAt: startTs,
      isUserInitiated: isRegen,
      isRegenerate: isRegen,
      hadMirrorAtStart: false,
      createdUserMsgId: (!isRegen && isSameReqLegacyPair) ? pid : "",
      parentUserMsgId: pid,
      ownedIds: gOwned,
      deletedMsgIds: gDelIds,
      legacyRawDeletedMsgIds: unresolvedLegacyDel,
      baselineMsgIds: [],
      fromOutage: true,
      isLegacy: true
    }));
  }

  if (out.length) return out;
  return [cloneReqMeta({
    reqId: keyBase,
    requestStartedAt: 0,
    isUserInitiated: Boolean(e.isUserInitiated || e.isRegenerate),
    isRegenerate: Boolean(e.isRegenerate),
    hadMirrorAtStart: false,
    createdUserMsgId: "",
    parentUserMsgId: e.parentUserMsgId ? String(e.parentUserMsgId) : "",
    ownedIds,
    deletedMsgIds: recDelIds,
    baselineMsgIds: [],
    fromOutage: true,
    isLegacy: true
  })];
}
function buildSaveReqMeta(o, chat, cid){
  const req = o || {};
  const owned = normalizeIdArr(req.ownedIds);
  const delIds = normalizeIdArr(req.deletedMsgIds);
  const msgs = (req.candidateMessages || (chat && chat.messages) || []);
  let createdUserMsgId = req.createdUserMsgId ? String(req.createdUserMsgId) : "";
  let userTs = 0;
  for (const m of msgs){
    if (m && m.role === "user" && owned.includes(m.id)){
      if (!createdUserMsgId) createdUserMsgId = m.id;
      if (typeof m.createdAt === "number") userTs = Math.max(userTs, m.createdAt);
    }
  }
  const isRegen = Boolean(req.isRegenerate);
  const isUserInit = Boolean(req.isUserInitiated || isRegen || createdUserMsgId);
  // R14 P0-1: Strictly preserve click-time `requestStartedAt`; fall back ONLY if genuinely missing!
  const startTs = Number(req.requestStartedAt) || userTs || 0;
  const baseIds = Array.isArray(req.baselineMsgIds)
    ? req.baselineMsgIds
    : (idbBaselineByChatId.get(String(cid)) || (chat && chat.persistedIds) || []);
  return cloneReqMeta({
    reqId: req.reqId ? String(req.reqId) : makeReqId(),
    requestStartedAt: startTs,
    isUserInitiated: isUserInit,
    isRegenerate: isRegen,
    hadMirrorAtStart: Boolean(req.hadMirrorAtStart),
    createdUserMsgId,
    parentUserMsgId: req.parentUserMsgId ? String(req.parentUserMsgId) : createdUserMsgId,
    ownedIds: owned,
    deletedMsgIds: delIds,
    archivedMsgs: Array.isArray(req.archivedMsgs) ? req.archivedMsgs : [],
    baselineMsgIds: baseIds,
    fromOutage: Boolean(req.fromOutage),
    isLegacy: false
  });
}
function buildActiveRunReqMeta(run){
  if (!run) return null;
  const owned = [];
  if (run.createdUserMsgId) owned.push(run.createdUserMsgId);
  if (run.assistantMsgId) owned.push(run.assistantMsgId);
  return cloneReqMeta({
    reqId: run.reqId || makeReqId(),
    requestStartedAt: Number(run.startedAt) || 0,
    isUserInitiated: Boolean(run.isUserInitiated || run.isRegenerate),
    isRegenerate: Boolean(run.isRegenerate),
    hadMirrorAtStart: Boolean(run.hadMirrorAtStart),
    createdUserMsgId: run.createdUserMsgId || "",
    parentUserMsgId: run.parentUserMsgId || "",
    ownedIds: owned,
    deletedMsgIds: Array.isArray(run.deletedMsgIds) ? run.deletedMsgIds : [],
    archivedMsgs: Array.isArray(run.archivedMsgs) ? run.archivedMsgs : [],
    baselineMsgIds: run.baselineMsgIds || [],
    fromOutage: Boolean(run.fromOutage),
    isLegacy: false
  });
}
// ONE unified rescue-eligibility engine shared by fallback replay, direct IDB save, fallback save, AND sync!
)HTML";

    static constexpr std::string_view kPart2j = R"HTML(function evaluateRequestsAgainstTombstone(reqs, tombTs, storedRec, hasExistingRescue, evalOpts){
  const eo = evalOpts || {};
  const isDirectIdbSave = Boolean(eo.isDirectIdbSave);
  const storedIds = new Set((storedRec && Array.isArray(storedRec.messages) ? storedRec.messages : []).map(m => m && m.id).filter(Boolean));
  const storedDelSet = new Set((storedRec && Array.isArray(storedRec.deletedMsgIds) ? storedRec.deletedMsgIds : []).filter(Boolean));
  const eligibleReqs = [];
  const ineligibleReqIds = new Set();
  const ineligibleMsgIds = new Set();
  const eligibleOwnedIds = new Set();
  const eligibleDeletedIds = new Set();
  const allowedBaselineIds = new Set();
  let canCreateNewRescue = false;

  const list = (Array.isArray(reqs) ? reqs : []).map(cloneReqMeta).filter(Boolean);
  const candUserById = new Map();
  const addCandUsers = arr => {
    for (const m of (Array.isArray(arr) ? arr : [])){
      if (m && m.id && m.role === "user" && !candUserById.has(String(m.id))) candUserById.set(String(m.id), m);
    }
  };
  addCandUsers(eo.candidateMessages);
  addCandUsers(eo.archivedMsgs);
  for (const r of list) addCandUsers(r.archivedMsgs);
  // Pre-collect pre-delete owned IDs before Pass 1 so ordering inside `list` never allows a Regenerate to accept
  // an ineligible pre-delete outage user turn as a baseline parent!
  for (const r of list){
    const sTs = Number(r.requestStartedAt) || 0;
    if (tombTs > 0 && ((sTs > 0 && sTs < tombTs) || (r.isLegacy && sTs <= 0))){
      for (const id of r.ownedIds) ineligibleMsgIds.add(id);
      if (r.createdUserMsgId) ineligibleMsgIds.add(r.createdUserMsgId);
    }
  }
  // Pass 1: Classify every request independently against `tombTs` (NEVER letting one request taint another!).
  const pendingAssistantReqs = [];
  for (const r of list){
    const startTs = Number(r.requestStartedAt) || 0;
    const isPreDelete = Boolean(tombTs > 0 && ((startTs > 0 && startTs < tombTs) || (r.isLegacy && startTs <= 0)));
    if (isPreDelete){
      ineligibleReqIds.add(r.reqId);
      for (const id of r.ownedIds) ineligibleMsgIds.add(id);
      if (r.createdUserMsgId) ineligibleMsgIds.add(r.createdUserMsgId);
      continue;
    }
    if (!hasExistingRescue){
      const directAllowed = !isDirectIdbSave || r.fromOutage || (r.isRegenerate && (!eo.hasDelMirrorNow || startTs > tombTs));
      const canCreate = Boolean(r.isUserInitiated && !r.hadMirrorAtStart && directAllowed && (tombTs <= 0 || startTs >= tombTs));
      if (canCreate){
        canCreateNewRescue = true;
        eligibleReqs.push(r);
        for (const id of r.ownedIds) eligibleOwnedIds.add(id);
        for (const id of r.deletedMsgIds) eligibleDeletedIds.add(id);
        for (const id of r.baselineMsgIds) allowedBaselineIds.add(id);
      } else {
        ineligibleReqIds.add(r.reqId);
        for (const id of r.ownedIds) ineligibleMsgIds.add(id);
        if (r.createdUserMsgId) ineligibleMsgIds.add(r.createdUserMsgId);
      }
    } else {
      if (r.isUserInitiated){
        let regenParentOk = !r.isRegenerate || !storedRec || !r.parentUserMsgId ||
                            storedIds.has(r.parentUserMsgId) || eligibleOwnedIds.has(r.parentUserMsgId);
        if (!regenParentOk && r.isRegenerate && r.parentUserMsgId){
          // R20 P0-4: Accept a valid post-delete Regenerate whose parent user turn `Q2` is absent ONLY because
          // a shorter-baseline tab created `storedRec` first, provided `Q2` exists in incoming messages/archive,
          // is NOT deleted in `storedRec.deletedMsgIds`, is NOT an ineligible pre-delete outage turn, and is a
          // valid pre-delete baseline user turn (`cts === 0 || cts < tombTs`)!
          const pid = String(r.parentUserMsgId);
          const pMsg = candUserById.get(pid) || null;
          const pTs = (pMsg && typeof pMsg.createdAt === "number") ? pMsg.createdAt : 0;
          const inReqBase = !r.baselineMsgIds.length || r.baselineMsgIds.includes(pid);
          if (pMsg && inReqBase && !storedDelSet.has(pid) && !ineligibleMsgIds.has(pid) &&
              (tombTs <= 0 || pTs === 0 || pTs < tombTs)){
            regenParentOk = true;
          }
        }
        const tsOk = (tombTs <= 0 || startTs >= tombTs);
        if (tsOk && regenParentOk){
          if (!r.hadMirrorAtStart) canCreateNewRescue = true;
          eligibleReqs.push(r);
          for (const id of r.ownedIds) eligibleOwnedIds.add(id);
          for (const id of r.deletedMsgIds) eligibleDeletedIds.add(id);
          for (const id of r.baselineMsgIds) allowedBaselineIds.add(id);
        } else {
          ineligibleReqIds.add(r.reqId);
          for (const id of r.ownedIds) ineligibleMsgIds.add(id);
          if (r.createdUserMsgId) ineligibleMsgIds.add(r.createdUserMsgId);
        }
      } else {
        pendingAssistantReqs.push(r);
      }
    }
  }
  // Pass 2: Evaluate standalone assistant completions against `storedIds ∪ eligibleOwnedIds`!
  for (const r of pendingAssistantReqs){
    const pid = r.parentUserMsgId || "";
    const parentOk = Boolean(pid && (storedIds.has(pid) || eligibleOwnedIds.has(pid)));
    const tsOk = (tombTs <= 0 || r.requestStartedAt === 0 || r.requestStartedAt >= tombTs);
    if (parentOk && tsOk){
      eligibleReqs.push(r);
      for (const id of r.ownedIds) eligibleOwnedIds.add(id);
      for (const id of r.deletedMsgIds) eligibleDeletedIds.add(id);
    } else {
      ineligibleReqIds.add(r.reqId);
      for (const id of r.ownedIds) ineligibleMsgIds.add(id);
      if (r.createdUserMsgId) ineligibleMsgIds.add(r.createdUserMsgId);
    }
  }
  const eligibleRegenParentIds = new Set();
  const requiredParentByAsstId = new Map();
  for (const r of eligibleReqs){
    if (r.isRegenerate && r.parentUserMsgId &&
        !ineligibleMsgIds.has(r.parentUserMsgId) && !eligibleDeletedIds.has(r.parentUserMsgId)){
      eligibleRegenParentIds.add(r.parentUserMsgId);
    }
    if (r.parentUserMsgId){
      for (const oid of (r.ownedIds || [])){
        if (oid && oid !== r.createdUserMsgId && oid !== r.parentUserMsgId){
          requiredParentByAsstId.set(oid, r.parentUserMsgId);
        }
      }
    }
  }
  const eligible = eligibleReqs.length > 0 && (hasExistingRescue || canCreateNewRescue);
  return {
    eligible,
    canCreateNewRescue,
    eligibleReqs,
    eligibleReqIds: new Set(eligibleReqs.map(r => r.reqId)),
    ineligibleReqIds,
    ineligibleMsgIds,
    eligibleOwnedIds: Array.from(eligibleOwnedIds),
    eligibleDeletedIds: Array.from(eligibleDeletedIds),
    allowedBaselineIds,
    eligibleRegenParentIds,
    requiredParentByAsstId
  };
}
// Runs IDENTICALLY for BOTH first rescue creation (`storedRec == null`) AND merging into existing `storedRec`!
function filterMessagesForRescue(candMsgs, storedRec, evalRes, tombTs){
  const list = Array.isArray(candMsgs) ? candMsgs : [];
  const storedIds = new Set((storedRec && Array.isArray(storedRec.messages) ? storedRec.messages : []).map(m => m && m.id).filter(Boolean));
  const storedDelSet = new Set((storedRec && Array.isArray(storedRec.deletedMsgIds) ? storedRec.deletedMsgIds : []).filter(Boolean));
  const eligOwned = new Set(evalRes.eligibleOwnedIds || []);
  const eligDelSet = new Set(evalRes.eligibleDeletedIds || []);
  const ineligMsgs = evalRes.ineligibleMsgIds || new Set();
  const ineligReqs = evalRes.ineligibleReqIds || new Set();
  const baseIds = evalRes.allowedBaselineIds || new Set();
  const eligRegenParents = evalRes.eligibleRegenParentIds || new Set();
  const reqParentByAsst = evalRes.requiredParentByAsstId || new Map();
  const isExcluded = m => !m || !m.id || ineligMsgs.has(m.id) ||
    (m.parentUserMsgId && ineligMsgs.has(m.parentUserMsgId)) ||
    (m.reqId && ineligReqs.has(m.reqId));
  let kept;
  if (storedRec){
    kept = list.filter(m => {
      if (isExcluded(m)) return false;
      if (storedIds.has(m.id)) return true;
      // R21 P0-1: Prioritize non-deleted `eligOwned` turns FIRST (so post-delete new Q2 + regenerated A2-new
      // with `createdAt >= tombTs` is ALWAYS kept!); apply the historical `cts < tombTs` check ONLY when
      // supplementing a missing historical parent user turn NOT already in `eligOwned`!
      if (eligOwned.has(m.id)){
        if (storedDelSet.has(m.id)) return false;
        if (m.role === "assistant" && m.parentUserMsgId &&
            !storedIds.has(m.parentUserMsgId) && !eligOwned.has(m.parentUserMsgId) && !eligRegenParents.has(m.parentUserMsgId)){
          return false;
        }
        return true;
      }
      if (eligRegenParents.has(m.id)){
        const cts = Number(m.createdAt) || 0;
        return m.role === "user" && !storedDelSet.has(m.id) && (tombTs <= 0 || cts === 0 || cts < tombTs);
      }
      return false;
    });
  } else {
    // First rescue creation (`storedRec == null`): strip EVERY ineligible request's messages, preserve validated
    // pre-delete parent user turns (`eligRegenParents`) for eligible Regenerates even when another tab has a
    // shorter `baselineMsgIds`, and restrict remaining non-owned messages strictly to `baseIds`!
    kept = list.filter(m => {
      if (isExcluded(m)) return false;
      if (eligOwned.has(m.id)) return true;
      if (eligRegenParents.has(m.id)){
        const cts = Number(m.createdAt) || 0;
        return m.role === "user" && (tombTs <= 0 || cts === 0 || cts < tombTs);
      }
      if (baseIds.size > 0) return baseIds.has(m.id);
      const cts = Number(m.createdAt) || 0;
      return cts === 0 || cts < tombTs;
    });
  }
  // R19 P0-5: Final structural invariant — NEVER emit a parentless orphan assistant whose parent user turn
  // is absent from both `kept` and non-deleted `storedRec` user turns!
  const validParentUserIds = new Set();
  if (storedRec && Array.isArray(storedRec.messages)){
    for (const m of storedRec.messages){
      if (m && m.role === "user" && m.id && !eligDelSet.has(m.id) && !ineligMsgs.has(m.id)){
        validParentUserIds.add(m.id);
      }
    }
  }
  for (const m of kept){
    if (m && m.role === "user" && m.id) validParentUserIds.add(m.id);
  }
  return kept.filter(m => {
    if (!m) return false;
    if (m.role === "assistant"){
      const pid = m.parentUserMsgId || reqParentByAsst.get(m.id) || "";
      if (pid && !validParentUserIds.has(pid)) return false;
    }
    return true;
  });
}
function collectLocalReqsForChat(cid){
  let reqs = getOutageReqs(cid);
  const run = activeRuns.get(String(cid));
  if (run){
    const rMeta = buildActiveRunReqMeta(run);
    if (rMeta) reqs = upsertReqMetaList(reqs, rMeta);
  }
  return reqs;
}
function hasEligibleOutageOrActiveWork(cid, tombTs, hasExistingRescue, requireOutageOrRegen){
  const reqs = collectLocalReqsForChat(cid);
  if (!reqs.length) return false;
  for (const r of reqs){
    const startTs = Number(r.requestStartedAt) || 0;
    if (tombTs > 0 && startTs > 0 && startTs < tombTs) continue;
    if (requireOutageOrRegen && !r.fromOutage && !r.isRegenerate) continue;
    if (r.isUserInitiated && !r.hadMirrorAtStart && (tombTs <= 0 || startTs >= tombTs)) return true;
    if (hasExistingRescue && r.isUserInitiated && (tombTs <= 0 || startTs >= tombTs)) return true;
  }
  return false;
}
function hasEligibleNonMirrorWork(cid, tombTs, requireOutageOrRegen){
  return hasEligibleOutageOrActiveWork(cid, tombTs, false, requireOutageOrRegen);
}
)HTML";

    static constexpr std::string_view kPart2m = R"HTML(// R15 P0-1: Archive original messages replaced/removed by Regenerate or Edit during fallback compaction,
// and rehydrate any message whose deleting request was later judged INELIGIBLE (e.g. pre-delete Regenerate)!
function mergeArchivedMsgs(listA, listB){
  const byId = new Map();
  for (const arr of [listA, listB]){
    for (const m of (Array.isArray(arr) ? arr : [])){
      if (m && m.id && !byId.has(m.id)) byId.set(m.id, Object.assign({}, m));
    }
  }
  return Array.from(byId.values());
}
function rehydrateNonDeletedArchivedMsgs(msgs, archivedMsgs, eligibleDeletedIds, ineligibleMsgIds, baselineOrder){
  const delSet = new Set(eligibleDeletedIds || []);
  const ineligSet = ineligibleMsgIds || new Set();
  const isDropped = m => !m || !m.id || delSet.has(m.id) || ineligSet.has(m.id) ||
    (m.parentUserMsgId && (delSet.has(m.parentUserMsgId) || ineligSet.has(m.parentUserMsgId)));
  const poolById = new Map();
  const rawOrder = [];
  for (const arr of [msgs, archivedMsgs]){
    for (const m of (Array.isArray(arr) ? arr : [])){
      if (isDropped(m) || poolById.has(m.id)) continue;
      const cl = Object.assign({}, m);
      poolById.set(cl.id, cl);
      rawOrder.push(cl.id);
    }
  }
  // R16 P0-2: Reconstruct rehydrated messages strictly in `baselineOrder` FIRST (inserting any non-baseline
  // regenerated assistant immediately after its `parentUserMsgId`), followed by remaining post-baseline turns!
  const baseList = normalizeIdArr(baselineOrder);
  const baseSet = new Set(baseList);
  const out = [];
  const placed = new Set();
  for (const bid of baseList){
    if (!poolById.has(bid) || placed.has(bid)) continue;
    const bm = poolById.get(bid);
    out.push(bm);
    placed.add(bid);
    if (bm.role === "user"){
      for (const rid of rawOrder){
        if (placed.has(rid) || baseSet.has(rid)) continue;
        const rm = poolById.get(rid);
        if (rm && rm.role === "assistant" && rm.parentUserMsgId === bid){
          out.push(rm);
          placed.add(rid);
        }
      }
    }
  }
  for (const rid of rawOrder){
    if (placed.has(rid)) continue;
    const rm = poolById.get(rid);
    if (!rm) continue;
    let insertAt = out.length;
    if (rm.role === "assistant" && rm.parentUserMsgId){
      const pIdx = out.findIndex(x => x && x.id === rm.parentUserMsgId);
      if (pIdx >= 0) insertAt = pIdx + 1;
    }
    out.splice(insertAt, 0, rm);
    placed.add(rid);
  }
  return out;
}
// R16 P0-1/P0-2 + P2 Unification: ONE shared rescue-record builder used identically by fallback replay,
// direct IDB tombstone save, AND `syncChatsFromStorage()` rescue migration — guarantees stale local
// `deletedMsgIds` from ineligible pre-delete requests are NEVER re-applied, and archived baseline turns
// are ALWAYS restored in exact `baselineOrder`!
function buildRescuedChatRecord(params){
  const p = params || {};
  const evalRes = p.evalRes;
  if (!evalRes || !evalRes.eligible) return null;
  const stored = p.storedRec ? serializeChatRecord(p.storedRec) : null;
  const src = serializeChatRecord(p.srcRec || {});
  const tombTs = Number(p.tombTs) || 0;
  let allArchived = mergeArchivedMsgs(p.archivedMsgs, null);
  for (const r of (Array.isArray(p.reqs) ? p.reqs : [])){
    if (r && Array.isArray(r.archivedMsgs) && r.archivedMsgs.length){
      allArchived = mergeArchivedMsgs(allArchived, r.archivedMsgs);
    }
  }
  const baseOrder = [];
  const seenBase = new Set();
  const storedMsgIdSet = new Set(stored ? (stored.messages || []).map(m => m && m.id).filter(Boolean) : []);
  const eligOwnedSet = new Set(evalRes.eligibleOwnedIds || []);
  const pushBase = id => { if (id && !seenBase.has(id)){ seenBase.add(id); baseOrder.push(String(id)); } };
  if (stored) for (const m of (stored.messages || [])) if (m && m.id) pushBase(m.id);
  for (const r of (evalRes.eligibleReqs || [])){
    for (const id of (r.baselineMsgIds || [])) pushBase(id);
  }
  for (const r of (Array.isArray(p.reqs) ? p.reqs : [])){
    for (const id of (r && r.baselineMsgIds ? r.baselineMsgIds : [])) pushBase(id);
  }
  for (const id of (p.baselineOrder || [])) pushBase(id);
  for (const id of (evalRes.allowedBaselineIds || [])) pushBase(id);
  // R20 P0-1 + R21 P0-4: NEVER splice into an EMPTY `baseOrder` (preserves standalone legacy order!).
  // When `baseOrder` is non-empty, reposition EVERY missing historical Regenerate parent (`!storedMsgIdSet.has(pid)`
  // and `!eligOwnedSet.has(pid)`) relative to its nearest predecessor in `src.messages`, EVEN IF `seenBase`
  // already appended `pid` later from a request's `baselineMsgIds`!
  const missingHistoricalParents = new Set();
  for (const pid of (evalRes.eligibleRegenParentIds || [])){
    if (pid && !storedMsgIdSet.has(pid) && !eligOwnedSet.has(pid)) missingHistoricalParents.add(String(pid));
  }
  if (baseOrder.length && missingHistoricalParents.size){
    const srcPos = new Map();
    (src.messages || []).forEach((m, idx) => { if (m && m.id && !srcPos.has(m.id)) srcPos.set(m.id, idx); });
    for (const pid of missingHistoricalParents){
      const existingBi = baseOrder.indexOf(pid);
      if (existingBi >= 0) baseOrder.splice(existingBi, 1);
      seenBase.add(pid);
      const pPos = srcPos.has(pid) ? srcPos.get(pid) : -1;
      let insIdx = baseOrder.length;
      if (pPos >= 0){
        let lastPredBi = -1;
        for (let bi = 0; bi < baseOrder.length; bi++){
          const bPos = srcPos.has(baseOrder[bi]) ? srcPos.get(baseOrder[bi]) : -1;
          if (bPos >= 0 && bPos < pPos) lastPredBi = bi;
          if (bPos > pPos){ insIdx = bi; break; }
        }
        if (insIdx === baseOrder.length && lastPredBi >= 0){
          insIdx = lastPredBi + 1;
        }
      }
      baseOrder.splice(insIdx, 0, String(pid));
    }
  }
  for (const m of allArchived) if (m && m.id) pushBase(m.id);

  const restoredMsgs = rehydrateNonDeletedArchivedMsgs(
    src.messages, allArchived, evalRes.eligibleDeletedIds, evalRes.ineligibleMsgIds, baseOrder
  );
  const candMsgs = filterMessagesForRescue(restoredMsgs, stored, evalRes, tombTs);
  if (!candMsgs.length) return null;
  const recTitle = (stored && stored.title)
    ? stored.title
    : ((src.title && !src.title.endsWith(" (Recovered)"))
       ? (src.title + " (Recovered)")
       : (src.title || p.fallbackTitle || "Recovered Chat"));
  const cleanSrc = attachChatMeta({
    id: String(p.rescueId),
    title: recTitle,
    messages: candMsgs,
    deletedMsgIds: [],
    rev: src.rev || 0,
    updatedAt: src.updatedAt || 0
  });
  cleanSrc.unsavedIds = [];
  cleanSrc.pendingEditDeleteIds = [];
  return computeMergedRecord(cleanSrc, stored, {
    candidateMessages: candMsgs,
    ownedIds: evalRes.eligibleOwnedIds,
    baseIds: null,
    deletedMsgIds: evalRes.eligibleDeletedIds,
    insertAfterPredecessorIds: missingHistoricalParents
  });
}
// R21 P0-5/P0-6/P0-7: Unified edit-conflicted Regenerate separate-rescue classifier shared by fallback replay,
// direct IDB tombstone save, AND mid-stream `syncChatsFromStorage()`! Separates conflicted post-delete Regenerates
// (whose pre-delete parent `Q2` was explicitly deleted in `storedRec.deletedMsgIds`) independently from normal
// mergeable requests so neither overwrites the other and both persist cleanly!
function partitionConflictedRegenReqs(reqs, tombTs, storedRec, evalRes, evalOpts){
  if (!storedRec) return { conflictedReqs: [], sepEval: null };
  const eo = evalOpts || {};
  const storedDelSet = new Set((Array.isArray(storedRec.deletedMsgIds) ? storedRec.deletedMsgIds : []).filter(Boolean));
  if (!storedDelSet.size) return { conflictedReqs: [], sepEval: null };
  const eligIds = (evalRes && evalRes.eligibleReqIds) ? evalRes.eligibleReqIds : new Set();
  const list = (Array.isArray(reqs) ? reqs : []).map(cloneReqMeta).filter(Boolean);
  const candUserById = new Map();
  const addU = arr => {
    for (const m of (Array.isArray(arr) ? arr : [])){
      if (m && m.id && m.role === "user" && !candUserById.has(String(m.id))) candUserById.set(String(m.id), m);
    }
  };
  addU(eo.candidateMessages);
  addU(eo.archivedMsgs);
  for (const r of list) addU(r.archivedMsgs);
  const preDelOwned = new Set();
  for (const r of list){
    const sTs = Number(r.requestStartedAt) || 0;
    if (tombTs > 0 && ((sTs > 0 && sTs < tombTs) || (r.isLegacy && sTs <= 0))){
      for (const id of r.ownedIds) preDelOwned.add(id);
      if (r.createdUserMsgId) preDelOwned.add(r.createdUserMsgId);
    }
  }
  const conflictedReqs = [];
  for (const r of list){
    if (eligIds.has(r.reqId)) continue;
    if (!r.isRegenerate || !r.isUserInitiated || r.hadMirrorAtStart) continue;
    const startTs = Number(r.requestStartedAt) || 0;
    if (tombTs > 0 && ((startTs > 0 && startTs < tombTs) || (r.isLegacy && startTs <= 0))) continue;
    if (eo.isDirectIdbSave && !r.fromOutage && eo.hasDelMirrorNow && startTs <= tombTs) continue;
    const pid = r.parentUserMsgId ? String(r.parentUserMsgId) : "";
    if (!pid || !storedDelSet.has(pid) || preDelOwned.has(pid)) continue;
    const pMsg = candUserById.get(pid) || null;
    if (!pMsg) continue;
    const pTs = (typeof pMsg.createdAt === "number") ? pMsg.createdAt : 0;
    const inReqBase = !r.baselineMsgIds.length || r.baselineMsgIds.includes(pid);
    if (!inReqBase) continue;
    if (tombTs > 0 && pTs > 0 && pTs >= tombTs) continue;
    conflictedReqs.push(r);
  }
  if (!conflictedReqs.length) return { conflictedReqs: [], sepEval: null };
  const sepEvalInput = conflictedReqs.concat(list.filter(r => {
    const sTs = Number(r.requestStartedAt) || 0;
    return tombTs > 0 && ((sTs > 0 && sTs < tombTs) || (r.isLegacy && sTs <= 0));
  }));
  const sepEval = evaluateRequestsAgainstTombstone(sepEvalInput, tombTs, null, false, eo);
  if (!sepEval.eligible || !sepEval.canCreateNewRescue) return { conflictedReqs: [], sepEval: null };
  return { conflictedReqs, sepEval };
}
// R16 P0-4: Shared post-delete eligibility check used by BOTH direct IDB delete AND fallback delete
// so lock-delayed deletes NEVER wipe fallback save keys containing eligible requests started `>= deleteTs`!
function fallbackEntryHasPostDeleteEligibleReq(e, deleteTs){
  if (!e || e.kind !== "save" || !e.rec) return false;
  const delTs = Number(deleteTs) || 0;
  if (delTs <= 0) return false;
  const reqs = synthesizeLegacyReqMeta(e);
  if (!reqs.length) return false;
  const evalRes = evaluateRequestsAgainstTombstone(reqs, delTs, null, false);
  return Boolean(evalRes.eligible && evalRes.canCreateNewRescue);
}
// R15 P0-5: Strictly separate PRESERVING outage work from ALLOWING new inference requests!
// Returns true iff `cid` has an unverified `vxd_rescue_mirror` entry OR known pre-delete outage turns
// whose authoritative rescue chat `rc` has NOT yet been loaded & verified from IDB!
function isBlockedByUnverifiedRescueState(cid, tombTsHint){
  if (!cid) return false;
  const key = String(cid);
  const dm = readDelMirror();
  const rm = readRescueMirrorEntries();
  const re = rm[key];
  if (re && re.id && !dm[re.id]) return true;
  const effTomb = Number(tombTsHint || dm[key] || (re && re.tombTs) || 0);
  if (effTomb > 0){
    const reqs = getOutageReqs(key);
    for (const r of reqs){
      if (r.requestStartedAt > 0 && r.requestStartedAt < effTomb) return true;
    }
  }
  return false;
}
)HTML";

    static constexpr std::string_view kPart2g = R"HTML(function listFallbackKeys(){
  const keys = new Set();
  try {
    const raw = localStorage.getItem(FB_KEYS_INDEX);
    if (raw){
      const arr = JSON.parse(raw);
      if (Array.isArray(arr)){
        for (const k of arr){
          if (typeof k === "string" && (k.startsWith(FB_SAVE_PREFIX) || k.startsWith(FB_DEL_PREFIX)) && localStorage.getItem(k) !== null){
            keys.add(k);
          }
        }
      }
    }
  } catch {}
  try {
    if (typeof localStorage.length === "number" && typeof localStorage.key === "function"){
      for (let i = 0; i < localStorage.length; i++){
        const k = localStorage.key(i);
        if (k && (k.startsWith(FB_SAVE_PREFIX) || k.startsWith(FB_DEL_PREFIX))) keys.add(k);
      }
    }
  } catch {}
  return Array.from(keys);
}
function readFallbackEntries(){
  const entries = [];
  for (const k of listFallbackKeys()){
    try {
      const raw = localStorage.getItem(k);
      if (!raw) continue;
      const obj = JSON.parse(raw);
      if (!obj || !obj.chatId) continue;
      entries.push({
        key: k,
        kind: obj.kind || (k.startsWith(FB_DEL_PREFIX) ? "del" : "save"),
        chatId: String(obj.chatId),
        rec: obj.rec || null,
        ownedIds: obj.ownedIds || [],
        baseIds: obj.baseIds,
        deletedMsgIds: obj.deletedMsgIds || [],
        archivedMsgs: Array.isArray(obj.archivedMsgs) ? obj.archivedMsgs : [],
        requests: Array.isArray(obj.requests) ? obj.requests : null,
        hasUserTurn: (obj.hasUserTurn !== undefined) ? Boolean(obj.hasUserTurn) : undefined,
        isRegenerate: Boolean(obj.isRegenerate),
        isUserInitiated: (obj.isUserInitiated !== undefined) ? Boolean(obj.isUserInitiated) : undefined,
        requestStartedAt: Number(obj.requestStartedAt) || 0,
        lastUserTurnTs: Number(obj.lastUserTurnTs) || 0,
        parentUserMsgId: obj.parentUserMsgId ? String(obj.parentUserMsgId) : "",
        ts: obj.ts || 0,
        seq: obj.seq || 0
      });
    } catch {}
  }
  entries.sort((a, b) => (a.ts - b.ts) || (a.seq - b.seq));
  return entries;
}
function registerFallbackKey(k){
  const cur = listFallbackKeys();
  if (!cur.includes(k)) cur.push(k);
  localStorage.setItem(FB_KEYS_INDEX, JSON.stringify(cur));
}
function removeCommittedFallbackKeys(committedKeys){
  if (!committedKeys || !committedKeys.length) return;
  const delSet = new Set(committedKeys);
  for (const k of committedKeys){
    try { localStorage.removeItem(k); } catch {}
  }
  try {
    const rem = listFallbackKeys().filter(k => !delSet.has(k));
    if (rem.length) localStorage.setItem(FB_KEYS_INDEX, JSON.stringify(rem));
    else if (localStorage.getItem(FB_KEYS_INDEX) !== null) localStorage.removeItem(FB_KEYS_INDEX);
  } catch {}
}
function applyFallbackEntriesOverlay(byId, tombstones, markSaveFailed, orderOut){
  const entries = readFallbackEntries();
  for (const e of entries){
    if (e.kind === "del"){
      byId.delete(e.chatId);
      tombstones[e.chatId] = Math.max(tombstones[e.chatId] || 0, e.ts || Date.now());
    } else if (e.kind === "save" && e.rec){
      // R15 P0-6: Hydrate persisted `requests` & `baselineMsgIds` into `outageStateByChatId` / `idbBaselineByChatId`
      // so a freshly reopened tab during IDB outage retains full rescue eligibility BEFORE IDB replay removes fb keys!
      const eReqs = synthesizeLegacyReqMeta(e);
      for (const r of eReqs){
        recordOutageReq(e.chatId, r);
        if (r.baselineMsgIds && r.baselineMsgIds.length && !idbBaselineByChatId.has(String(e.chatId))){
          idbBaselineByChatId.set(String(e.chatId), r.baselineMsgIds.slice());
        }
      }
      if (tombstones[e.chatId]) continue;
      const prevWrap = byId.has(e.chatId) ? byId.get(e.chatId) : null;
      const prev = prevWrap ? serializeChatRecord(prevWrap) : null;
      // P0-1: Partial fallback records NEVER infer deletion from message absence (`baseIds: null`),
      // honoring ONLY explicit `deletedMsgIds` so concurrent 2-tab replies (`A2`, `A3`) never drop each other!
      const merged = computeMergedRecord(attachChatMeta(serializeChatRecord(e.rec)), prev, {
        candidateMessages: e.rec.messages,
        ownedIds: e.ownedIds,
        baseIds: null,
        deletedMsgIds: e.deletedMsgIds
      });
      // Preserve exact recorded revision when overlaying single snapshot onto empty base:
      if (!prev && e.rec.rev) merged.rev = e.rec.rev;
      if (!prev && e.rec.updatedAt) merged.updatedAt = e.rec.updatedAt;
      const wrapped = attachChatMeta(merged);
      wrapped._fromPartialFallback = true;
      const ownedSet = new Set([].concat((prevWrap && prevWrap._fbOwnedIds) || [], e.ownedIds || []));
      wrapped._fbOwnedIds = Array.from(ownedSet);
      if (markSaveFailed){
        wrapped.saveFailed = true;
        wrapped.saveErrorMsg = t("storageFull");
      }
      byId.set(e.chatId, wrapped);
      if (Array.isArray(orderOut)){
        const oi = orderOut.indexOf(e.chatId);
        if (oi >= 0) orderOut.splice(oi, 1);
        orderOut.unshift(e.chatId);
      }
    }
  }
}
function readIdbIndexObj(raw){
  if (raw && Array.isArray(raw.ids)){
    return {
      key: "index",
      ids: raw.ids.slice(),
      tombstones: Object.assign({}, raw.tombstones || {}),
      invalidatedFbKeys: Object.assign({}, raw.invalidatedFbKeys || {}),
      rescuedFrom: Object.assign({}, raw.rescuedFrom || {}),
      rescuedReqMap: Object.assign({}, raw.rescuedReqMap || {})
    };
  }
  return { key: "index", ids: [], tombstones: {}, invalidatedFbKeys: {}, rescuedFrom: {}, rescuedReqMap: {} };
}
function allocateRescueChatId(curIdx, origChatId){
  const existing = curIdx.rescuedFrom && curIdx.rescuedFrom[origChatId];
  if (existing && !curIdx.tombstones[existing]) return existing;
  const base = "c_rec_" + origChatId;
  if (!curIdx.tombstones[base] && !curIdx.ids.includes(base)) return base;
  let seq = 2;
  while (curIdx.tombstones[base + "_" + seq] || curIdx.ids.includes(base + "_" + seq)) seq++;
  return base + "_" + seq;
}
function allocateSeparateRescueChatId(curIdx, origChatId, excludeId, reqs){
  if (curIdx.rescuedReqMap && Array.isArray(reqs)){
    for (const r of reqs){
      const mapped = r && r.reqId ? curIdx.rescuedReqMap[r.reqId] : null;
      if (mapped && mapped !== excludeId && !curIdx.tombstones[mapped]) return mapped;
    }
  }
  const base = "c_rec_" + origChatId;
  let seq = 2;
  while (curIdx.tombstones[base + "_" + seq] || curIdx.ids.includes(base + "_" + seq) || (base + "_" + seq) === excludeId) seq++;
  return base + "_" + seq;
}
function isFbEntryInvalidatedForDeletedChat(curIdx, e){
  if (!e || !e.key) return true;
  if (curIdx.invalidatedFbKeys && curIdx.invalidatedFbKeys[e.key]) return true;
  try {
    if (localStorage.getItem(e.key) === null) return true;
  } catch {}
  return false;
}
)HTML";

    static constexpr std::string_view kPart2n = R"HTML(// R8 P0-1/P1-1 + R9 P0-1 + R10 P0-1/P0-2: Replay pending `vxd_fb_*` entries for ONE chat inside an active IDB `readwrite` tx.
// - Explicit fallback `del` skips prior saves and deletes directly.
// - If IDB already tombstoned `e.chatId`:
//   * Check INSIDE the IDB tx whether `e.key` was already invalidated by the delete transaction or already removed
//     from `localStorage` (prevents resurrecting pre-delete fallback snapshots as `"Q1 (Recovered)"`!).
//   * Otherwise (genuine post-delete outage turn when delete mirror/BroadcastChannel couldn't reach this tab),
//     rescue into a non-tombstoned rescue chat ID (NEVER deleting any existing tombstone on a previously deleted rescue chat!),
//     record `rescuedIdsByOrigChat.set(e.chatId, rescueId)` so an active `saveChat()` can merge `A2`/`Q3` in the SAME tx,
//     and push `e.key` to `committedKeys` ONLY inside `onsuccess` after IDB put succeeds!
function replayFallbackEntriesInIdbTx(chatStore, metaStore, curIdx, entries, onDone, failTx){
  const committedKeys = [];
  const rescuedIdsByOrigChat = new Map();
  // R15 P0-3: Process ALL fallback `del` entries FIRST to establish authoritative final `curIdx.tombstones`,
  // then evaluate EVERY `save` entry against `curIdx.tombstones` via the unified per-request eligibility engine
  // (NEVER discarding post-delete outage saves solely because a fallback delete record also exists!).
  const ordered = [];
  for (const e of entries) if (e && e.kind === "del") ordered.push(e);
  for (const e of entries) if (e && e.kind !== "del") ordered.push(e);
  const processNext = i => {
    if (i >= ordered.length){
      onDone(curIdx, committedKeys, rescuedIdsByOrigChat);
      return;
    }
    const e = ordered[i];
    if (e.kind === "del"){
      const delTs = Number(e.ts) || Date.now();
      const targets = resolveBidirectionalDeleteTargets(e.chatId, curIdx, readRescueMirror());
      const tSet = new Set(targets);
      curIdx.ids = curIdx.ids.filter(id => !tSet.has(id));
      for (const tid of targets){
        curIdx.tombstones[tid] = Math.max(curIdx.tombstones[tid] || 0, delTs);
        if (curIdx.rescuedFrom && curIdx.rescuedFrom[tid]) delete curIdx.rescuedFrom[tid];
      }
      if (curIdx.rescuedFrom){
        for (const orig of Object.keys(curIdx.rescuedFrom)){
          if (tSet.has(curIdx.rescuedFrom[orig])) delete curIdx.rescuedFrom[orig];
        }
      }
      if (curIdx.rescuedReqMap){
        for (const rqid of Object.keys(curIdx.rescuedReqMap)){
          if (tSet.has(curIdx.rescuedReqMap[rqid])) delete curIdx.rescuedReqMap[rqid];
        }
      }
      const delNext = ti => {
        if (ti >= targets.length){ committedKeys.push(e.key); processNext(i + 1); return; }
        const dReq = chatStore.delete(targets[ti]);
        dReq.onerror = () => failTx(dReq.error);
        dReq.onsuccess = () => delNext(ti + 1);
      };
      delNext(0);
      return;
    }
    if (!e.rec){
      committedKeys.push(e.key);
      processNext(i + 1);
      return;
    }
    if (curIdx.tombstones[e.chatId]){
      if (isFbEntryInvalidatedForDeletedChat(curIdx, e)){
        committedKeys.push(e.key);
        processNext(i + 1);
        return;
      }
      const existingRescue = curIdx.rescuedFrom && curIdx.rescuedFrom[e.chatId];
      const hasActiveRescue = Boolean(existingRescue && !curIdx.tombstones[existingRescue]);
      const tombTs = Number(curIdx.tombstones[e.chatId]) || 0;
      const hasSavedTurns = Array.isArray(e.rec.messages) && e.rec.messages.length > 0;
      if (!hasSavedTurns){
        committedKeys.push(e.key);
        processNext(i + 1);
        return;
      }
      const rescueId = rescuedIdsByOrigChat.get(e.chatId) || allocateRescueChatId(curIdx, e.chatId);
      const gRec = chatStore.get(rescueId);
      gRec.onerror = () => failTx(gRec.error);
      gRec.onsuccess = () => {
        const storedRec = gRec.result ? serializeChatRecord(gRec.result) : null;
        // R14 P0-1/P0-2 + R15 P0-1 + R17 P0-5/P0-6: Synthesize legacy per-request provenance WITH `storedRec`
        // so standalone non-Regen pre-delete assistants pair their missing parent `Q2` AND multi-group legacy
        // Regenerates match ONLY their verified replacement target IDs from `storedRec`!
        const reqs = synthesizeLegacyReqMeta(e, storedRec);
        const evalOpts = { candidateMessages: e.rec.messages, archivedMsgs: e.archivedMsgs };
        const evalRes = evaluateRequestsAgainstTombstone(reqs, tombTs, storedRec, Boolean(hasActiveRescue || storedRec), evalOpts);
        const rescued = buildRescuedChatRecord({
          rescueId,
          srcRec: e.rec,
          storedRec,
          evalRes,
          tombTs,
          reqs,
          archivedMsgs: e.archivedMsgs
        });
        // R21 P0-5/P0-7: Partition edit-conflicted eligible Regenerates INDEPENDENTLY (NEVER inside `if (!rescued)`!)
        // so mixed fallbacks containing BOTH normal `A1-new` AND edit-conflicted `A2-new` persist BOTH records
        // before marking `e.key` committed, and record `curIdx.rescuedReqMap[reqId] = sepId` for tab migration!
        const { conflictedReqs, sepEval } = partitionConflictedRegenReqs(reqs, tombTs, storedRec, evalRes, evalOpts);
        let sepId = null;
        let sepRec = null;
        if (sepEval && conflictedReqs.length){
          sepId = allocateSeparateRescueChatId(curIdx, e.chatId, rescueId, conflictedReqs);
          sepRec = buildRescuedChatRecord({
            rescueId: sepId,
            srcRec: e.rec,
            storedRec: null,
            evalRes: sepEval,
            tombTs,
            reqs: conflictedReqs,
            archivedMsgs: e.archivedMsgs
          });
        }
        const finishFbEntry = () => {
          committedKeys.push(e.key);
          processNext(i + 1);
        };
        const writeSepIfNeeded = () => {
          if (!sepRec){ finishFbEntry(); return; }
          const pSep = chatStore.put(sepRec);
          pSep.onerror = () => failTx(pSep.error);
          pSep.onsuccess = () => {
            if (!curIdx.rescuedReqMap) curIdx.rescuedReqMap = {};
            for (const cr of conflictedReqs) curIdx.rescuedReqMap[cr.reqId] = sepId;
            curIdx.ids = [sepId].concat(curIdx.ids.filter(id => id !== sepId && !curIdx.tombstones[id]));
            finishFbEntry();
          };
        };
        if (rescued){
          const pRec = chatStore.put(rescued);
          pRec.onerror = () => failTx(pRec.error);
          pRec.onsuccess = () => {
            rescuedIdsByOrigChat.set(e.chatId, rescueId);
            curIdx.rescuedFrom[e.chatId] = rescueId;
            curIdx.ids = [rescueId].concat(curIdx.ids.filter(id => id !== rescueId && !curIdx.tombstones[id]));
            writeSepIfNeeded();
          };
        } else {
          writeSepIfNeeded();
        }
      };
      return;
    }
    const gReq = chatStore.get(e.chatId);
    gReq.onerror = () => failTx(gReq.error);
    gReq.onsuccess = () => {
      const stored = gReq.result ? serializeChatRecord(gReq.result) : null;
      const rec = computeMergedRecord(attachChatMeta(serializeChatRecord(e.rec)), stored, {
        candidateMessages: e.rec.messages,
        ownedIds: e.ownedIds,
        baseIds: null,
        deletedMsgIds: e.deletedMsgIds
      });
      const pReq = chatStore.put(rec);
      pReq.onerror = () => failTx(pReq.error);
      pReq.onsuccess = () => {
        curIdx.ids = [e.chatId].concat(curIdx.ids.filter(id => id !== e.chatId && !curIdx.tombstones[id]));
        committedKeys.push(e.key);
        processNext(i + 1);
      };
    };
  };
  processNext(0);
}
async function reconcileFallbackWritesToIdb(){
  const entries = readFallbackEntries();
  if (!entries.length) return { ok: true, count: 0 };
  // P1-1: Isolate fallback replay strictly per `chatId` (one `readwrite` tx per chat) so one unrecoverable
  // huge chat hitting IDB quota NEVER rolls back recovery of unrelated chats!
  const byChat = new Map();
  for (const e of entries){
    if (!byChat.has(e.chatId)) byChat.set(e.chatId, []);
    byChat.get(e.chatId).push(e);
  }
  let okCount = 0;
  let allOk = true;
  for (const [chatId, chatEntries] of byChat.entries()){
    const txRes = await runIdbTx("readwrite", (chatStore, metaStore, setRes, failTx) => {
      const idxReq = metaStore.get("index");
      idxReq.onerror = () => failTx(idxReq.error);
      idxReq.onsuccess = () => {
        const curIdx = readIdbIndexObj(idxReq.result);
        // R10 P0-1: Re-read fallback entries INSIDE the active IDB tx so keys removed by a concurrent delete
        // while waiting for the tx lock are NEVER rescued as stale pre-delete snapshots!
        const liveEntries = readFallbackEntries().filter(e => e.chatId === chatId);
        const replayList = liveEntries.length ? liveEntries : chatEntries.filter(e => {
          try { return localStorage.getItem(e.key) !== null; } catch { return false; }
        });
        replayFallbackEntriesInIdbTx(chatStore, metaStore, curIdx, replayList, (finalIdx, committedKeys) => {
          const putIdx = metaStore.put(finalIdx);
          putIdx.onerror = () => failTx(putIdx.error);
          putIdx.onsuccess = () => setRes({ committedKeys, rescuedFrom: finalIdx.rescuedFrom, tombstones: finalIdx.tombstones });
        }, failTx);
      };
    });
    if (txRes.ok && txRes.value && Array.isArray(txRes.value.committedKeys)){
      removeCommittedFallbackKeys(txRes.value.committedKeys);
      syncRescueMirror(txRes.value.rescuedFrom, txRes.value.tombstones);
      okCount += txRes.value.committedKeys.length;
    } else {
      allOk = false;
    }
  }
  return { ok: allOk, count: okCount };
}
)HTML";

    static constexpr std::string_view kPart2c = R"HTML(function cleanupLegacyLocalStorage(knownIds){
  try {
    const toRemove = new Set([LEGACY_CHATS_KEY, CHAT_INDEX_KEY]);
    for (const id of (knownIds || [])){
      if (id) toRemove.add(CHAT_KEY_PREFIX + id);
    }
    if (typeof localStorage.length === "number" && typeof localStorage.key === "function"){
      for (let i = 0; i < localStorage.length; i++){
        const k = localStorage.key(i);
        if (k && k.startsWith(CHAT_KEY_PREFIX) && k !== CHAT_MIGRATED_KEY){
          toRemove.add(k);
        }
      }
    }
    for (const k of toRemove){
      try { if (localStorage.getItem(k) !== null) localStorage.removeItem(k); } catch {}
    }
    try { localStorage.setItem(CHAT_MIGRATED_KEY, "1"); } catch {}
  } catch {}
}
function migrateLegacyChatsOnce(){
  if (legacyMigrationAttempted) return Promise.resolve(false);
  legacyMigrationAttempted = true;
  return openChatDb().then(async db => {
    if (db){
      const lsIdx = readChatIndex();
      const lsV2 = [];
      for (const id of lsIdx.ids){
        const c = readStoredChat(id);
        if (c) lsV2.push(serializeChatRecord(c));
      }
      const oldLegacy = readLegacyChatsRaw().map(serializeChatRecord);
      const knownIds = lsIdx.ids.concat(oldLegacy.map(x => x.id));
      const txRes = await runIdbTx("readwrite", (chatStore, metaStore, setRes, failTx) => {
        const migReq = metaStore.get(IDB_MIGRATED_META_KEY);
        migReq.onerror = () => failTx(migReq.error);
        migReq.onsuccess = () => {
          if (migReq.result && migReq.result.done){
            setRes({ alreadyDone: true });
            return;
          }
          const idxReq = metaStore.get("index");
          idxReq.onerror = () => failTx(idxReq.error);
          idxReq.onsuccess = () => {
            const curIdx = readIdbIndexObj(idxReq.result);
            for (const tk of Object.keys(lsIdx.tombstones || {})){
              curIdx.tombstones[tk] = Math.max(curIdx.tombstones[tk] || 0, lsIdx.tombstones[tk] || 0);
            }
            const pending = lsV2.concat(oldLegacy);
            const processNext = i => {
              if (i >= pending.length){
                const putIdx = metaStore.put(curIdx);
                putIdx.onerror = () => failTx(putIdx.error);
                putIdx.onsuccess = () => {
                  const putMig = metaStore.put({ key: IDB_MIGRATED_META_KEY, done: true, at: Date.now() });
                  putMig.onerror = () => failTx(putMig.error);
                  putMig.onsuccess = () => setRes({ alreadyDone: false });
                };
                return;
              }
              const item = pending[i];
              if (curIdx.tombstones[item.id]){ processNext(i + 1); return; }
              const gReq = chatStore.get(item.id);
              gReq.onerror = () => failTx(gReq.error);
              gReq.onsuccess = () => {
                if (!gReq.result){
                  const pReq = chatStore.put(item);
                  pReq.onerror = () => failTx(pReq.error);
                  pReq.onsuccess = () => {
                    if (!curIdx.ids.includes(item.id)) curIdx.ids.push(item.id);
                    processNext(i + 1);
                  };
                } else {
                  if (!curIdx.ids.includes(item.id)) curIdx.ids.push(item.id);
                  processNext(i + 1);
                }
              };
            };
            processNext(0);
          };
        };
      });
      if (txRes.ok){
        cleanupLegacyLocalStorage(knownIds);
        // P0-1: Reconcile any post-migration IDB-outage fallback saves (`vxd_fb_*`) into IDB!
        await reconcileFallbackWritesToIdb();
        return true;
      }
      legacyMigrationAttempted = false;
      return false;
    }
    return withChatStoreLock(() => {
      if (localStorage.getItem(CHAT_MIGRATED_KEY) === "1") return true;
      if (!localStorage.getItem(LEGACY_CHATS_KEY)){
        if (localStorage.getItem(CHAT_INDEX_KEY)){
          try { localStorage.setItem(CHAT_MIGRATED_KEY, "1"); } catch {}
        }
        return true;
      }
      const oldChats = readLegacyChatsRaw().map(serializeChatRecord);
      const writtenKeys = [];
      const hadIndex = localStorage.getItem(CHAT_INDEX_KEY) !== null;
      const prevIndexRaw = hadIndex ? localStorage.getItem(CHAT_INDEX_KEY) : null;
      try {
        const idx = hadIndex ? readChatIndex() : { ids: [], tombstones: {} };
        for (const item of oldChats){
          if (idx.tombstones[item.id]) continue;
          const k = CHAT_KEY_PREFIX + item.id;
          if (localStorage.getItem(k) === null){
            localStorage.setItem(k, JSON.stringify(item));
            writtenKeys.push(k);
          }
          if (!idx.ids.includes(item.id)) idx.ids.push(item.id);
        }
        localStorage.setItem(CHAT_INDEX_KEY, JSON.stringify(idx));
        localStorage.setItem(CHAT_MIGRATED_KEY, "1");
        localStorage.removeItem(LEGACY_CHATS_KEY);
        return true;
      } catch {
        for (const k of writtenKeys){ try { localStorage.removeItem(k); } catch {} }
        try {
          if (hadIndex && prevIndexRaw !== null) localStorage.setItem(CHAT_INDEX_KEY, prevIndexRaw);
          else if (!hadIndex) localStorage.removeItem(CHAT_INDEX_KEY);
        } catch {}
        try { localStorage.removeItem(CHAT_MIGRATED_KEY); } catch {}
        return false;
      }
    });
  });
}
// Pure read-only localStorage loader returning merged `{ chats, idx }` including ALL `vxd_fb_del_*`,
// `vxd_del_mirror`, and live `BroadcastChannel` deletion tombstones (R7 P0-3 + R8 P0-2)!
function loadChatsAndIndexFromStorage(){
  const idx = readChatIndex();
  const tombstones = Object.assign({}, idx.tombstones || {});
  const delMirror = readDelMirror();
  for (const k of Object.keys(delMirror)) tombstones[k] = Math.max(tombstones[k] || 0, delMirror[k] || 0);
  const rescueEntries = readRescueMirrorEntries();
  const rescuedFrom = {};
  for (const orig of Object.keys(rescueEntries)){
    const re = rescueEntries[orig];
    if (re && re.id && !tombstones[re.id]){
      rescuedFrom[orig] = re.id;
      tombstones[orig] = Math.max(tombstones[orig] || 0, re.tombTs || 1);
    }
  }
  const byId = new Map();
  const order = [];
  for (const id of idx.ids){
    if (tombstones[id]) continue;
    const c = readStoredChat(id);
    if (c && !byId.has(c.id)){ byId.set(c.id, c); order.push(c.id); }
  }
  if (localStorage.getItem(LEGACY_CHATS_KEY)){
    for (const lc of readLegacyChatsRaw()){
      if (tombstones[lc.id] || byId.has(lc.id)) continue;
      const v2 = readStoredChat(lc.id);
      byId.set(lc.id, v2 || lc);
      order.push(lc.id);
    }
  }
  applyFallbackEntriesOverlay(byId, tombstones, false, order);
  const out = [];
  const seen = new Set();
  for (const id of order){
    if (!tombstones[id] && byId.has(id)){ out.push(byId.get(id)); seen.add(id); }
  }
  for (const [id, c] of byId.entries()){
    if (!tombstones[id] && !seen.has(id)){ out.push(c); seen.add(id); }
  }
  return { chats: out, idx: { ids: out.map(c => c.id), tombstones, rescuedFrom } };
}
function loadChatsFromStorage(){
  return loadChatsAndIndexFromStorage().chats;
}
async function loadChatsFromStoreAsync(){
  flushPendingDelMirror();
  let fbReconcileFailed = false;
  if (listFallbackKeys().length){
    const recRes = await reconcileFallbackWritesToIdb();
    if (!recRes.ok) fbReconcileFailed = true;
  }
  const txRes = await runIdbTx("readonly", (chatStore, metaStore, setRes, failTx) => {
    const idxReq = metaStore.get("index");
    const migReq = metaStore.get(IDB_MIGRATED_META_KEY);
    const allReq = chatStore.getAll();
    let gotIdx = false, gotMig = false, gotAll = false;
    let idxVal = { ids: [], tombstones: {}, rescuedFrom: {} }, migDone = false, allVal = [];
    const finish = () => { if (gotIdx && gotMig && gotAll) setRes({ idx: idxVal, migratedV2: migDone, all: allVal }); };
    idxReq.onerror = () => failTx(idxReq.error);
    migReq.onerror = () => failTx(migReq.error);
    allReq.onerror = () => failTx(allReq.error);
    idxReq.onsuccess = () => {
      idxVal = readIdbIndexObj(idxReq.result);
      gotIdx = true; finish();
    };
    migReq.onsuccess = () => { migDone = Boolean(migReq.result && migReq.result.done); gotMig = true; finish(); };
    allReq.onsuccess = () => { allVal = Array.isArray(allReq.result) ? allReq.result : []; gotAll = true; finish(); };
  });
  if (txRes.useFallback || !txRes.ok){
    const ls = loadChatsAndIndexFromStorage();
    return { idx: ls.idx, migratedV2: false, chats: ls.chats, fromPartialFallback: true };
  }
  const idx = txRes.value.idx;
  syncRescueMirror(idx.rescuedFrom, idx.tombstones);
  const migratedV2 = Boolean(txRes.value.migratedV2);
  const byId = new Map();
  for (const raw of txRes.value.all){
    if (raw && raw.id && !idx.tombstones[raw.id]){
      const wrapped = attachChatMeta(serializeChatRecord(raw));
      byId.set(String(raw.id), wrapped);
      idbBaselineByChatId.set(String(raw.id), wrapped.persistedIds.slice());
    }
  }
  if (fbReconcileFailed && listFallbackKeys().length){
    applyFallbackEntriesOverlay(byId, idx.tombstones, true);
  }
  const out = [];
  const seen = new Set();
  for (const id of idx.ids){
    if (!idx.tombstones[id] && byId.has(id)){ out.push(byId.get(id)); seen.add(id); }
  }
  for (const [id, c] of byId.entries()){
    if (!idx.tombstones[id] && !seen.has(id)){ out.push(c); seen.add(id); }
  }
  // P0-2: Once IDB migration commits `migrated_v2`, NEVER read legacy localStorage as a supplement
  // (prevents deleted chats from resurrecting after 30-day tombstone expiry!).
  if (!migratedV2){
    for (const lc of loadChatsFromStorage()){
      if (!idx.tombstones[lc.id] && !seen.has(lc.id)){ out.push(lc); seen.add(lc.id); }
    }
  }
  return { idx, migratedV2, chats: out, fromPartialFallback: false };
}
let chats = loadChatsFromStorage().map(c => { c._bootFromLs = true; return c; });
if (!chats.length) chats = [makeBlankChat()];
let activeChatId = chats[0].id;
let pendingImages = [];
const chatDrafts = new Map();
const inFlightImageReads = new Map();
const activeImageReads = new Set();
let syncSubmitSeq = 0;
const pendingSyncSubmits = new Map();
let editingState = null;
let editSessionSeq = 0;
let serverBannerMsg = "";
let lastDeleteErrorMsg = "";
const activeRuns = new Map();
const pendingSaveChats = new Set();
let chatGen = 0;
let loadedModelId = "";
let serverInfo = { model: "default", vision: false, max_context: 4096, loaded: false, router_mode: false };

const $ = id => document.getElementById(id);
const chatEl = $("chat"), promptEl = $("promptBox"), sendBtn = $("sendBtn");

function t(k){ return (I18N[lang] || I18N.en)[k] || k; }
function activeChat(){ return chats.find(c => c.id === activeChatId) || chats[0]; }
function updateSendBtnForActive(){
  const running = activeRuns.has(activeChatId);
  sendBtn.textContent = running ? t("stop") : t("send");
  sendBtn.className = running ? "danger" : "";
}
function saveCurrentDraft(){
  if (!activeChatId) return;
  const txt = promptEl.value || "";
  if (txt || pendingImages.length){
    chatDrafts.set(activeChatId, { text: txt, images: pendingImages.slice() });
  } else {
    chatDrafts.delete(activeChatId);
  }
}
function restoreDraftFor(chatId){
  const dr = chatDrafts.get(chatId);
  promptEl.value = dr ? (dr.text || "") : "";
  promptEl.style.height = "auto";
  pendingImages = dr ? (dr.images || []).slice() : [];
  renderImageStrip();
}
function chatHasStorageIssue(c){
  return Boolean(c && (c.saveFailed || (c.unsavedIds && c.unsavedIds.length) || (c.pendingEditDeleteIds && c.pendingEditDeleteIds.length)));
}
function refreshLoadBanner(){
  const b = $("loadBanner");
  const c = activeChat();
  if (serverBannerMsg){
    b.textContent = serverBannerMsg;
    b.classList.add("show");
  } else if (lastDeleteErrorMsg){
    b.textContent = lastDeleteErrorMsg;
    b.classList.add("show");
  } else if (chatHasStorageIssue(c)){
    b.textContent = (c && c.saveErrorMsg) || t("storageFull");
    b.classList.add("show");
  } else {
    b.classList.remove("show");
  }
}
// P0-1..P0-4 + CX R4 P0-1: Atomic message-ID/parent/deletedMsgIds merge (inserts replies strictly right after parentUserMsgId!).
)HTML";

    static constexpr std::string_view kPart2d = R"HTML(function mergeChatMessages(storedMsgs, localMsgs, ownedIds, baseIds, deletedIds, insertAfterPredecessorIds){
  const owned = new Set(ownedIds || []);
  const baseSet = baseIds ? new Set(baseIds) : null;
  const delSet = new Set(deletedIds || []);
  const predAnchorSet = (insertAfterPredecessorIds && insertAfterPredecessorIds.size) ? insertAfterPredecessorIds : null;
  const isDeleted = m => !m || delSet.has(m.id) || (m.parentUserMsgId && delSet.has(m.parentUserMsgId));
  const merged = storedMsgs.filter(m => !isDeleted(m)).map(m => Object.assign({}, m));
  const rebuildPos = () => {
    const map = new Map();
    for (let i = 0; i < merged.length; i++) map.set(merged[i].id, i);
    return map;
  };
  let posById = rebuildPos();
  for (let i = 0; i < localMsgs.length; i++){
    const lm = localMsgs[i];
    if (isDeleted(lm)) continue;
    if (posById.has(lm.id)){
      if (owned.has(lm.id)){
        merged[posById.get(lm.id)] = Object.assign({}, lm);
      }
    } else {
      if (baseSet && baseSet.has(lm.id) && !owned.has(lm.id)) continue;
      if (lm.role === "assistant" && lm.parentUserMsgId && !posById.has(lm.parentUserMsgId)) continue;
      let insertAt = merged.length;
      if (lm.role === "assistant" && lm.parentUserMsgId && posById.has(lm.parentUserMsgId)){
        insertAt = posById.get(lm.parentUserMsgId) + 1;
      } else if (predAnchorSet && predAnchorSet.has(lm.id)){
        // R20 P0-4: Place a rescued pre-delete Regenerate parent (`Q2`) right after its nearest preceding turn
        // (`A1`) instead of after post-delete turns (`Q3/A3`) created by a shorter-baseline tab!
        insertAt = 0;
        for (let j = i - 1; j >= 0; j--){
          const prevId = localMsgs[j] && localMsgs[j].id;
          if (prevId && posById.has(prevId)){
            insertAt = posById.get(prevId) + 1;
            while (insertAt < merged.length && merged[insertAt] && merged[insertAt].role === "assistant" &&
                   merged[insertAt].parentUserMsgId === prevId){
              insertAt++;
            }
            break;
          }
        }
      } else {
        for (let j = i + 1; j < localMsgs.length; j++){
          const nextId = localMsgs[j] && localMsgs[j].id;
          if (nextId && posById.has(nextId)){
            insertAt = posById.get(nextId);
            break;
          }
        }
      }
      merged.splice(insertAt, 0, Object.assign({}, lm));
      posById = rebuildPos();
    }
  }
  return merged;
}
function computeMergedRecord(chat, stored, o){
  const srcMsgs = normalizeChatMessages(chat.id, o.candidateMessages || chat.messages);
  const owned = [].concat(o.ownedIds || [], chat.unsavedIds || []);
  const baseIds = (o.baseIds !== undefined) ? o.baseIds : (chat.persistedIds || []);
  const reqDel = [].concat(chat.pendingEditDeleteIds || [], o.deletedMsgIds || []);
  const mergedDel = normalizeDeletedMsgIds(
    [].concat(stored ? (stored.deletedMsgIds || []) : [], chat.deletedMsgIds || [], reqDel)
  );
  let mergedMsgs;
  if (stored){
    mergedMsgs = mergeChatMessages(stored.messages, srcMsgs, owned, baseIds, mergedDel, o.insertAfterPredecessorIds);
  } else {
    const delSet = new Set(mergedDel);
    mergedMsgs = srcMsgs.filter(m => !delSet.has(m.id) && !(m.parentUserMsgId && delSet.has(m.parentUserMsgId)));
  }
  const storedRev = stored ? (stored.rev || 0) : 0;
  const localRev = chat.rev || 0;
  return {
    id: String(chat.id),
    title: chat.title || (stored && stored.title) || "",
    messages: mergedMsgs,
    deletedMsgIds: mergedDel,
    rev: Math.max(storedRev, localRev) + 1,
    updatedAt: Math.max(Date.now(), stored ? ((stored.updatedAt || 0) + 1) : 0)
  };
}
function applySaveSuccess(chat, rec, fromIdb){
  chat.title = rec.title;
  chat.messages = rec.messages;
  chat.deletedMsgIds = rec.deletedMsgIds;
  chat.rev = rec.rev;
  chat.updatedAt = rec.updatedAt;
  chat.persistedIds = rec.messages.map(m => m.id).filter(Boolean);
  chat.unsavedIds = [];
  chat.pendingEditDeleteIds = [];
  chat.saveFailed = false;
  chat.saveErrorMsg = "";
  chat._bootFromLs = false;
  if (rec.messages && rec.messages.length) chat._autoBlankOriginId = null;
  if (fromIdb){
    idbBaselineByChatId.set(String(chat.id), chat.persistedIds.slice());
    clearOutageState(chat.id);
  }
  const ci = chats.findIndex(x => x.id === chat.id);
  if (ci >= 0) chats[ci] = chat; else chats.unshift(chat);
  refreshLoadBanner();
  notifyOtherTabs(chat.id);
  return { ok: true, rev: rec.rev };
}
function applySaveQuotaFailure(chat, o){
  const uSet = new Set(chat.unsavedIds || []);
  for (const id of (o.ownedIds || [])) if (id) uSet.add(id);
  chat.unsavedIds = Array.from(uSet);
  const dSet = new Set(chat.pendingEditDeleteIds || []);
  for (const id of (o.deletedMsgIds || [])) if (id) dSet.add(id);
  chat.pendingEditDeleteIds = Array.from(dSet);
  if (Array.isArray(o.requests) && o.requests.length){
    for (const r of o.requests) recordOutageReq(chat.id, Object.assign({}, r, { fromOutage: true }));
  } else {
    recordOutageReq(chat.id, Object.assign(buildSaveReqMeta(o, chat, chat.id), { fromOutage: true }));
  }
  const activeRunForQuota = activeRuns.get(String(chat.id));
  if (activeRunForQuota && (!o.reqId || activeRunForQuota.reqId === o.reqId)){
    activeRunForQuota.fromOutage = true;
  }
  chat.saveFailed = true;
  chat.saveErrorMsg = t("storageFull");
  refreshLoadBanner();
  return { ok: false, reason: "quota" };
}
// R19 P0-2/P0-3/P0-4: Per-chat live draft capture, pending-submit snapshot retention across any sync caller
// (including preceding `storage` events & chat switches), and active FileReader ownership transfer!
function hasPendingSubmitForChat(cid){
  if (!cid || !pendingSyncSubmits.size) return false;
  const key = String(cid);
  for (const entry of pendingSyncSubmits.values()){
    if (entry.currentChatId === key && !entry.removedBySync) return true;
  }
  return false;
}
function leaveActiveChatComposer(){
  if (editingState){
    // R20 P0-3: If an Edit submit is awaiting sync on `activeChatId`, save the modified live composer `(Q5, img5)`
    // into `chatDrafts` BEFORE `clearEditMode(true)` wipes it so chat switches & `+ New Chat` never lose it!
    if (hasPendingSubmitForChat(activeChatId)) saveCurrentDraft();
    clearEditMode(true);
  } else {
    saveCurrentDraft();
  }
}
function captureLiveDraftForChat(cid){
  if (!cid) return { text: "", images: [] };
  if (activeChatId === cid){
    return { text: promptEl.value || "", images: pendingImages.slice() };
  }
  const dr = chatDrafts.get(cid);
  return dr ? { text: dr.text || "", images: (dr.images || []).slice() } : { text: "", images: [] };
}
function capturePendingSubmitsBeforeRemoval(cid){
  if (!cid || !pendingSyncSubmits.size) return;
  const key = String(cid);
  let snap = null;
  let reads = null;
  for (const entry of pendingSyncSubmits.values()){
    if (entry.currentChatId === key && !entry.removedBySync){
      if (!snap) snap = captureLiveDraftForChat(key);
      if (!reads){
        reads = [];
        for (const rOwner of activeImageReads){
          if (rOwner && rOwner.chatId === key) reads.push(rOwner);
        }
      }
      entry.capturedLiveDraft = { text: snap.text, images: snap.images.slice() };
      entry.capturedImageReads = reads.slice();
      entry.removedBySync = true;
    }
  }
}
function rehomeActiveImageReads(fromChatId, toChatId, capturedReads){
  if (!fromChatId || !toChatId || fromChatId === toChatId) return;
  const fromKey = String(fromChatId);
  const toKey = String(toChatId);
  const toMove = new Set();
  for (const rOwner of (Array.isArray(capturedReads) ? capturedReads : [])){
    if (rOwner && activeImageReads.has(rOwner) && rOwner.chatId === fromKey) toMove.add(rOwner);
  }
  for (const rOwner of activeImageReads){
    if (rOwner && rOwner.chatId === fromKey) toMove.add(rOwner);
  }
  if (!toMove.size) return;
  for (const rOwner of toMove){
    rOwner.chatId = toKey;
  }
  const prevFrom = inFlightImageReads.get(fromKey) || 0;
  const movedCnt = toMove.size;
  const remFrom = prevFrom - movedCnt;
  if (remFrom <= 0) inFlightImageReads.delete(fromKey);
  else inFlightImageReads.set(fromKey, remFrom);
  inFlightImageReads.set(toKey, (inFlightImageReads.get(toKey) || 0) + movedCnt);
}
// P0-2 + R11 P0-1 + R13 P0-1 + R19 P0-2/P0-3: Unified chat removal helper used across local delete, remote sync
// delete, AND save-time `applyTombstonedChat()` so deleted Chat A's unsent draft & pendingImages can NEVER leak
// into Chat B's composer, while any pending submit captures A's exact live draft & in-flight image reads first!
function removeDeletedChatFromUi(chatId, opts){
  const o = opts || {};
  capturePendingSubmitsBeforeRemoval(chatId);
  const wasActive = (activeChatId === chatId);
  const run = activeRuns.get(chatId);
  if (run){ run.abortedByTombstone = true; activeRuns.delete(chatId); try { run.ctrl.abort(); } catch {} }
  if (editingState && editingState.chatId === chatId) clearEditMode(true);
  if (wasActive){
    chatGen++;
    promptEl.value = "";
    promptEl.style.height = "auto";
    pendingImages = [];
    renderImageStrip();
  }
  chatDrafts.delete(chatId);
  clearOutageState(chatId);
  idbBaselineByChatId.delete(String(chatId));
  chats = chats.filter(x => x.id !== chatId);
  const createdBlank = !chats.length;
  let newChatId = null;
  if (createdBlank){
    const blank = makeBlankChat();
    blank._autoBlankOriginId = String(chatId);
    newChatId = blank.id;
    chats = [blank];
  }
  if (wasActive || !chats.some(x => x.id === activeChatId)){
    activeChatId = chats[0].id;
    restoreDraftFor(activeChatId);
  }
  if (!o.deferRender){
    updateSendBtnForActive();
    refreshLoadBanner();
    renderSidebar();
    renderChat();
  }
  const rmRes = { createdBlank, newChatId };
  for (const entry of pendingSyncSubmits.values()){
    if (entry.currentChatId === String(chatId) && entry.removedBySync && !entry.delRes){
      entry.delRes = rmRes;
    }
  }
  return rmRes;
}
// R11 P0-2 + R12 P1-1 + R17 P0-1 + R19 P0-2/P0-3: Migrate live in-memory chat state cleanly from `origCid` to `rescueId`,
// migrating ONLY active streams whose `runToken.reqId` is verified in `eligibleReqIds` and updating pending submits!
function migrateChatIdInMemory(origCid, rescueId, eligibleReqIds){
  const run = activeRuns.get(origCid);
  if (run){
    const runEligible = !eligibleReqIds || (run.reqId && eligibleReqIds.has(run.reqId));
    activeRuns.delete(origCid);
    if (runEligible){
      run.chatId = rescueId;
      activeRuns.set(rescueId, run);
    } else {
      run.abortedByTombstone = true;
      if (run.reqId) removeOutageReq(origCid, run.reqId);
      try { run.ctrl.abort(); } catch {}
    }
  }
  if (pendingSaveChats.has(origCid)){
    pendingSaveChats.delete(origCid);
    pendingSaveChats.add(rescueId);
  }
  rehomeActiveImageReads(origCid, rescueId);
  if (editingState && editingState.chatId === origCid) editingState.chatId = rescueId;
  if (chatDrafts.has(origCid)){
    const d = chatDrafts.get(origCid);
    chatDrafts.delete(origCid);
    if (!chatDrafts.has(rescueId)) chatDrafts.set(rescueId, d);
  }
  for (const entry of pendingSyncSubmits.values()){
    if (entry.currentChatId === String(origCid) && !entry.removedBySync){
      entry.currentChatId = String(rescueId);
      entry.migratedToId = String(rescueId);
    }
  }
  migrateOutageState(origCid, rescueId);
  if (activeChatId === origCid) activeChatId = rescueId;
}
function applyRedirectedRescueSave(origChat, origCid, rec, eligibleReqIds, currentReqExcluded){
  const rescueId = String(rec.id);
  migrateChatIdInMemory(origCid, rescueId, eligibleReqIds);
  origChat.id = rescueId;
  origChat.title = rec.title;
  origChat.messages = rec.messages;
  origChat.deletedMsgIds = rec.deletedMsgIds;
  origChat.rev = rec.rev;
  origChat.updatedAt = rec.updatedAt;
  origChat.persistedIds = rec.messages.map(m => m.id).filter(Boolean);
  origChat.unsavedIds = [];
  origChat.pendingEditDeleteIds = [];
  origChat.saveFailed = false;
  origChat.saveErrorMsg = "";
  origChat._bootFromLs = false;
  origChat._autoBlankOriginId = null;
  idbBaselineByChatId.set(rescueId, origChat.persistedIds.slice());
  clearOutageState(origCid);
  clearOutageState(rescueId);
  chats = chats.filter(x => x.id !== origCid && x.id !== rescueId);
  chats.unshift(origChat);
  refreshLoadBanner();
  notifyOtherTabs(rescueId);
  if (currentReqExcluded){
    return { ok: false, reason: "rescued_prior_only", currentReqExcluded: true, rev: rec.rev, redirectedChatId: rescueId };
  }
  return { ok: true, rev: rec.rev, redirectedChatId: rescueId };
}
function applyTombstonedChat(chatId){
  const rmInfo = removeDeletedChatFromUi(chatId);
  return { ok: false, reason: "deleted", createdBlank: rmInfo.createdBlank, newChatId: rmInfo.newChatId };
}
)HTML";

    static constexpr std::string_view kPart2h = R"HTML(async function saveChat(chat, opts){
  if (!chat || !chat.id) return { ok: false, reason: "invalid" };
  const cid = String(chat.id);
  const o = opts || {};
  // R21 P0-2: Snapshot immutable outage request metadata & candidate messages at `saveChat()` entry so a concurrent
  // sync migrating `cid -> rescueId` can NEVER strip prior unsaved `Q2/A2` metadata out from under this tx!
  const entryOutageReqs = getOutageReqs(cid);
  const entryCandMsgs = Array.isArray(o.candidateMessages)
    ? o.candidateMessages.map(m => Object.assign({}, m))
    : (Array.isArray(chat.messages) ? chat.messages.map(m => Object.assign({}, m)) : []);
  // R21 P0-3: Track tombstone exclusion of THIS `o.reqId` independently of whether the IDB tx hits `quota`!
  let txCurrentReqExcluded = false;
  pendingSaveChats.add(cid);
  try {
  // P1-1 & R10 P0-1/P0-2: Scope IDB fallback replay strictly to THIS `targetChatId`, reading live fallback
  // entries INSIDE the active IDB `readwrite` tx! If `cid` was tombstoned AND fallback turns were rescued
  // (either by this replay or earlier into an active non-tombstoned `rescuedFrom[cid]`), merge the current
  // `saveChat()`'s new messages (`A2` or `Q3`!) directly into `rescueId` inside the SAME IDB transaction!
  const txRes = await runIdbTx("readwrite", (chatStore, metaStore, setRes, failTx) => {
    const idxReq = metaStore.get("index");
    idxReq.onerror = () => failTx(idxReq.error);
    idxReq.onsuccess = () => {
      const idx = readIdbIndexObj(idxReq.result);
      const fbEntries = readFallbackEntries().filter(e => e.chatId === cid);
      replayFallbackEntriesInIdbTx(chatStore, metaStore, idx, fbEntries, (idxAfterFb, committedKeys, rescuedMap) => {
        if (idxAfterFb.tombstones[cid]){
          const tombTs = Number(idxAfterFb.tombstones[cid]) || 0;
          const priorRescue = idxAfterFb.rescuedFrom && idxAfterFb.rescuedFrom[cid];
          const existingRescueId = rescuedMap.get(cid) || ((priorRescue && !idxAfterFb.tombstones[priorRescue]) ? priorRescue : null);
          let saveReqs = mergeReqMetaLists(entryOutageReqs, getOutageReqs(cid));
          if (existingRescueId) saveReqs = mergeReqMetaLists(saveReqs, getOutageReqs(existingRescueId));
          if (Array.isArray(o.requests) && o.requests.length) saveReqs = mergeReqMetaLists(saveReqs, o.requests);
          if (!Array.isArray(o.requests) || !o.requests.length || o.reqId){
            saveReqs = upsertReqMetaList(saveReqs, buildSaveReqMeta(Object.assign({}, o, { candidateMessages: entryCandMsgs }), chat, cid));
          }
          // R14 P0-1..P0-3 + R21 P0-5/P0-6/P0-7: Route direct IDB tombstone save through the EXACT SAME unified
          // eligibility, message-filter, AND edit-conflicted separate-rescue engine as fallback replay!
          const finishTombstoneSave = storedRec => {
            const hasExist = Boolean(existingRescueId || storedRec);
            const evalOpts = {
              isDirectIdbSave: true,
              hasDelMirrorNow: Boolean(readDelMirror()[cid]),
              candidateMessages: entryCandMsgs,
              archivedMsgs: o.archivedMsgs
            };
            const evalRes = evaluateRequestsAgainstTombstone(saveReqs, tombTs, storedRec, hasExist, evalOpts);
            const { conflictedReqs, sepEval } = partitionConflictedRegenReqs(saveReqs, tombTs, storedRec, evalRes, evalOpts);
            const currentReqId = o.reqId ? String(o.reqId) : "";
            const curInMain = Boolean(!currentReqId || (evalRes.eligibleReqIds && evalRes.eligibleReqIds.has(currentReqId)));
            const curInSep = Boolean(currentReqId && sepEval && sepEval.eligibleReqIds && sepEval.eligibleReqIds.has(currentReqId));
            if (currentReqId && !curInMain && !curInSep) txCurrentReqExcluded = true;

            const targetRescueId = existingRescueId || allocateRescueChatId(idxAfterFb, cid);
            const srcSnap = Object.assign({}, serializeChatRecord(chat), { messages: entryCandMsgs });
            const mergedRec = evalRes.eligible ? buildRescuedChatRecord({
              rescueId: targetRescueId,
              srcRec: srcSnap,
              storedRec,
              evalRes,
              tombTs,
              reqs: saveReqs,
              archivedMsgs: o.archivedMsgs
            }) : null;
            let sepId = null;
            let sepRec = null;
            if (sepEval && conflictedReqs.length){
              sepId = allocateSeparateRescueChatId(idxAfterFb, cid, targetRescueId, conflictedReqs);
              sepRec = buildRescuedChatRecord({
                rescueId: sepId,
                srcRec: srcSnap,
                storedRec: null,
                evalRes: sepEval,
                tombTs,
                reqs: conflictedReqs,
                archivedMsgs: o.archivedMsgs
              });
            }
            if (!mergedRec && !sepRec){
              if (committedKeys.length){
                const pIdxDel = metaStore.put(idxAfterFb);
                pIdxDel.onerror = () => failTx(pIdxDel.error);
                pIdxDel.onsuccess = () => setRes({ deleted: true, committedKeys, rescuedFrom: idxAfterFb.rescuedFrom, tombstones: idxAfterFb.tombstones });
              } else {
                setRes({ deleted: true, committedKeys });
              }
              return;
            }
            const finalizeIdxPut = () => {
              const redirectToSep = Boolean(sepRec && (curInSep || !mergedRec));
              const redirectRec = redirectToSep ? sepRec : mergedRec;
              const redirectEligIds = redirectToSep
                ? Array.from(sepEval.eligibleReqIds || [])
                : Array.from(evalRes.eligibleReqIds || []);
              const currentReqExcluded = Boolean(
                currentReqId && !(redirectToSep ? curInSep : curInMain)
              );
              const pIdx = metaStore.put(idxAfterFb);
              pIdx.onerror = () => failTx(pIdx.error);
              pIdx.onsuccess = () => setRes({
                deleted: false,
                redirected: true,
                rec: redirectRec,
                eligibleReqIds: redirectEligIds,
                currentReqExcluded,
                committedKeys,
                rescuedFrom: idxAfterFb.rescuedFrom,
                tombstones: idxAfterFb.tombstones
              });
            };
            const putSepIfNeeded = () => {
              if (!sepRec){ finalizeIdxPut(); return; }
              const pSep = chatStore.put(sepRec);
              pSep.onerror = () => failTx(pSep.error);
              pSep.onsuccess = () => {
                if (!idxAfterFb.rescuedReqMap) idxAfterFb.rescuedReqMap = {};
                for (const cr of conflictedReqs) idxAfterFb.rescuedReqMap[cr.reqId] = sepId;
                idxAfterFb.ids = [sepId].concat(idxAfterFb.ids.filter(id => id !== sepId && !idxAfterFb.tombstones[id]));
                finalizeIdxPut();
              };
            };
            if (mergedRec){
              const pChat = chatStore.put(mergedRec);
              pChat.onerror = () => failTx(pChat.error);
              pChat.onsuccess = () => {
                idxAfterFb.rescuedFrom[cid] = targetRescueId;
                idxAfterFb.ids = [targetRescueId].concat(idxAfterFb.ids.filter(id => id !== targetRescueId && !idxAfterFb.tombstones[id]));
                putSepIfNeeded();
              };
            } else {
              putSepIfNeeded();
            }
          };
          if (existingRescueId){
            const gRec = chatStore.get(existingRescueId);
            gRec.onerror = () => failTx(gRec.error);
            gRec.onsuccess = () => finishTombstoneSave(gRec.result ? serializeChatRecord(gRec.result) : null);
          } else {
            finishTombstoneSave(null);
          }
          return;
        }
        const gReq = chatStore.get(cid);
        gReq.onerror = () => failTx(gReq.error);
        gReq.onsuccess = () => {
          const stored = gReq.result ? serializeChatRecord(gReq.result) : null;
          const rec = computeMergedRecord(chat, stored, o);
          const pChat = chatStore.put(rec);
          pChat.onerror = () => failTx(pChat.error);
          pChat.onsuccess = () => {
            const nextIds = [cid];
            for (const id of idxAfterFb.ids) if (id !== cid && !idxAfterFb.tombstones[id]) nextIds.push(id);
            idxAfterFb.ids = nextIds;
            const pIdx = metaStore.put(idxAfterFb);
            pIdx.onerror = () => failTx(pIdx.error);
            pIdx.onsuccess = () => setRes({ deleted: false, rec, committedKeys });
          };
        };
      }, failTx);
    };
  });
)HTML";

    static constexpr std::string_view kPart2h2 = R"HTML(  if (!txRes.useFallback){
    if (txRes.ok){
      if (txRes.value && Array.isArray(txRes.value.committedKeys) && txRes.value.committedKeys.length){
        removeCommittedFallbackKeys(txRes.value.committedKeys);
      }
      if (txRes.value && txRes.value.rescuedFrom) syncRescueMirror(txRes.value.rescuedFrom, txRes.value.tombstones);
      if (txRes.value && txRes.value.deleted) return applyTombstonedChat(cid);
      if (txRes.value && txRes.value.redirected){
        const eligSet = Array.isArray(txRes.value.eligibleReqIds) ? new Set(txRes.value.eligibleReqIds) : null;
        return applyRedirectedRescueSave(chat, cid, txRes.value.rec, eligSet, Boolean(txRes.value.currentReqExcluded));
      }
      return applySaveSuccess(chat, txRes.value.rec, true);
    }
    if (txCurrentReqExcluded){
      // R21 P0-3: Current `o.reqId` was excluded by tombstone BEFORE IDB hit quota — NEVER poison prior unsaved
      // `Q2/A2` with the excluded `Q3`, and return `currentReqExcluded: true` so `sendOrStop()` restores `Q3+IMG3`!
      chat.saveFailed = true;
      chat.saveErrorMsg = t("storageFull");
      refreshLoadBanner();
      return { ok: false, reason: "quota", currentReqExcluded: true };
    }
    return applySaveQuotaFailure(chat, o);
  }
  // R14 P0-1..P0-5: UNIFIED immutable fallback save (`vxd_fb_save_*`) preserving distinct per-request provenance
  // entries (`requests: [...]`) with STRICTLY IMMUTABLE `requestStartedAt` (NEVER squashing distinct requests or
  // overwriting click timestamps with `Date.now()`!).
  return withChatStoreLock(() => {
    const existingAll = readFallbackEntries();
    const baseIdx = readChatIndex();
    const tombstones = Object.assign({}, baseIdx.tombstones || {});
    const delMirror = readDelMirror();
    for (const k of Object.keys(delMirror)) tombstones[k] = Math.max(tombstones[k] || 0, delMirror[k] || 0);
    const rescueEntries = readRescueMirrorEntries();
    for (const orig of Object.keys(rescueEntries)){
      const re = rescueEntries[orig];
      if (re && re.id && !tombstones[re.id]){
        tombstones[orig] = Math.max(tombstones[orig] || 0, re.tombTs || 1);
      }
    }
    const byId = new Map();
    const prevBase = readStoredChat(cid);
    if (prevBase) byId.set(cid, prevBase);
    const prevKeysForChat = [];
    const allOwnedSet = new Set([].concat(o.ownedIds || [], chat.unsavedIds || []));
    const allDelSet = new Set([].concat(chat.pendingEditDeleteIds || [], o.deletedMsgIds || []));
    let compactedReqs = [];
    let archivedMsgs = Array.isArray(o.archivedMsgs) ? o.archivedMsgs.map(m => Object.assign({}, m)) : [];
    for (const e of existingAll){
      if (e.kind === "del"){
        byId.delete(e.chatId);
        tombstones[e.chatId] = Math.max(tombstones[e.chatId] || 0, e.ts || Date.now());
      } else if (e.kind === "save" && e.rec && e.chatId === cid){
        prevKeysForChat.push(e.key);
        compactedReqs = mergeReqMetaLists(compactedReqs, synthesizeLegacyReqMeta(e));
        archivedMsgs = mergeArchivedMsgs(archivedMsgs, e.archivedMsgs);
        for (const id of (e.ownedIds || [])) if (id) allOwnedSet.add(id);
        for (const id of (e.deletedMsgIds || [])) if (id) allDelSet.add(id);
        const prev = byId.has(e.chatId) ? serializeChatRecord(byId.get(e.chatId)) : null;
        // R15 P0-1: Archive any message from `prev` or `e.rec` about to be removed by a request's `deletedMsgIds`
        // so an INELIGIBLE pre-delete Regenerate/Edit can NEVER permanently delete `A1` from a post-delete rescue!
        for (const srcArr of [prev && prev.messages, e.rec && e.rec.messages]){
          for (const m of (srcArr || [])){
            if (m && m.id && allDelSet.has(m.id)) archivedMsgs = mergeArchivedMsgs(archivedMsgs, [m]);
          }
        }
        const mergedPrev = computeMergedRecord(attachChatMeta(serializeChatRecord(e.rec)), prev, {
          candidateMessages: e.rec.messages,
          ownedIds: e.ownedIds,
          baseIds: null,
          deletedMsgIds: e.deletedMsgIds
        });
        if (!prev && e.rec.rev) mergedPrev.rev = e.rec.rev;
        byId.set(e.chatId, attachChatMeta(mergedPrev));
      }
    }
    const curReq = Object.assign(buildSaveReqMeta(o, chat, cid), { fromOutage: true });
    const tombTs = Number(tombstones[cid]) || 0;
    if (tombTs > 0 && curReq.requestStartedAt > 0 && curReq.requestStartedAt < tombTs){
      return applyTombstonedChat(cid);
    }
    // R15 P0-5 + R16 P0-3: Block ONLY starting a NEW user action (`!o.isCompletionSave`), NEVER saving the
    // completion of an ALREADY-started eligible Regenerate/Send when `vxd_rescue_mirror` arrives mid-stream!
    const hadPriorEligibleWork = hasEligibleNonMirrorWork(cid, tombTs, true);
    const isNewUserActionStart = Boolean((o.isUserInitiated || o.isRegenerate) && !o.isCompletionSave);
    if (tombTs > 0 && isNewUserActionStart && isBlockedByUnverifiedRescueState(cid, tombTs)){
      if (hadPriorEligibleWork){
        return { ok: false, reason: "pending_rescue_sync" };
      }
      return applyTombstonedChat(cid);
    }
    const curEligibleNew = Boolean(curReq.isUserInitiated && !curReq.hadMirrorAtStart && (tombTs <= 0 || curReq.requestStartedAt >= tombTs));
    if (tombTs > 0 && !hadPriorEligibleWork && !curEligibleNew){
      return applyTombstonedChat(cid);
    }
    compactedReqs = mergeReqMetaLists(compactedReqs, getOutageReqs(cid));
    if (Array.isArray(o.requests) && o.requests.length) compactedReqs = mergeReqMetaLists(compactedReqs, o.requests);
    compactedReqs = upsertReqMetaList(compactedReqs, curReq);
    // Keep fallback saves for tombstoned `origId` keyed under `cid` so IDB replay validates every request independently!
    const saveCid = cid;
    const stored = byId.has(saveCid) ? serializeChatRecord(byId.get(saveCid)) : null;
    for (const r of compactedReqs){
      if (r && Array.isArray(r.archivedMsgs) && r.archivedMsgs.length){
        archivedMsgs = mergeArchivedMsgs(archivedMsgs, r.archivedMsgs);
      }
    }
    // R16 P0-2: Archive ANY message from `stored`/`chat`/`candidateMessages` about to be removed by `allDelSet`,
    // `chat.deletedMsgIds`, or `stored.deletedMsgIds` (even if an earlier Edit fallback key was invalidated)!
    const effArchDelSet = new Set(allDelSet);
    for (const id of (chat && chat.deletedMsgIds ? chat.deletedMsgIds : [])) if (id) effArchDelSet.add(id);
    for (const id of (stored && stored.deletedMsgIds ? stored.deletedMsgIds : [])) if (id) effArchDelSet.add(id);
    for (const srcArr of [stored && stored.messages, chat && chat.messages, o.candidateMessages]){
      for (const m of (srcArr || [])){
        if (m && m.id && (effArchDelSet.has(m.id) || (m.parentUserMsgId && effArchDelSet.has(m.parentUserMsgId)))){
          archivedMsgs = mergeArchivedMsgs(archivedMsgs, [m]);
        }
      }
    }
    if (archivedMsgs.length && curReq.deletedMsgIds && curReq.deletedMsgIds.length){
      const cDelSet = new Set(curReq.deletedMsgIds);
      const curArch = archivedMsgs.filter(m => m && (cDelSet.has(m.id) || (m.parentUserMsgId && cDelSet.has(m.parentUserMsgId))));
      if (curArch.length){
        curReq.archivedMsgs = mergeArchivedMsgs(curReq.archivedMsgs, curArch);
        compactedReqs = upsertReqMetaList(compactedReqs, curReq);
      }
    }
    const rec = computeMergedRecord(chat, stored, {
      candidateMessages: o.candidateMessages || chat.messages,
      ownedIds: Array.from(allOwnedSet),
      baseIds: null,
      deletedMsgIds: Array.from(allDelSet)
    });
    const fbKey = FB_SAVE_PREFIX + saveCid + "_" + rec.rev + "_" + (++fbWriteSeq) + "_" + Math.random().toString(36).slice(2, 6);
    let wroteFb = false;
    try {
      const payload = {
        kind: "save",
        chatId: saveCid,
        rec,
        ownedIds: Array.from(allOwnedSet),
        baseIds: null,
        deletedMsgIds: Array.from(allDelSet),
        archivedMsgs,
        requests: compactedReqs,
        ts: Date.now(),
        seq: fbWriteSeq
      };
      localStorage.setItem(fbKey, JSON.stringify(payload));
      wroteFb = true;
      registerFallbackKey(fbKey);
      if (prevKeysForChat.length) removeCommittedFallbackKeys(prevKeysForChat);
      recordOutageReq(saveCid, curReq);
      const fbRun = activeRuns.get(saveCid);
      if (fbRun && (!o.reqId || fbRun.reqId === o.reqId)) fbRun.fromOutage = true;
      return applySaveSuccess(chat, rec, false);
    } catch {
      if (wroteFb){ try { localStorage.removeItem(fbKey); } catch {} }
      return applySaveQuotaFailure(chat, Object.assign({}, o, { requests: [curReq] }));
    }
  });
  } finally {
    pendingSaveChats.delete(cid);
    if (chat && chat.id && String(chat.id) !== cid) pendingSaveChats.delete(String(chat.id));
  }
}
function saveChats(opts){ return saveChat(activeChat(), opts); }
)HTML";

    static constexpr std::string_view kPart2f = R"HTML(async function deleteChatFromStorage(chatId){
  const cid = String(chatId);
  const now = Date.now();
  // P1-1, R10 P0-1, R11 P0-3, R12 P0-3 & P0-4: NEVER replay pending `vxd_fb_save_*` entries during deletion!
  // Resolve BOTH endpoints bidirectionally (`origId <-> rescueId`) via `resolveBidirectionalDeleteTargets()`,
  // delete & tombstone ALL related IDs, invalidate ALL pre-existing fallback keys for ALL related IDs,
  // clear `vxd_rescue_mirror`, and propagate tombstones to `vxd_del_mirror` + `BroadcastChannel` for EVERY target!
  const txRes = await runIdbTx("readwrite", (chatStore, metaStore, setRes, failTx) => {
    const idxReq = metaStore.get("index");
    idxReq.onerror = () => failTx(idxReq.error);
    idxReq.onsuccess = () => {
      const idx = readIdbIndexObj(idxReq.result);
      const targets = resolveBidirectionalDeleteTargets(cid, idx, readRescueMirror());
      const relatedSet = new Set(targets);
      if (idx.rescuedFrom){
        for (const orig of Object.keys(idx.rescuedFrom)){
          if (relatedSet.has(orig) || relatedSet.has(idx.rescuedFrom[orig])) delete idx.rescuedFrom[orig];
        }
      }
      if (idx.rescuedReqMap){
        for (const rqid of Object.keys(idx.rescuedReqMap)){
          if (relatedSet.has(idx.rescuedReqMap[rqid])) delete idx.rescuedReqMap[rqid];
        }
      }
      // R16 P0-4: Keep fallback save keys containing ANY eligible request started `>= now` for unified replay!
      const ownFbKeys = readFallbackEntries()
        .filter(e => relatedSet.has(e.chatId) && !fallbackEntryHasPostDeleteEligibleReq(e, now))
        .map(e => e.key);
      idx.ids = idx.ids.filter(id => !relatedSet.has(id));
      for (const tid of targets){
        idx.tombstones[tid] = Math.max(idx.tombstones[tid] || 0, now);
      }
      for (const fk of ownFbKeys) idx.invalidatedFbKeys[fk] = now;
      const cutoff = now - 30 * 86400 * 1000;
      for (const k of Object.keys(idx.tombstones)) if (idx.tombstones[k] < cutoff) delete idx.tombstones[k];
      for (const k of Object.keys(idx.invalidatedFbKeys)) if (idx.invalidatedFbKeys[k] < cutoff) delete idx.invalidatedFbKeys[k];
      const delNext = ti => {
        if (ti >= targets.length){
          const pIdx = metaStore.put(idx);
          pIdx.onerror = () => failTx(pIdx.error);
          pIdx.onsuccess = () => setRes({ ownFbKeys, targets });
          return;
        }
        const dReq = chatStore.delete(targets[ti]);
        dReq.onerror = () => failTx(dReq.error);
        dReq.onsuccess = () => delNext(ti + 1);
      };
      delNext(0);
    };
  });
  if (!txRes.useFallback){
    if (txRes.ok){
      const ownFbKeys = (txRes.value && Array.isArray(txRes.value.ownFbKeys)) ? txRes.value.ownFbKeys : [];
      const targets = (txRes.value && Array.isArray(txRes.value.targets)) ? txRes.value.targets : [cid];
      if (ownFbKeys.length) removeCommittedFallbackKeys(ownFbKeys);
      clearRescueMirrorForTargets(targets);
      for (const tid of targets){
        recordDelMirror(tid, now);
        notifyOtherTabs(tid, "chat_deleted", now);
      }
      return { ok: true };
    }
    return { ok: false, reason: "quota" };
  }
  return withChatStoreLock(() => {
    const targets = resolveBidirectionalDeleteTargets(cid, null, readRescueMirror());
    const tSet = new Set(targets);
    const writtenDelKeys = [];
    try {
      // R16 P0-4: Match direct IDB delete — keep fallback save keys with eligible requests started `>= now`!
      const staleSaveKeys = readFallbackEntries()
        .filter(e => tSet.has(e.chatId) && e.kind === "save" && !fallbackEntryHasPostDeleteEligibleReq(e, now))
        .map(e => e.key);
      for (const tid of targets){
        const delKey = FB_DEL_PREFIX + tid + "_" + (++fbWriteSeq) + "_" + Math.random().toString(36).slice(2, 6);
        localStorage.setItem(delKey, JSON.stringify({ kind: "del", chatId: tid, ts: now, seq: fbWriteSeq }));
        writtenDelKeys.push(delKey);
        registerFallbackKey(delKey);
        try { if (localStorage.getItem(CHAT_KEY_PREFIX + tid) !== null) localStorage.removeItem(CHAT_KEY_PREFIX + tid); } catch {}
      }
      if (staleSaveKeys.length) removeCommittedFallbackKeys(staleSaveKeys);
      clearRescueMirrorForTargets(targets);
      for (const tid of targets){
        recordDelMirror(tid, now);
        notifyOtherTabs(tid, "chat_deleted", now);
      }
      return { ok: true };
    } catch {
      for (const dk of writtenDelKeys){ try { localStorage.removeItem(dk); } catch {} }
      return { ok: false, reason: "quota" };
    }
  });
}
)HTML";

    static constexpr std::string_view kPart2b = R"HTML(function syncChatsFromStorage(){
  const pendingFlushRescued = [];
  const migratedChats = new Map();
  const p = withChatStoreLock(async () => {
    const loaded = await loadChatsFromStoreAsync();
    const idx = loaded.idx;
    const remote = loaded.chats;
    const remoteIds = new Set(remote.map(rc => rc.id));
    const remoteById = new Map();
    for (const rc of remote) remoteById.set(rc.id, rc);
    const byId = new Map();
    for (const c of chats){
      if (idx.tombstones[c.id]){
        const tombTs = Number(idx.tombstones[c.id]) || 0;
        const rescueId = (idx.rescuedFrom && idx.rescuedFrom[c.id]) || null;
        const hasActiveRescue = Boolean(rescueId && !idx.tombstones[rescueId]);
        const rc = hasActiveRescue ? remoteById.get(rescueId) : null;
        let keptTombChat = false;
        if (!loaded.fromPartialFallback && hasActiveRescue && rc){
          // R14 P0-5 + R21 P0-2/P0-6/P0-7: Evaluate local outage/active requests against `rc`, handle
          // `pendingSaveChats` deferral uniformly, check `idx.rescuedReqMap` for edit-conflicted separate-rescue
          // migration (transferring drafts & in-flight FileReaders cleanly onto `sepId`!), AND keep active
          // edit-conflicted Regenerate streams alive until completion!
          const origId = c.id;
          const localReqs = collectLocalReqsForChat(origId);
          const evalOpts = {
            isDirectIdbSave: true,
            hasDelMirrorNow: Boolean(readDelMirror()[origId]),
            candidateMessages: c.messages
          };
          const evalRes = localReqs.length
            ? evaluateRequestsAgainstTombstone(localReqs, tombTs, rc, true, evalOpts)
            : { eligible: false, eligibleOwnedIds: [], eligibleDeletedIds: [], ineligibleMsgIds: new Set(), ineligibleReqIds: new Set(), allowedBaselineIds: new Set() };
          if (evalRes.eligible){
            if (pendingSaveChats.has(origId)){
              // R21 P0-2: Defer migration while an in-flight `saveChat(origId)` holds `pendingSaveChats` so
              // `outageStateByChatId(origId)` is NEVER moved out from under the active save transaction!
              byId.set(origId, c);
              keptTombChat = true;
            } else {
              const curSnap = serializeChatRecord(c);
              const mergedRec = buildRescuedChatRecord({
                rescueId,
                srcRec: curSnap,
                storedRec: rc,
                evalRes,
                tombTs,
                reqs: localReqs
              });
              migrateChatIdInMemory(origId, rescueId, evalRes.eligibleReqIds);
              migratedChats.set(origId, rescueId);
              c.id = rescueId;
              c._autoBlankOriginId = null;
              if (mergedRec){
                c.title = mergedRec.title || rc.title || c.title;
                c.messages = mergedRec.messages;
                c.deletedMsgIds = mergedRec.deletedMsgIds;
              } else {
                c.title = rc.title || c.title;
                c.messages = rc.messages.map(m => Object.assign({}, m));
                c.deletedMsgIds = (rc.deletedMsgIds || []).slice();
              }
              c.rev = Math.max(c.rev || 0, rc.rev || 0);
              c.updatedAt = Math.max(c.updatedAt || 0, rc.updatedAt || 0);
              c.persistedIds = rc.messages.map(m => m.id).filter(Boolean);
              idbBaselineByChatId.set(rescueId, c.persistedIds.slice());
              c._bootFromLs = false;
              const eligDelSet = new Set(evalRes.eligibleDeletedIds || []);
              c.pendingEditDeleteIds = (c.pendingEditDeleteIds || []).filter(id => eligDelSet.has(id));
              if (c.unsavedIds && c.unsavedIds.length){
                const pSet = new Set(c.persistedIds);
                const eligSet = new Set(evalRes.eligibleOwnedIds || []);
                c.unsavedIds = c.unsavedIds.filter(id => !pSet.has(id) && eligSet.has(id));
                if (!c.unsavedIds.length && !c.pendingEditDeleteIds.length){ c.saveFailed = false; c.saveErrorMsg = ""; }
                else if (!activeRuns.has(rescueId) && !pendingSaveChats.has(rescueId)){
                  pendingFlushRescued.push(c);
                }
              } else if (c.pendingEditDeleteIds.length && !activeRuns.has(rescueId) && !pendingSaveChats.has(rescueId)){
                pendingFlushRescued.push(c);
              }
              if (!(c.unsavedIds && c.unsavedIds.length) && !c.pendingEditDeleteIds.length && !activeRuns.has(rescueId)){
                clearOutageState(rescueId);
              }
              byId.set(rescueId, c);
              keptTombChat = true;
            }
          } else {
            // R21 P0-7: Check if a conflicted Regenerate owned by this tab was ALREADY saved to a separate rescue chat!
            let mappedSepId = null;
            const mappedSepReqIds = new Set();
            if (idx.rescuedReqMap){
              for (const lr of localReqs){
                const mId = lr && lr.reqId ? idx.rescuedReqMap[lr.reqId] : null;
                if (mId && !idx.tombstones[mId] && remoteById.has(mId)){
                  if (!mappedSepId) mappedSepId = mId;
                  if (mId === mappedSepId) mappedSepReqIds.add(lr.reqId);
                }
              }
            }
            if (mappedSepId && remoteById.has(mappedSepId)){
              if (pendingSaveChats.has(origId)){
                byId.set(origId, c);
                keptTombChat = true;
              } else {
                const sepRc = remoteById.get(mappedSepId);
                migrateChatIdInMemory(origId, mappedSepId, mappedSepReqIds);
                migratedChats.set(origId, mappedSepId);
                c.id = mappedSepId;
                c._autoBlankOriginId = null;
                c.title = sepRc.title || c.title;
                c.messages = sepRc.messages.map(m => Object.assign({}, m));
                c.deletedMsgIds = (sepRc.deletedMsgIds || []).slice();
                c.rev = Math.max(c.rev || 0, sepRc.rev || 0);
                c.updatedAt = Math.max(c.updatedAt || 0, sepRc.updatedAt || 0);
                c.persistedIds = sepRc.messages.map(m => m.id).filter(Boolean);
                idbBaselineByChatId.set(mappedSepId, c.persistedIds.slice());
                c._bootFromLs = false;
                const pSet = new Set(c.persistedIds);
                c.unsavedIds = (c.unsavedIds || []).filter(id => !pSet.has(id));
                c.pendingEditDeleteIds = [];
                if (!c.unsavedIds.length){ c.saveFailed = false; c.saveErrorMsg = ""; }
                if (!c.unsavedIds.length && !activeRuns.has(mappedSepId)) clearOutageState(mappedSepId);
                byId.set(mappedSepId, c);
                keptTombChat = true;
              }
            } else {
              // R21 P0-6: Keep mid-stream or unsaved edit-conflicted eligible Regenerates alive instead of aborting!
              const { sepEval } = partitionConflictedRegenReqs(localReqs, tombTs, rc, evalRes, evalOpts);
              if (sepEval && sepEval.eligible && sepEval.canCreateNewRescue){
                const aRun = activeRuns.get(origId);
                let sepRunKept = false;
                if (aRun){
                  if (aRun.reqId && sepEval.eligibleReqIds && sepEval.eligibleReqIds.has(aRun.reqId)){
                    byId.set(origId, c);
                    keptTombChat = true;
                    sepRunKept = true;
                  } else {
                    aRun.abortedByTombstone = true;
                    activeRuns.delete(origId);
                    if (aRun.reqId) removeOutageReq(origId, aRun.reqId);
                    try { aRun.ctrl.abort(); } catch {}
                  }
                }
                if (!sepRunKept && (pendingSaveChats.has(origId) || (c.unsavedIds && c.unsavedIds.length) || (c.pendingEditDeleteIds && c.pendingEditDeleteIds.length))){
                  byId.set(origId, c);
                  if (!pendingSaveChats.has(origId)) pendingFlushRescued.push(c);
                  keptTombChat = true;
                }
              }
            }
          }
        } else if (!loaded.fromPartialFallback && !hasActiveRescue && idx.rescuedReqMap &&
                   collectLocalReqsForChat(c.id).some(lr => lr && lr.reqId && idx.rescuedReqMap[lr.reqId] && !idx.tombstones[idx.rescuedReqMap[lr.reqId]] && remoteById.has(idx.rescuedReqMap[lr.reqId]))){
          const origId = c.id;
          const localReqs = collectLocalReqsForChat(origId);
          let mappedSepId = null;
          const mappedSepReqIds = new Set();
          for (const lr of localReqs){
            const mId = lr && lr.reqId ? idx.rescuedReqMap[lr.reqId] : null;
            if (mId && !idx.tombstones[mId] && remoteById.has(mId)){
              if (!mappedSepId) mappedSepId = mId;
              if (mId === mappedSepId) mappedSepReqIds.add(lr.reqId);
            }
          }
          if (mappedSepId){
            if (pendingSaveChats.has(origId)){
              byId.set(origId, c);
              keptTombChat = true;
            } else {
              const sepRc = remoteById.get(mappedSepId);
              migrateChatIdInMemory(origId, mappedSepId, mappedSepReqIds);
              migratedChats.set(origId, mappedSepId);
              c.id = mappedSepId;
              c._autoBlankOriginId = null;
              c.title = sepRc.title || c.title;
              c.messages = sepRc.messages.map(m => Object.assign({}, m));
              c.deletedMsgIds = (sepRc.deletedMsgIds || []).slice();
              c.rev = Math.max(c.rev || 0, sepRc.rev || 0);
              c.updatedAt = Math.max(c.updatedAt || 0, sepRc.updatedAt || 0);
              c.persistedIds = sepRc.messages.map(m => m.id).filter(Boolean);
              idbBaselineByChatId.set(mappedSepId, c.persistedIds.slice());
              c._bootFromLs = false;
              const pSet = new Set(c.persistedIds);
              c.unsavedIds = (c.unsavedIds || []).filter(id => !pSet.has(id));
              c.pendingEditDeleteIds = [];
              if (!c.unsavedIds.length){ c.saveFailed = false; c.saveErrorMsg = ""; }
              if (!c.unsavedIds.length && !activeRuns.has(mappedSepId)) clearOutageState(mappedSepId);
              byId.set(mappedSepId, c);
              keptTombChat = true;
            }
          }
        } else if (!loaded.fromPartialFallback && (activeRuns.has(c.id) || pendingSaveChats.has(c.id) ||
                   (!hasActiveRescue &&
                    ((c.unsavedIds && c.unsavedIds.length) || (c.pendingEditDeleteIds && c.pendingEditDeleteIds.length))))){
)HTML";

    static constexpr std::string_view kPart2b2 = R"HTML(          // R14 P0-3 + R15 P0-4 + R18 P0-1 + R20 P0-2: Evaluate active runs AND separate unsaved requests using the
          // MERGED `collectLocalReqsForChat(origId)` metadata! If `pendingSaveChats.has(origId)` overlaps eligible
          // unsaved outage requests, keep `origId` & `outageStateByChatId` intact so the in-flight `saveChat()`
          // inherits full metadata and rescues `Q2/A2` cleanly (NEVER wiping `outageStateByChatId` mid-save!).
          const origId = c.id;
          const localReqs = collectLocalReqsForChat(origId);
          const evalRes = localReqs.length ? evaluateRequestsAgainstTombstone(localReqs, tombTs, null, false, {
            isDirectIdbSave: true,
            hasDelMirrorNow: Boolean(readDelMirror()[origId]),
            candidateMessages: c.messages
          }) : null;
          const aRun = activeRuns.get(origId);
          let activeRunKept = false;
          if (aRun){
            const aRunEligible = Boolean(
              evalRes && evalRes.eligible && evalRes.canCreateNewRescue &&
              aRun.reqId && evalRes.eligibleReqIds && evalRes.eligibleReqIds.has(aRun.reqId)
            );
            if (aRunEligible){
              byId.set(origId, c);
              keptTombChat = true;
              activeRunKept = true;
            } else {
              aRun.abortedByTombstone = true;
              activeRuns.delete(origId);
              if (aRun.reqId) removeOutageReq(origId, aRun.reqId);
              try { aRun.ctrl.abort(); } catch {}
            }
          }
          if (!activeRunKept && !hasActiveRescue &&
              (pendingSaveChats.has(origId) || (c.unsavedIds && c.unsavedIds.length) || (c.pendingEditDeleteIds && c.pendingEditDeleteIds.length)) &&
              evalRes && evalRes.eligible && evalRes.canCreateNewRescue){
            if (pendingSaveChats.has(origId)){
              byId.set(origId, c);
              keptTombChat = true;
            } else {
              const eligSet = new Set(evalRes.eligibleOwnedIds || []);
              const eligDelSet = new Set(evalRes.eligibleDeletedIds || []);
              c.unsavedIds = (c.unsavedIds || []).filter(id => eligSet.has(id));
              c.pendingEditDeleteIds = (c.pendingEditDeleteIds || []).filter(id => eligDelSet.has(id));
              if (c.unsavedIds.length || c.pendingEditDeleteIds.length){
                byId.set(origId, c);
                pendingFlushRescued.push(c);
                keptTombChat = true;
              }
            }
          }
        } else if (loaded.fromPartialFallback && hasEligibleNonMirrorWork(c.id, tombTs, false)){
          // R13 P0-2 + R14 P0-4 + R14 P0-5: During IDB outage (`loaded.fromPartialFallback === true`), keep `c`
          // isolated under `origId` iff THIS tab has eligible post-delete non-mirror work (including an active
          // outage Send whose fallback write is queued behind this sync on `withChatStoreLock`!)!
          byId.set(c.id, c);
          keptTombChat = true;
        }
        if (!keptTombChat){
          capturePendingSubmitsBeforeRemoval(c.id);
          const bgRun = activeRuns.get(c.id);
          if (bgRun){ bgRun.abortedByTombstone = true; activeRuns.delete(c.id); try { bgRun.ctrl.abort(); } catch {} }
          if (c.id !== activeChatId){
            chatDrafts.delete(c.id);
            clearOutageState(c.id);
          }
        }
        continue;
      }
      // P0-2: If IDB migration already committed, drop stale pre-IDB localStorage boot snapshots missing from IDB:
      const isStaleLsBoot = loaded.migratedV2 && c._bootFromLs && !remoteIds.has(c.id) &&
                            !activeRuns.has(c.id) && !pendingSaveChats.has(c.id) && !(c.unsavedIds && c.unsavedIds.length);
      if (isStaleLsBoot) continue;
      // P1-1 & P2: NEVER discard an initial blank boot chat that already has active composer text, attached images,
      // an in-flight FileReader image read, or a saved draft!
      const hasActiveDraft = (c.id === activeChatId) &&
                             ((promptEl.value && promptEl.value.trim().length > 0) || pendingImages.length > 0);
      const hasSavedDraft = chatDrafts.has(c.id);
      const hasPendingImgRead = (inFlightImageReads.get(c.id) || 0) > 0;
      const isBlankBoot = remote.length > 0 && !c.title && (!c.messages || !c.messages.length) &&
                          (!c.persistedIds || !c.persistedIds.length) && !activeRuns.has(c.id) &&
                          !pendingSaveChats.has(c.id) && !hasActiveDraft && !hasSavedDraft && !hasPendingImgRead;
      if (isBlankBoot) continue;
      byId.set(c.id, c);
    }
    for (const rc of remote){
      const cur = byId.get(rc.id);
      if (!cur){
        byId.set(rc.id, rc);
      } else if (!activeRuns.has(rc.id) && !pendingSaveChats.has(rc.id) && !(cur.unsavedIds && cur.unsavedIds.length)){
        if (rc._fromPartialFallback || loaded.fromPartialFallback){
          // R9 P1-1: NEVER replace an existing in-memory chat wholesale with a partial fallback snapshot!
          // Merge partial fallback messages with `cur` using `baseIds: null` & explicit `deletedMsgIds` so
          // already-persisted turns (`Q3/A3`) stay intact in UI AND in outgoing `Q5` inference requests!
          const curSnap = serializeChatRecord(cur);
          const mergedRec = computeMergedRecord(attachChatMeta(serializeChatRecord(rc)), curSnap, {
            candidateMessages: rc.messages,
            ownedIds: rc._fbOwnedIds || [],
            baseIds: null,
            deletedMsgIds: rc.deletedMsgIds || []
          });
          mergedRec.rev = Math.max(cur.rev || 0, rc.rev || 0);
          mergedRec.updatedAt = Math.max(cur.updatedAt || 0, rc.updatedAt || 0);
          const wrapped = attachChatMeta(mergedRec, cur.persistedIds);
          wrapped.saveFailed = Boolean(cur.saveFailed || rc.saveFailed);
          wrapped.saveErrorMsg = rc.saveErrorMsg || cur.saveErrorMsg || "";
          wrapped._fromPartialFallback = true;
          byId.set(rc.id, wrapped);
        } else if ((rc.rev || 0) > (cur.rev || 0) || ((rc.rev || 0) === (cur.rev || 0) && (rc.updatedAt || 0) > (cur.updatedAt || 0))){
          byId.set(rc.id, rc);
        }
      }
    }
    const merged = [];
    for (const id of idx.ids){
      if (byId.has(id)){ merged.push(byId.get(id)); byId.delete(id); }
    }
    for (const c of byId.values()) merged.push(c);
    const oldActiveId = activeChatId;
    if (!merged.length){
      const blank = makeBlankChat();
      if (oldActiveId && idx.tombstones[oldActiveId]) blank._autoBlankOriginId = String(oldActiveId);
      merged.push(blank);
    }
    const removedActive = !merged.some(c => c.id === activeChatId);
    chats = merged;
    if (removedActive){
      removeDeletedChatFromUi(oldActiveId, { deferRender: true });
    }
    updateSendBtnForActive();
    refreshLoadBanner();
    renderSidebar();
    if (!activeRuns.has(activeChatId)) renderChat();
  });
  return p.then(async () => {
    for (const fc of pendingFlushRescued){
      if (fc && ((fc.unsavedIds && fc.unsavedIds.length) || (fc.pendingEditDeleteIds && fc.pendingEditDeleteIds.length)) &&
          !activeRuns.has(fc.id) && !pendingSaveChats.has(fc.id)){
        const origFcId = fc.id;
        const stReqs = getOutageReqs(fc.id);
        const sv = await saveChat(fc, {
          candidateMessages: fc.messages,
          ownedIds: (fc.unsavedIds || []).slice(),
          baseIds: fc.persistedIds,
          deletedMsgIds: (fc.pendingEditDeleteIds || []).slice(),
          isCompletionSave: true,
          requests: stReqs
        });
        if (sv && sv.ok){
          if (sv.redirectedChatId) migratedChats.set(origFcId, sv.redirectedChatId);
          renderSidebar();
          if (activeChatId === fc.id) renderChat();
        }
      }
    }
    return { migratedChats };
  });
}
window.addEventListener("storage", e => {
  if (!e || !e.key || e.key === CHAT_INDEX_KEY || e.key === DEL_MIRROR_KEY || e.key === RESCUE_MIRROR_KEY ||
      e.key.startsWith(CHAT_KEY_PREFIX) || e.key.startsWith(FB_KEY_PREFIX)){
    syncChatsFromStorage();
  }
});
)HTML";

    static constexpr std::string_view kPart2k = R"HTML(function clearEditMode(clearInput){
  editingState = null;
  const eb = $("editBanner");
  eb.innerHTML = "";
  eb.classList.remove("show");
  if (clearInput){
    promptEl.value = "";
    promptEl.style.height = "auto";
    pendingImages = [];
    renderImageStrip();
  }
}
// P0-3: Capture exact `(chatId, msgId, baseRev, branchRemovedIds)` at edit start (NEVER use mutable numeric index on submit!).
function showEditMode(chatId, indexOrMsg, maybeMsg){
  const msg = (maybeMsg && typeof maybeMsg === "object") ? maybeMsg : indexOrMsg;
  const c = chats.find(x => x.id === chatId);
  const idx = (c && msg && msg.id) ? c.messages.findIndex(m => m.id === msg.id) : (typeof indexOrMsg === "number" ? indexOrMsg : -1);
  const branchRemovedIds = (c && idx >= 0) ? c.messages.slice(idx).map(m => m.id).filter(Boolean) : ((msg && msg.id) ? [msg.id] : []);
  editingState = {
    editSessionId: ++editSessionSeq,
    chatId,
    msgId: (msg && msg.id) ? msg.id : null,
    baseRev: c ? (c.rev || 0) : 0,
    branchRemovedIds
  };
  promptEl.value = (msg && msg.text) || "";
  promptEl.style.height = "auto";
  promptEl.style.height = Math.min(200, promptEl.scrollHeight) + "px";
  pendingImages = ((msg && msg.images) || []).slice();
  renderImageStrip();
  renderEditBanner();
  promptEl.focus();
}
function renderEditBanner(){
  const eb = $("editBanner");
  if (!editingState){ eb.innerHTML = ""; eb.classList.remove("show"); return; }
  eb.innerHTML = "";
  const sp = document.createElement("span");
  sp.textContent = t("editing");
  const cb = document.createElement("button");
  cb.className = "msg-act";
  cb.textContent = t("cancel");
  cb.onclick = () => clearEditMode(true);
  eb.appendChild(sp);
  eb.appendChild(cb);
  eb.classList.add("show");
}

function applyI18n(){
  $("newChatBtn").textContent = t("newChat");
  $("settingsBtn").textContent = t("settings");
  $("promptBox").placeholder = t("placeholder");
  $("langBtn").textContent = lang === "ko" ? "EN" : "KO";
  $("themeBtn").textContent = theme === "dark" ? "Light" : "Dark";
  sendBtn.textContent = activeRuns.has(activeChatId) ? t("stop") : t("send");
  document.querySelectorAll("[data-i18n]").forEach(el => { el.textContent = t(el.dataset.i18n); });
  renderEditBanner();
  refreshLoadBanner();
  renderChat();
}

function applyTheme(){
  document.documentElement.setAttribute("data-theme", theme);
  localStorage.setItem("vxd_theme", theme);
  $("themeBtn").textContent = theme === "dark" ? "Light" : "Dark";
}

function escHtml(s){
  return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
}

function renderMarkdown(src){
  if (!src) return { html: "", blocks: [] };
  const blocks = [];
  let text = String(src).replace(/\r\n/g, "\n");
  text = text.replace(/```([a-zA-Z0-9_+#.-]*)\n([\s\S]*?)```/g, (_, langTag, code) => {
    const idx = blocks.length;
    blocks.push({ lang: langTag || "code", code });
    return "\x00CODEBLOCK_" + idx + "\x00";
  });
  const lines = text.split("\n");
  let out = "", inUl = false, inOl = false, inTbl = false;
  const closeLists = () => {
    if (inUl) { out += "</ul>"; inUl = false; }
    if (inOl) { out += "</ol>"; inOl = false; }
    if (inTbl) { out += "</tbody></table>"; inTbl = false; }
  };
  const inlineFmt = s => {
    let h = escHtml(s);
    h = h.replace(/`([^`\n]+)`/g, "<code>$1</code>");
    h = h.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
    h = h.replace(/\*([^*\n]+)\*/g, "<em>$1</em>");
    return h;
  };
  for (let i = 0; i < lines.length; i++){
    const ln = lines[i];
    const cbM = ln.match(/^\x00CODEBLOCK_(\d+)\x00$/);
    if (cbM){
      closeLists();
      const b = blocks[Number(cbM[1])];
      out += `<div class="code-wrap"><div class="code-bar"><span>${escHtml(b.lang)}</span><button class="msg-act copy-code" data-idx="${cbM[1]}">${t("copy")}</button></div><pre><code>${escHtml(b.code)}</code></pre></div>`;
      continue;
    }
    if (/^\s*\|.*\|\s*$/.test(ln)){
      const cells = ln.trim().slice(1, -1).split("|").map(c => c.trim());
      if (!inTbl){
        closeLists();
        const nextLn = lines[i + 1] || "";
        const isHdr = /^\s*\|[\s:|-]+\|\s*$/.test(nextLn);
        out += "<table><thead><tr>" + cells.map(c => `<th>${inlineFmt(c)}</th>`).join("") + "</tr></thead><tbody>";
        inTbl = true;
        if (isHdr) i++;
        continue;
      }
      out += "<tr>" + cells.map(c => `<td>${inlineFmt(c)}</td>`).join("") + "</tr>";
      continue;
    }
    if (inTbl) closeLists();
    const hM = ln.match(/^(#{1,3})\s+(.*)$/);
    if (hM){ closeLists(); out += `<h${hM[1].length}>${inlineFmt(hM[2])}</h${hM[1].length}>`; continue; }
    const bqM = ln.match(/^>\s?(.*)$/);
    if (bqM){ closeLists(); out += `<blockquote>${inlineFmt(bqM[1])}</blockquote>`; continue; }
    const ulM = ln.match(/^\s*[-*]\s+(.*)$/);
    if (ulM){
      if (inOl){ out += "</ol>"; inOl = false; }
      if (!inUl){ out += "<ul>"; inUl = true; }
      out += `<li>${inlineFmt(ulM[1])}</li>`;
      continue;
    }
    const olM = ln.match(/^\s*\d+\.\s+(.*)$/);
    if (olM){
      if (inUl){ out += "</ul>"; inUl = false; }
      if (!inOl){ out += "<ol>"; inOl = true; }
      out += `<li>${inlineFmt(olM[1])}</li>`;
      continue;
    }
    if (!ln.trim()){ closeLists(); continue; }
    closeLists();
    out += `<p>${inlineFmt(ln)}</p>`;
  }
  closeLists();
  out = out.replace(/\x00CODEBLOCK_(\d+)\x00/g, (_, idx) => {
    const b = blocks[Number(idx)];
    return `<div class="code-wrap"><div class="code-bar"><span>${escHtml(b.lang)}</span><button class="msg-act copy-code" data-idx="${idx}">${t("copy")}</button></div><pre><code>${escHtml(b.code)}</code></pre></div>`;
  });
  return { html: out, blocks };
}

function wireCopyButtons(container, blocks){
  container.querySelectorAll(".copy-code").forEach(btn => {
    btn.onclick = () => {
      const b = blocks[Number(btn.dataset.idx)];
      if (!b) return;
      navigator.clipboard?.writeText(b.code).then(() => {
        btn.textContent = t("copied");
        setTimeout(() => btn.textContent = t("copy"), 1200);
      });
    };
  });
}
)HTML";

    static constexpr std::string_view kPart3 = R"HTML(function renderSidebar(){
  const list = $("chatList");
  list.innerHTML = "";
  for (const c of chats){
    const item = document.createElement("div");
    item.className = "chat-item" + (c.id === activeChatId ? " active" : "");
    const title = document.createElement("span");
    title.className = "chat-title";
    title.textContent = c.title || (lang === "ko" ? "새 대화" : "New Chat");
    const del = document.createElement("button");
    del.className = "chat-del";
    del.innerHTML = "&times;";
    del.onclick = async e => {
      e.stopPropagation();
      // P1-5: Verify storage deletion succeeds BEFORE removing chat from UI list or creating blank chat!
      const delRes = await deleteChatFromStorage(c.id);
      if (!delRes || !delRes.ok){
        c.saveFailed = true;
        c.saveErrorMsg = t("storageFull");
        lastDeleteErrorMsg = t("storageFull");
        refreshLoadBanner();
        renderSidebar();
        return;
      }
      lastDeleteErrorMsg = "";
      const rmInfo = removeDeletedChatFromUi(c.id, { deferRender: true });
      if (rmInfo.createdBlank){
        await saveChat(chats[0]);
      }
      updateSendBtnForActive();
      refreshLoadBanner();
      renderSidebar(); renderChat();
    };
    item.onclick = () => {
      if (activeChatId !== c.id){
        chatGen++;
        leaveActiveChatComposer();
        activeChatId = c.id;
        restoreDraftFor(c.id);
      } else {
        activeChatId = c.id;
      }
      lastDeleteErrorMsg = "";
      $("sidebar").classList.remove("open");
      updateSendBtnForActive();
      refreshLoadBanner();
      renderSidebar(); renderChat();
    };
    item.appendChild(title);
    item.appendChild(del);
    list.appendChild(item);
  }
}

function findMsgNode(msgId){
  if (!msgId) return null;
  if (typeof chatEl.querySelector === "function"){
    const escId = String(msgId).replace(/\\/g, "\\\\").replace(/"/g, '\\"');
    const hit = chatEl.querySelector(`[data-msg-id="${escId}"]`);
    if (hit) return hit;
  }
  const kids = chatEl.children || [];
  for (let i = 0; i < kids.length; i++){
    const el = kids[i];
    if (el && ((el.dataset && el.dataset.msgId === msgId) || (typeof el.getAttribute === "function" && el.getAttribute("data-msg-id") === msgId))){
      return el;
    }
  }
  return null;
}

function buildMsgNode(msg, idx){
  const d = document.createElement("div");
  d.className = "msg " + msg.role;
  if (msg.id){
    d.dataset.msgId = msg.id;
    if (typeof d.setAttribute === "function") d.setAttribute("data-msg-id", msg.id);
  }
  const head = document.createElement("div");
  head.className = "msg-head";
  head.innerHTML = `<span>${msg.role === "user" ? (lang==="ko"?"사용자":"User") : (msg.model || serverInfo.model)}</span>`;
  const acts = document.createElement("div");
  acts.className = "msg-actions";
  const cpBtn = document.createElement("button");
  cpBtn.className = "msg-act";
  cpBtn.textContent = t("copy");
  cpBtn.onclick = () => {
    navigator.clipboard?.writeText(msg.text || "").then(() => {
      cpBtn.textContent = t("copied");
      setTimeout(() => cpBtn.textContent = t("copy"), 1200);
    });
  };
  acts.appendChild(cpBtn);
  if (msg.role === "user"){
    const edBtn = document.createElement("button");
    edBtn.className = "msg-act";
    edBtn.textContent = t("edit");
    edBtn.onclick = () => {
      const ec = activeChat();
      if (!ec || activeRuns.has(ec.id) || pendingSaveChats.has(ec.id)) return;
      showEditMode(ec.id, msg);
    };
    acts.appendChild(edBtn);
  } else {
    const rgBtn = document.createElement("button");
    rgBtn.className = "msg-act";
    rgBtn.textContent = t("regen");
    rgBtn.onclick = async () => {
      let rc = activeChat();
      if (!rc || activeRuns.has(rc.id) || pendingSaveChats.has(rc.id)) return;
      // R15 P0-5 + R16 P1-1: Whenever a known tombstone (`readDelMirror()[cid]`) OR unverified rescue/pre-delete
      // state exists for `rc.id`, verify authoritative IDB state FIRST via `syncChatsFromStorage()` before starting
      // ANY Regenerate inference — NEVER fire `/v1/chat/completions` on a deleted chat or missing parent message!
      const origId = rc.id;
      const knownDelTs = Number(readDelMirror()[origId] || 0);
      if (knownDelTs > 0 || isBlockedByUnverifiedRescueState(origId, knownDelTs)){
        await syncChatsFromStorage();
        const delTsAfter = Number(readDelMirror()[origId] || 0);
        const stillHasOrig = chats.some(x => x.id === origId);
        if (stillHasOrig && (delTsAfter > 0 || isBlockedByUnverifiedRescueState(origId, delTsAfter))){
          const stillC = chats.find(x => x.id === origId);
          if (stillC && hasEligibleNonMirrorWork(origId, delTsAfter, true)){
            stillC.saveFailed = true;
            stillC.saveErrorMsg = t("storageFull");
            refreshLoadBanner();
          }
          return;
        }
        rc = activeChat();
        if (!rc || (rc.id === origId && delTsAfter > 0)) return;
        if (!rc.messages.some(m => m && m.id === msg.id)) return;
      }
      if (editingState) clearEditMode(false);
      // P0-4 + CX R4 P0-1: Pin targetChatId, targetUserMsgId, and regenOldMsgId BEFORE any await,
      // and NEVER delete/tombstone the existing answer until the regenerated turn completes cleanly!
      let parentUserMsgId = msg.parentUserMsgId || null;
      if (!parentUserMsgId || !rc.messages.some(m => m && m.id === parentUserMsgId)){
        parentUserMsgId = null;
        const liveMsgIdx = rc.messages.findIndex(m => m && m.id === msg.id);
        for (let k = (liveMsgIdx >= 0 ? liveMsgIdx : idx) - 1; k >= 0; k--){
          if (rc.messages[k] && rc.messages[k].role === "user" && rc.messages[k].id){
            parentUserMsgId = rc.messages[k].id;
            break;
          }
        }
      }
      if (!parentUserMsgId || !rc.messages.some(m => m && m.id === parentUserMsgId)) return;
      const reqId = makeReqId();
      const reqStartedAt = Date.now();
      const hadMirrorAtStart = Boolean(readDelMirror()[rc.id] || readRescueMirrorEntries()[rc.id]);
      const baselineMsgIds = (idbBaselineByChatId.get(String(rc.id)) || rc.persistedIds || []).slice();
      return runAssistantTurn({
        targetChatId: rc.id,
        targetUserMsgId: parentUserMsgId,
        regenOldMsgId: msg.id,
        reqId,
        requestStartedAt: reqStartedAt,
        isRegenerate: true,
        isUserInitiated: true,
        hadMirrorAtStart,
        baselineMsgIds
      });
    };
    acts.appendChild(rgBtn);
  }
  head.appendChild(acts);
  d.appendChild(head);

  if (msg.images && msg.images.length){
    const imRow = document.createElement("div");
    imRow.className = "msg-imgs";
    for (const src of msg.images){
      const img = document.createElement("img");
      img.src = src;
      imRow.appendChild(img);
    }
    d.appendChild(imRow);
  }

  let thinkDetails = null, thinkBody = null, thinkSum = null;
  if (msg.reasoning){
    thinkDetails = document.createElement("details");
    thinkDetails.className = "think";
    thinkSum = document.createElement("summary");
    thinkSum.textContent = t("thinking") + (msg.thinkSec ? ` (${msg.thinkSec.toFixed(1)}s)` : "");
    thinkBody = document.createElement("div");
    thinkBody.className = "think-body";
    thinkBody.textContent = msg.reasoning;
    thinkDetails.appendChild(thinkSum);
    thinkDetails.appendChild(thinkBody);
    d.appendChild(thinkDetails);
  }

  const body = document.createElement("div");
  body.className = "md";
  if (msg.role === "assistant"){
    const r = renderMarkdown(msg.text || "");
    body.innerHTML = r.html;
    wireCopyButtons(body, r.blocks);
  } else {
    body.style.whiteSpace = "pre-wrap";
    body.textContent = msg.text || "";
  }
  d.appendChild(body);

  if (msg.tool_calls && msg.tool_calls.length){
    for (const tc of msg.tool_calls){
      const tcEl = document.createElement("div");
      tcEl.className = "toolcall";
      tcEl.textContent = "tool_call: " + (tc.function ? tc.function.name + "(" + tc.function.arguments + ")" : JSON.stringify(tc));
      d.appendChild(tcEl);
    }
  }

  if (msg.meta){
    const m = document.createElement("div");
    m.className = "meta";
    m.innerHTML =
      `<span><b>${msg.meta.toks.toFixed(1)} tok/s</b></span>` +
      `<span>E[&tau;] = <b>${msg.meta.tau.toFixed(2)}</b></span>` +
      `<span>TTFT = <b>${msg.meta.ttft.toFixed(0)} ms</b></span>` +
      `<span class="${msg.meta.cached>0?'hit':''}">KV: <b>${msg.meta.cached}/${msg.meta.prompt}</b></span>`;
    d.appendChild(m);
  }
  return { wrap: d, body, thinkDetails, thinkBody, thinkSum };
}

function renderChat(){
  chatEl.innerHTML = "";
  const c = activeChat();
  if (!c.messages.length){
    chatEl.innerHTML = `<div class="empty"><h2>${t("emptyTitle")}</h2><p>${t("emptyDesc")}</p></div>`;
    return;
  }
  c.messages.forEach((m, i) => chatEl.appendChild(buildMsgNode(m, i).wrap));
  chatEl.scrollTop = chatEl.scrollHeight;
}

function renderImageStrip(){
  const strip = $("imgStrip");
  strip.innerHTML = "";
  pendingImages.forEach((url, i) => {
    const box = document.createElement("div");
    box.className = "img-thumb";
    const img = document.createElement("img");
    img.src = url;
    const rm = document.createElement("button");
    rm.innerHTML = "&times;";
    rm.onclick = () => { pendingImages.splice(i, 1); renderImageStrip(); };
    box.appendChild(img);
    box.appendChild(rm);
    strip.appendChild(box);
  });
}

function addImageFiles(files){
  const initialOwnerId = activeChatId;
  const ownerChat = chats.find(x => x.id === initialOwnerId);
  if (ownerChat) ownerChat._autoBlankOriginId = null;
  for (const f of files){
    if (!f || !f.type.startsWith("image/")) continue;
    const r = new FileReader();
    // R12 P1-1: Track mutable ownership `{ chatId }` in `activeImageReads` so `migrateChatIdInMemory()`
    // retargets in-flight FileReaders cleanly onto `rescueId` for BOTH image delivery AND counter decrement!
    const readOwner = { chatId: initialOwnerId };
    activeImageReads.add(readOwner);
    if (readOwner.chatId) inFlightImageReads.set(readOwner.chatId, (inFlightImageReads.get(readOwner.chatId) || 0) + 1);
    let finished = false;
    const doneRead = () => {
      if (finished) return;
      finished = true;
      activeImageReads.delete(readOwner);
      const cidNow = readOwner.chatId;
      if (!cidNow) return;
      const n = (inFlightImageReads.get(cidNow) || 1) - 1;
      if (n <= 0) inFlightImageReads.delete(cidNow); else inFlightImageReads.set(cidNow, n);
    };
    r.onload = () => {
      const cidNow = readOwner.chatId;
      doneRead();
      if (activeChatId === cidNow){
        pendingImages.push(r.result);
        renderImageStrip();
      } else if (cidNow){
        let absorbed = false;
        if (!chats.some(x => x.id === cidNow)){
          for (const entry of pendingSyncSubmits.values()){
            if (entry.removedBySync && entry.capturedImageReads && entry.capturedImageReads.includes(readOwner)){
              if (!entry.capturedLiveDraft) entry.capturedLiveDraft = { text: "", images: [] };
              entry.capturedLiveDraft.images.push(r.result);
              absorbed = true;
            }
          }
        }
        if (!absorbed){
          const dr = chatDrafts.get(cidNow) || { text: "", images: [] };
          dr.images.push(r.result);
          chatDrafts.set(cidNow, dr);
        }
      }
    };
    r.onerror = doneRead;
    r.onabort = doneRead;
    r.readAsDataURL(f);
  }
}

function authHeaders(){
  const h = { "Content-Type": "application/json" };
  const k = ($("apiKey").value || "").trim();
  if (k) h["Authorization"] = "Bearer " + k;
  return h;
}
)HTML";

    static constexpr std::string_view kPart4 = R"HTML(async function pollStatus(){
  try {
    const r = await fetch("/health");
    const d = await r.json();
    const pill = $("statusPill"), txt = $("statusTxt");
    const isUnavailable = (r.status === 503 || d.status === "loading" || d.status === "error" || d.status === "unloaded");
    if (isUnavailable){
      pill.className = "pill warn";
      txt.textContent = d.status === "unloaded" ? "unloaded" : (d.status === "error" ? "error" : "loading...");
      loadedModelId = "";
      if (d.status === "loading"){
        serverBannerMsg = t("loadingModel") + (d.model ? " (" + d.model + ")" : "");
      } else if (d.error){
        serverBannerMsg = d.error;
      } else {
        serverBannerMsg = "";
      }
      refreshLoadBanner();
    } else {
      serverBannerMsg = "";
      refreshLoadBanner();
      serverInfo = d;
      loadedModelId = (d.loaded === false) ? "" : (d.model || "");
      pill.className = "pill ok";
      txt.textContent = (d.loaded === false && d.router_mode)
        ? "idle (router)"
        : ((d.dflash ? "DFlash " : "") + (d.kv_mode || d.kv_format || t("ready")));
    }
    if (d.max_context) $("maxTok").max = String(d.max_context);
    if (d.default_max_tokens && !$("maxTok").dataset.touched){
      const cap = d.max_context ? Math.min(d.default_max_tokens, Math.max(16, d.max_context - 64)) : d.default_max_tokens;
      $("maxTok").value = String(cap);
    }
    $("attachBtn").style.display = d.vision ? "inline-flex" : "none";
    // P1-7: ALWAYS fetch `/v1/models` even on `503 status=error` so Router Mode users can switch to a healthy catalog model!
    const ms = $("modelSelect");
    const mr = await fetch("/v1/models", { headers: authHeaders() });
    if (mr.ok){
      const md = await mr.json();
      const curVal = ms.value || ((d.status !== "error") ? d.model : "");
      ms.innerHTML = "";
      let foundLoaded = "";
      for (const m of (md.data || [])){
        if (m.loaded) foundLoaded = m.id;
        const opt = document.createElement("option");
        opt.value = m.id;
        opt.textContent = (m.loaded ? "* " : "") + m.id;
        if (m.id === curVal || (!curVal && m.loaded)) opt.selected = true;
        ms.appendChild(opt);
      }
      if (foundLoaded) loadedModelId = foundLoaded;
      if (!ms.options.length && d.model){
        const opt = document.createElement("option");
        opt.value = d.model; opt.textContent = d.model; ms.appendChild(opt);
      }
    }
    if (!isUnavailable){
      const sr = await fetch("/slots", { headers: authHeaders() });
      if (sr.ok){
        const sd = await sr.json();
        const kp = sd.kv_pool || {};
        const tot = kp.total_pages || kp.total_blocks || 0;
        const used = (kp.active_pinned_pages || kp.allocated_blocks || 0) + (kp.cached_evictable_pages || kp.cached_free_blocks || 0);
        const pct = tot > 0 ? Math.min(100, Math.round(used * 100 / tot)) : 0;
        const act = (sd.telemetry && sd.telemetry.active_slots) || sd.active_slots || 0;
        $("kvTxt").textContent = `S:${act}/${sd.max_slots||1} KV:${pct}%`;
        $("kvFill").style.width = pct + "%";
      }
    }
  } catch {
    $("statusPill").className = "pill err";
    $("statusTxt").textContent = t("offline");
  }
}

async function ensureSelectedModelLoaded(targetId, signal){
  if (!targetId || targetId === "default" || loadedModelId === targetId) return;
  serverBannerMsg = t("loadingModel") + " (" + targetId + ")";
  refreshLoadBanner();
  const lr = await fetch("/v1/models/load", {
    method: "POST", headers: authHeaders(), body: JSON.stringify({ model: targetId }), signal
  });
  if (!lr.ok){
    throw new Error(`Model load failed (HTTP ${lr.status}): ` + await lr.text());
  }
  loadedModelId = targetId;
  serverBannerMsg = "";
  refreshLoadBanner();
  await pollStatus();
}
)HTML";

    static constexpr std::string_view kPart4b = R"HTML(// P0-1 + P0-4 + P1-4 + CX R4 P0-1: Per-chat run ownership across initial save + stream + final save,
// dynamic `[data-msg-id]` DOM lookup (never stale chatGen/last-assistant fallback!), and strict regen guard.
async function runAssistantTurn(opts){
  const o = opts || {};
  const myGen = chatGen;
  let targetChatId = o.targetChatId || activeChatId;
  const reqId = o.reqId || (o.runToken && o.runToken.reqId) || makeReqId();
  const requestStartedAt = Number(o.requestStartedAt || (o.runToken && o.runToken.startedAt)) || Date.now();
  const regenOldMsgId = o.regenOldMsgId || null;
  let runToken = o.runToken || null;
  let ctrl = null;
  if (runToken){
    if (runToken.chatId) targetChatId = runToken.chatId;
    if (!runToken.startedAt) runToken.startedAt = requestStartedAt;
    if (!runToken.reqId) runToken.reqId = reqId;
    if (activeRuns.get(targetChatId) !== runToken || runToken.ctrl.signal.aborted) return;
    ctrl = runToken.ctrl;
  } else {
    if (activeRuns.has(targetChatId) || pendingSaveChats.has(targetChatId) || hasPendingSubmitForChat(targetChatId)) return;
    ctrl = new AbortController();
    runToken = {
      ctrl,
      chatId: targetChatId,
      reqId,
      startedAt: requestStartedAt,
      isUserInitiated: Boolean(o.isUserInitiated || regenOldMsgId),
      isRegenerate: Boolean(regenOldMsgId),
      hadMirrorAtStart: Boolean(o.hadMirrorAtStart),
      createdUserMsgId: o.createdUserMsgId ? String(o.createdUserMsgId) : "",
      parentUserMsgId: o.targetUserMsgId ? String(o.targetUserMsgId) : "",
      deletedMsgIds: Array.isArray(o.deletedMsgIds) ? o.deletedMsgIds.slice() : [],
      archivedMsgs: Array.isArray(o.archivedMsgs) ? o.archivedMsgs.map(m => Object.assign({}, m)) : [],
      baselineMsgIds: Array.isArray(o.baselineMsgIds) ? o.baselineMsgIds.slice() : []
    };
    activeRuns.set(targetChatId, runToken);
    updateSendBtnForActive();
  }
  const curTargetId = () => (runToken && runToken.chatId) ? runToken.chatId : targetChatId;
  const c = chats.find(x => x.id === curTargetId());
  if (!c){
    const tid = curTargetId();
    if (activeRuns.get(tid) === runToken){ activeRuns.delete(tid); updateSendBtnForActive(); }
    return;
  }
  let parentUserMsgId = o.targetUserMsgId || null;
  if (!parentUserMsgId){
    for (let i = c.messages.length - 1; i >= 0; i--){
      if (c.messages[i] && c.messages[i].role === "user" && c.messages[i].id){
        parentUserMsgId = c.messages[i].id;
        break;
      }
    }
  }
  runToken.parentUserMsgId = parentUserMsgId || "";
  if (!runToken.baselineMsgIds || !runToken.baselineMsgIds.length){
    runToken.baselineMsgIds = (idbBaselineByChatId.get(String(c.id)) || c.persistedIds || []).slice();
  }
  if (regenOldMsgId && !runToken.hadMirrorAtStart){
    recordOutageReq(c.id, {
      reqId: runToken.reqId,
      requestStartedAt,
      isUserInitiated: true,
      isRegenerate: true,
      hadMirrorAtStart: false,
      createdUserMsgId: "",
      parentUserMsgId: parentUserMsgId || "",
      ownedIds: [],
      deletedMsgIds: [],
      baselineMsgIds: runToken.baselineMsgIds
    });
  }
  const promptSlice = [];
  for (const m of c.messages){
    if (regenOldMsgId && m.id === regenOldMsgId) continue;
    promptSlice.push(m);
    if (parentUserMsgId && m.id === parentUserMsgId) break;
  }
  const apiMessages = [];
  const sys = ($("sysPrompt").value || "").trim();
  if (sys) apiMessages.push({ role: "system", content: sys });
  for (const m of promptSlice){
    if (m.role === "user" && m.images && m.images.length){
      const parts = m.images.map(u => ({ type: "image_url", image_url: { url: u } }));
      if (m.text) parts.push({ type: "text", text: m.text });
      apiMessages.push({ role: "user", content: parts });
    } else {
      const mo = { role: m.role, content: m.text || "" };
      if (m.reasoning) mo.reasoning_content = m.reasoning;
      if (m.tool_calls && m.tool_calls.length) mo.tool_calls = m.tool_calls;
      apiMessages.push(mo);
    }
  }

  const chosenModel = $("modelSelect").value || serverInfo.model || "default";
  const aMsg = { id: makeMsgId(), role: "assistant", parentUserMsgId, reqId: runToken.reqId, model: chosenModel, text: "", reasoning: "", tool_calls: [], thinkSec: 0, meta: null, createdAt: requestStartedAt };
  runToken.assistantMsgId = aMsg.id;
  let oldRegenBackup = null;
  if (regenOldMsgId){
    const oldRegenIdx = c.messages.findIndex(m => m.id === regenOldMsgId);
    if (oldRegenIdx >= 0){
      oldRegenBackup = Object.assign({}, c.messages[oldRegenIdx]);
      c.messages.splice(oldRegenIdx, 1, aMsg);
    } else {
      const pIdx = parentUserMsgId ? c.messages.findIndex(m => m.id === parentUserMsgId) : -1;
      c.messages.splice(pIdx >= 0 ? pIdx + 1 : c.messages.length, 0, aMsg);
    }
  } else {
    const pIdx = parentUserMsgId ? c.messages.findIndex(m => m.id === parentUserMsgId) : -1;
    c.messages.splice(pIdx >= 0 ? pIdx + 1 : c.messages.length, 0, aMsg);
  }
  if (activeChatId === curTargetId()) renderChat();
  let thinkT0 = 0;

  // Dynamic `[data-msg-id]` live DOM updater (P1-4: survives A->B->A chat switch & targets exact mid-chat regen node!)
  const paintLiveReasoning = () => {
    if (activeChatId !== curTargetId()) return;
    const wrap = findMsgNode(aMsg.id);
    if (!wrap) return;
    const bodyEl = wrap.querySelector(".md");
    let td = wrap.querySelector("details.think");
    if (!td){
      td = document.createElement("details");
      td.className = "think";
      td.open = true;
      const sum = document.createElement("summary");
      const tb = document.createElement("div");
      tb.className = "think-body";
      td.appendChild(sum);
      td.appendChild(tb);
      if (bodyEl) wrap.insertBefore(td, bodyEl); else wrap.appendChild(td);
    }
    const sumEl = td.querySelector("summary");
    const tbEl = td.querySelector(".think-body");
    if (sumEl) sumEl.textContent = `${t("thinking")} (${aMsg.thinkSec.toFixed(1)}s)`;
    if (tbEl) tbEl.textContent = aMsg.reasoning;
  };
  const paintMd = () => {
    if (activeChatId !== curTargetId()) return;
    const wrap = findMsgNode(aMsg.id);
    const bodyEl = wrap ? wrap.querySelector(".md") : null;
    if (!bodyEl) return;
    const r = renderMarkdown(aMsg.text);
    bodyEl.innerHTML = r.html;
    wireCopyButtons(bodyEl, r.blocks);
    chatEl.scrollTop = chatEl.scrollHeight;
  };
  const focusIfSameGen = () => { if(myGen !== chatGen) return; promptEl.focus(); };
)HTML";

    static constexpr std::string_view kPart4c = R"HTML(
  let sawDone = false, sawFinishReason = false, lastFinishReason = "", turnFailed = false, aborted = false;
  try {
    // CX P1 #10: Auto-load selected model via `POST /v1/models/load` when Router Mode or unloaded server has no resident model!
    if (!loadedModelId || loadedModelId !== chosenModel){
      await ensureSelectedModelLoaded(chosenModel, ctrl.signal);
    }
    if (ctrl.signal.aborted){ aborted = true; return; }
    const reqBody = {
      model: chosenModel,
      messages: apiMessages,
      stream: true,
      stream_options: { include_usage: true },
      temperature: parseFloat($("temp").value || "0"),
      top_p: parseFloat($("topP").value || "1"),
      top_k: parseInt($("topK").value || "0", 10),
      min_p: parseFloat($("minP").value || "0"),
      repetition_penalty: parseFloat($("repPen").value || "1"),
      max_tokens: parseInt($("maxTok").value || "4096", 10),
      reasoning_effort: $("reasonSel").value || "auto"
    };
    const seedStr = ($("seedBox").value || "").trim();
    if (seedStr !== "") reqBody.seed = parseInt(seedStr, 10);
    const rawSchema = ($("schemaBox").value || "").trim();
    if (rawSchema){
      reqBody.response_format = { type: "json_schema", json_schema: { name: "custom", strict: true, schema: JSON.parse(rawSchema) } };
    }

    const resp = await fetch("/v1/chat/completions", {
      method: "POST", headers: authHeaders(), body: JSON.stringify(reqBody), signal: ctrl.signal
    });
    if (ctrl.signal.aborted){ aborted = true; return; }
    if (!resp.ok){
      turnFailed = true;
      aMsg.text = `HTTP ${resp.status}: ` + await resp.text();
      if (activeChatId === curTargetId()){
        const wrap = findMsgNode(aMsg.id);
        const bodyEl = wrap ? wrap.querySelector(".md") : null;
        if (bodyEl) bodyEl.textContent = aMsg.text;
      }
      return;
    }
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = "", finalMeta = null, finalUsage = null, renderTick = 0;
    while (true){
      const { value, done } = await reader.read();
      if (ctrl.signal.aborted){ aborted = true; return; }
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf("\n\n")) !== -1){
        const frame = buf.slice(0, idx).trim();
        buf = buf.slice(idx + 2);
        for (const line of frame.split("\n")){
          if (!line.startsWith("data:")) continue;
          const payload = line.slice(5).trim();
          if (payload === "[DONE]"){ sawDone = true; continue; }
          const ev = JSON.parse(payload);
          // P0-3: Latch `turnFailed = true` immediately on ANY top-level SSE `ev.error` (never overridden by prior `finish_reason="stop"` or `[DONE]`!).
          if (ev && ev.error){
            turnFailed = true;
            const emsg = (typeof ev.error === "object" && ev.error.message) ? ev.error.message : String(ev.error);
            aMsg.text += (aMsg.text ? "\n" : "") + `[Error: ${emsg}]`;
            paintMd();
            continue;
          }
          if (ev.choices && ev.choices.length){
            const ch0 = ev.choices[0];
            if (ch0.finish_reason !== undefined && ch0.finish_reason !== null && ch0.finish_reason !== ""){
              sawFinishReason = true;
              lastFinishReason = String(ch0.finish_reason);
            }
            const delta = ch0.delta || {};
            if (delta.reasoning_content){
              if (!thinkT0) thinkT0 = performance.now();
              aMsg.reasoning += delta.reasoning_content;
              aMsg.thinkSec = (performance.now() - thinkT0) / 1000;
              paintLiveReasoning();
            }
            if (delta.content){
              if (!aMsg.text && activeChatId === targetChatId){
                const wrap = findMsgNode(aMsg.id);
                const td = wrap ? wrap.querySelector("details.think") : null;
                if (td && td.open) td.open = false;
              }
              aMsg.text += delta.content;
              const now = performance.now();
              if (now - renderTick > 45){ renderTick = now; paintMd(); }
            }
            if (delta.tool_calls && delta.tool_calls.length){
              for (const tc of delta.tool_calls) aMsg.tool_calls.push(tc);
            }
          }
          if (ev.meta_info) finalMeta = ev.meta_info;
          if (ev.usage) finalUsage = ev.usage;
        }
      }
    }
    paintMd();
    if (finalMeta && finalUsage){
      const cached = (finalUsage.prompt_tokens_details && finalUsage.prompt_tokens_details.cached_tokens) || 0;
      aMsg.meta = { toks: finalMeta.decode_tok_per_s || 0, tau: finalMeta.spec_accept_length || 1, ttft: finalMeta.prefill_ms || 0, cached, prompt: finalUsage.prompt_tokens || 0 };
    }
  } catch (e){
    if (e && e.name === "AbortError"){ aborted = true; }
    else { turnFailed = true; aMsg.text += `\n[Error: ${e ? e.message : String(e)}]`; }
  } finally {
    try {
      targetChatId = curTargetId();
      const liveChat = chats.find(x => x.id === targetChatId);
      // R17 P0-1: Re-verify request ownership & tombstone-abort state BEFORE writing anything to memory or IDB!
      const isStillOwned = Boolean(!runToken.abortedByTombstone && !aborted && activeRuns.get(targetChatId) === runToken);
      if (liveChat && !runToken.abortedByTombstone){
        if (regenOldMsgId){
          // CX R4 P0-1 + R5 Strict Regen Guard + R17 P0-1: REQUIRE active ownership & non-empty final answer!
          const hasFinalAnswer = Boolean(
            (aMsg.text && aMsg.text.trim()) || (aMsg.tool_calls && aMsg.tool_calls.length)
          );
          const badFinishReason = (lastFinishReason === "error" || lastFinishReason === "content_filter");
          const truncatedReasoningOnly = !hasFinalAnswer && Boolean(aMsg.reasoning && aMsg.reasoning.trim());
          const regenSucceeded = isStillOwned && !turnFailed && sawDone && sawFinishReason &&
                                 !badFinishReason && !truncatedReasoningOnly && hasFinalAnswer;
          if (regenSucceeded){
            const curIdx = liveChat.messages.findIndex(m => m.id === aMsg.id);
            if (curIdx >= 0){
              liveChat.messages[curIdx] = aMsg;
            } else {
              const oldIdx = liveChat.messages.findIndex(m => m.id === regenOldMsgId);
              if (oldIdx >= 0) liveChat.messages.splice(oldIdx, 1, aMsg);
              else {
                const pIdx = parentUserMsgId ? liveChat.messages.findIndex(m => m.id === parentUserMsgId) : -1;
                liveChat.messages.splice(pIdx >= 0 ? pIdx + 1 : liveChat.messages.length, 0, aMsg);
              }
            }
            const saveRes = await saveChat(liveChat, {
              candidateMessages: liveChat.messages,
              ownedIds: [aMsg.id],
              baseIds: liveChat.persistedIds,
              deletedMsgIds: [regenOldMsgId],
              archivedMsgs: oldRegenBackup ? [oldRegenBackup] : [],
              reqId: runToken.reqId,
              isRegenerate: true,
              isUserInitiated: true,
              isCompletionSave: true,
              hadMirrorAtStart: runToken.hadMirrorAtStart,
              createdUserMsgId: "",
              requestStartedAt,
              parentUserMsgId,
              baselineMsgIds: runToken.baselineMsgIds
            });
            if (saveRes && saveRes.redirectedChatId){
              targetChatId = saveRes.redirectedChatId;
              runToken.chatId = targetChatId;
            }
            if (!saveRes.ok && saveRes.reason !== "deleted" && saveRes.reason !== "rescued_prior_only"){
              // R16 P0-3 + R19 P0-1: Preserve unsaved regenerated completion + warning on quota failure only!
              const uSet = new Set(liveChat.unsavedIds || []);
              uSet.add(aMsg.id);
              liveChat.unsavedIds = Array.from(uSet);
              const dSet = new Set(liveChat.pendingEditDeleteIds || []);
              dSet.add(regenOldMsgId);
              liveChat.pendingEditDeleteIds = Array.from(dSet);
              liveChat.saveFailed = true;
              liveChat.saveErrorMsg = t("storageFull");
              refreshLoadBanner();
            }
          } else {
            removeOutageReq(targetChatId, runToken.reqId);
            if (oldRegenBackup){
              const curIdx = liveChat.messages.findIndex(m => m.id === aMsg.id);
              const dupOld = liveChat.messages.some(m => m.id === oldRegenBackup.id);
              if (curIdx >= 0){
                if (dupOld) liveChat.messages.splice(curIdx, 1);
                else liveChat.messages.splice(curIdx, 1, oldRegenBackup);
              }
            }
          }
        } else if (isStillOwned){
          const curIdx = liveChat.messages.findIndex(m => m.id === aMsg.id);
          if (curIdx >= 0){
            liveChat.messages[curIdx] = aMsg;
          } else {
            const pIdx = parentUserMsgId ? liveChat.messages.findIndex(m => m.id === parentUserMsgId) : -1;
            liveChat.messages.splice(pIdx >= 0 ? pIdx + 1 : liveChat.messages.length, 0, aMsg);
          }
          const saveRes = await saveChat(liveChat, {
            candidateMessages: liveChat.messages,
            ownedIds: [aMsg.id],
            baseIds: liveChat.persistedIds,
            deletedMsgIds: Array.isArray(runToken.deletedMsgIds) ? runToken.deletedMsgIds.slice() : [],
            archivedMsgs: Array.isArray(runToken.archivedMsgs) ? runToken.archivedMsgs.map(m => Object.assign({}, m)) : [],
            reqId: runToken.reqId,
            isRegenerate: false,
            isUserInitiated: false,
            isCompletionSave: true,
            hadMirrorAtStart: runToken.hadMirrorAtStart,
            createdUserMsgId: runToken.createdUserMsgId || "",
            requestStartedAt,
            parentUserMsgId,
            baselineMsgIds: runToken.baselineMsgIds
          });
          if (saveRes && saveRes.redirectedChatId){
            targetChatId = saveRes.redirectedChatId;
            runToken.chatId = targetChatId;
          }
        }
      }
    } finally {
      // P0-1 & R11 P0-2: Hold per-chat run ownership until AFTER final save completes, tracking migrated `chatId`!
      targetChatId = curTargetId();
      if (activeRuns.get(targetChatId) === runToken) activeRuns.delete(targetChatId);
      updateSendBtnForActive();
    }
    renderSidebar();
    if (activeChatId === targetChatId){
      renderChat();
      if(myGen === chatGen){ focusIfSameGen(); }
    }
    pollStatus();
  }
}
)HTML";

    static constexpr std::string_view kPart5 = R"HTML(function restoreDeletedDraftSafely(origChatId, origPromptText, origImages, delRes, opts){
  const o = opts || {};
  const imgs = Array.isArray(origImages) ? origImages.slice() : [];
  const hasOrigInput = Boolean((origPromptText && origPromptText.length) || imgs.length || o.forceCreate);
  if (!hasOrigInput) return null;
  const curAfter = activeChat();
  const curIsUnusedBlank = Boolean(
    curAfter && curAfter.id === activeChatId &&
    !curAfter.title &&
    !(curAfter.messages && curAfter.messages.length) &&
    !(curAfter.persistedIds && curAfter.persistedIds.length) &&
    !promptEl.value && !pendingImages.length &&
    !chatDrafts.has(curAfter.id) &&
    !(inFlightImageReads.get(activeChatId) || 0)
  );
  const explicitAutoBlank = curIsUnusedBlank && (
    Boolean(delRes && delRes.createdBlank && delRes.newChatId && activeChatId === delRes.newChatId) ||
    Boolean(curAfter._autoBlankOriginId && curAfter._autoBlankOriginId === origChatId)
  );
  if (explicitAutoBlank){
    curAfter._autoBlankOriginId = null;
    promptEl.value = origPromptText || "";
    promptEl.style.height = "auto";
    promptEl.style.height = Math.min(200, promptEl.scrollHeight) + "px";
    pendingImages = imgs;
    renderImageStrip();
    return curAfter.id;
  } else {
    // Leave whatever existing/used/user-created Chat B is active 100% untouched and preserve A's full
    // `(text, images)` atomically in an isolated fresh blank recovery draft chat!
    const recoveryChat = makeBlankChat();
    chats.unshift(recoveryChat);
    chatDrafts.set(recoveryChat.id, { text: origPromptText || "", images: imgs });
    renderSidebar();
    return recoveryChat.id;
  }
}
function parkDraftSeparately(draftText, draftImages, opts){
  const o = opts || {};
  const imgs = Array.isArray(draftImages) ? draftImages.slice() : [];
  if (!(draftText && draftText.length) && !imgs.length && !o.forceCreate) return null;
  const parked = makeBlankChat();
  chats.push(parked);
  chatDrafts.set(parked.id, { text: draftText || "", images: imgs });
  renderSidebar();
  return parked.id;
}
function isSameEditSession(snapEdit, liveEdit, expectedChatId){
  const liveForChat = (liveEdit && (!expectedChatId || liveEdit.chatId === expectedChatId)) ? liveEdit : null;
  if (!snapEdit && !liveForChat) return true;
  if (!snapEdit || !liveForChat) return false;
  return snapEdit.editSessionId === liveForChat.editSessionId && snapEdit.msgId === liveForChat.msgId;
}
function sameImageArrays(a, b){
  const la = Array.isArray(a) ? a : [];
  const lb = Array.isArray(b) ? b : [];
  return la.length === lb.length && la.every((v, i) => v === lb[i]);
}
async function sendOrStop(){
  if (activeRuns.has(activeChatId)){ activeRuns.get(activeChatId).ctrl.abort(); return; }
  if (pendingSaveChats.has(activeChatId)) return;
  let targetChat = activeChat();
  let origTargetChatId = targetChat.id;
  let targetChatId = origTargetChatId;
  if (activeRuns.has(targetChatId) || pendingSaveChats.has(targetChatId) || hasPendingSubmitForChat(targetChatId)) return;
  // R17 P0-3 + R18 P0-2/P0-3: Capture ONE complete immutable click-time submission snapshot (text, images,
  // AND full edit session identity) BEFORE any `await`, and NEVER read mutable global `editingState` later!
  const origSubmitSnap = {
    promptText: promptEl.value,
    text: promptEl.value.trim(),
    images: pendingImages.slice(),
    editing: (editingState && editingState.chatId === origTargetChatId)
      ? {
          editSessionId: editingState.editSessionId || 0,
          chatId: editingState.chatId,
          msgId: editingState.msgId,
          baseRev: editingState.baseRev,
          branchRemovedIds: (editingState.branchRemovedIds || []).slice()
        }
      : null
  };
  const origPromptText = origSubmitSnap.promptText;
  const text = origSubmitSnap.text;
  const origImages = origSubmitSnap.images;
  if (!text && !origImages.length) return;
  const preDelMirrorTs = Number(readDelMirror()[targetChatId] || 0);
  const preRescueEntry = readRescueMirrorEntries()[targetChatId];
  const preTombHint = Math.max(preDelMirrorTs, Number(preRescueEntry && preRescueEntry.tombTs) || 0);
  if (preTombHint > 0 && isBlockedByUnverifiedRescueState(targetChatId, preTombHint)){
    const submitEntry = {
      submitId: ++syncSubmitSeq,
      origChatId: origTargetChatId,
      currentChatId: origTargetChatId,
      capturedLiveDraft: null,
      capturedImageReads: [],
      removedBySync: false,
      migratedToId: "",
      delRes: null
    };
    pendingSyncSubmits.set(submitEntry.submitId, submitEntry);
    let syncRes = null;
    try {
      syncRes = await syncChatsFromStorage();
    } finally {
      pendingSyncSubmits.delete(submitEntry.submitId);
    }
    const actualMigratedId = submitEntry.migratedToId ||
      (syncRes && syncRes.migratedChats && syncRes.migratedChats.get(origTargetChatId)) || "";
    const migratedChatObj = actualMigratedId ? chats.find(x => x.id === actualMigratedId) : null;
    const origChatObj = chats.find(x => x.id === origTargetChatId) || null;
    const migratedToVerifiedRescue = Boolean(
      migratedChatObj && !readDelMirror()[migratedChatObj.id]
    );
    const liveChatIdForOrig = migratedChatObj ? migratedChatObj.id : (origChatObj ? origChatObj.id : (submitEntry.currentChatId || origTargetChatId));
    const liveDraftNow = submitEntry.removedBySync
      ? (submitEntry.capturedLiveDraft || { text: "", images: [] })
      : captureLiveDraftForChat(liveChatIdForOrig);
    const liveTextNow = liveDraftNow.text || "";
    const liveImgsNow = (liveDraftNow.images || []).slice();
    const textChanged = (liveTextNow !== origPromptText);
    const imgsChanged = !sameImageArrays(liveImgsNow, origImages);
    const switchedAway = (activeChatId !== liveChatIdForOrig);
    const editSessionChanged = !isSameEditSession(
      origSubmitSnap.editing, editingState, liveChatIdForOrig
    );
    const composerModifiedDuringSync = textChanged || imgsChanged || editSessionChanged || switchedAway;

    // R18 P0-2/P0-3 + R19 P0-2/P0-3/P0-4: Unified per-`origChatId` draft & FileReader preservation across ALL 3
    // sync outcomes (auto-selected rescue / deleted, persistent IDB outage, AND real migration), whether the user
    // stayed on Chat A, switched to Chat B, or had a preceding `storage` event remove Chat A first!
    if (!migratedToVerifiedRescue){
      if (origChatObj){
        // Outcome 2 (persistent IDB outage — active OR backgrounded after switching to Chat B!):
        origChatObj.saveFailed = true;
        origChatObj.saveErrorMsg = t("storageFull");
        refreshLoadBanner();
        if (!switchedAway && origSubmitSnap.editing && textChanged && editingState &&
            editingState.editSessionId === origSubmitSnap.editing.editSessionId){
          clearEditMode(false);
        }
        const needParkOrig = textChanged || !origImages.every(x => liveImgsNow.includes(x)) || (editSessionChanged && !switchedAway);
        if (needParkOrig) parkDraftSeparately(origPromptText, origImages);
      } else {
        // Outcome 1 (original chat removed & existing rescue or blank chat auto-selected):
        const removedFromId = submitEntry.currentChatId || origTargetChatId;
        const hasRemainingReads = Boolean(
          (submitEntry.capturedImageReads || []).some(r => r && activeImageReads.has(r) && r.chatId === removedFromId) ||
          (inFlightImageReads.get(removedFromId) || 0) > 0
        );
        const liveIsSupersetOfOrig = !textChanged && origImages.every(x => liveImgsNow.includes(x));
        if (liveIsSupersetOfOrig){
          const destId = restoreDeletedDraftSafely(origTargetChatId, liveTextNow, liveImgsNow, submitEntry.delRes, { forceCreate: hasRemainingReads });
          if (hasRemainingReads && destId) rehomeActiveImageReads(removedFromId, destId, submitEntry.capturedImageReads);
        } else {
          restoreDeletedDraftSafely(origTargetChatId, origPromptText, origImages, submitEntry.delRes);
          const parkedId = parkDraftSeparately(liveTextNow, liveImgsNow, { forceCreate: hasRemainingReads });
          if (hasRemainingReads && parkedId) rehomeActiveImageReads(removedFromId, parkedId, submitEntry.capturedImageReads);
        }
      }
      return;
    }
    if (composerModifiedDuringSync){
      // Outcome 3 (real migration, but text/images/Edit session changed OR user switched to Chat B mid-wait):
      // NEVER send unapproved input and NEVER touch Chat B's composer; keep `rescueId`'s draft untouched and park `Q4`!
      if (!switchedAway && origSubmitSnap.editing && textChanged && editingState &&
          editingState.editSessionId === origSubmitSnap.editing.editSessionId){
        clearEditMode(false);
      }
      const needParkOrig = textChanged || !origImages.every(x => liveImgsNow.includes(x)) || (editSessionChanged && !switchedAway);
      if (needParkOrig) parkDraftSeparately(origPromptText, origImages);
      return;
    }
    targetChat = migratedChatObj;
    origTargetChatId = targetChat.id;
    targetChatId = origTargetChatId;
    if (activeRuns.has(targetChatId) || pendingSaveChats.has(targetChatId) || hasPendingSubmitForChat(targetChatId)) return;
  }
)HTML";

    static constexpr std::string_view kPart5c = R"HTML(  const reqId = makeReqId();
  const reqStartedAt = Date.now();
  const hadMirrorAtStart = Boolean(readDelMirror()[targetChatId] || readRescueMirrorEntries()[targetChatId]);
  const baselineMsgIds = (idbBaselineByChatId.get(String(targetChatId)) || targetChat.persistedIds || []).slice();
  // R13 P0-1: Clear auto-blank origin marker immediately upon first send use!
  targetChat._autoBlankOriginId = null;
  // P0-1: Claim per-chat run ownership BEFORE initial user save so concurrent Regenerate/Edit/Send cannot race!
  const ctrl = new AbortController();
  const runToken = {
    ctrl,
    chatId: targetChatId,
    reqId,
    startedAt: reqStartedAt,
    isUserInitiated: true,
    isRegenerate: false,
    hadMirrorAtStart,
    createdUserMsgId: "",
    parentUserMsgId: "",
    deletedMsgIds: [],
    archivedMsgs: [],
    baselineMsgIds
  };
  activeRuns.set(targetChatId, runToken);
  updateSendBtnForActive();
  let handedOff = false;
  try {
    const prevMessagesSnap = targetChat.messages.slice();
    const prevTitleSnap = targetChat.title;
    // R18 P0-3: Strictly use click-time immutable `origSubmitSnap.editing` (NEVER mutable global `editingState`!).
    const prevEditingSnap = origSubmitSnap.editing
      ? Object.assign({}, origSubmitSnap.editing, { chatId: targetChatId, branchRemovedIds: origSubmitSnap.editing.branchRemovedIds.slice() })
      : null;
    let removedIds = [];
    let removedMsgs = [];
    let draftMessages;
    if (prevEditingSnap){
      // P0-3 + R16 P0-2 + R18 P0-3: Tombstone ONLY exact message IDs captured in click-time `prevEditingSnap`!
      removedIds = prevEditingSnap.branchRemovedIds.slice();
      const delSet = new Set(removedIds);
      removedMsgs = targetChat.messages
        .filter(m => delSet.has(m.id) || (m.parentUserMsgId && delSet.has(m.parentUserMsgId)))
        .map(m => Object.assign({}, m));
      runToken.deletedMsgIds = removedIds.slice();
      runToken.archivedMsgs = removedMsgs.slice();
      draftMessages = targetChat.messages.filter(m => !delSet.has(m.id) && !(m.parentUserMsgId && delSet.has(m.parentUserMsgId)));
      if (editingState && editingState.editSessionId === prevEditingSnap.editSessionId){
        clearEditMode(false);
      }
    } else {
      draftMessages = targetChat.messages.slice();
    }
    if (!targetChat.title) targetChat.title = (text || "Image chat").slice(0, 34);
    const uMsg = { id: makeMsgId(), role: "user", reqId, text, images: origImages.slice(), createdAt: reqStartedAt };
    runToken.createdUserMsgId = uMsg.id;
    runToken.parentUserMsgId = uMsg.id;
    draftMessages.push(uMsg);
    targetChat.messages = draftMessages;
    chatDrafts.delete(targetChatId);
    if (activeChatId === targetChatId){
      promptEl.value = "";
      promptEl.style.height = "auto";
      pendingImages = [];
      renderImageStrip();
    }
    const saveSubmitEntry = {
      submitId: ++syncSubmitSeq,
      origChatId: targetChatId,
      currentChatId: targetChatId,
      capturedLiveDraft: null,
      capturedImageReads: [],
      removedBySync: false,
      migratedToId: "",
      delRes: null
    };
    pendingSyncSubmits.set(saveSubmitEntry.submitId, saveSubmitEntry);
    let saveRes;
    try {
      saveRes = await saveChat(targetChat, {
        candidateMessages: draftMessages,
        ownedIds: [uMsg.id],
        baseIds: targetChat.persistedIds,
        deletedMsgIds: removedIds,
        archivedMsgs: removedMsgs,
        reqId,
        isUserInitiated: true,
        isRegenerate: false,
        hadMirrorAtStart,
        createdUserMsgId: uMsg.id,
        parentUserMsgId: uMsg.id,
        requestStartedAt: reqStartedAt,
        baselineMsgIds
      });
    } finally {
      pendingSyncSubmits.delete(saveSubmitEntry.submitId);
    }
    if (saveRes && saveRes.redirectedChatId){
      targetChatId = saveRes.redirectedChatId;
      runToken.chatId = targetChatId;
    } else if (runToken.chatId){
      targetChatId = runToken.chatId;
    }
    if (!saveRes.ok && saveRes.reason === "deleted"){
      renderSidebar();
      if (activeChatId === targetChatId) renderChat();
      const removedFromId = saveSubmitEntry.currentChatId || origTargetChatId;
      const hasRemReads = Boolean(
        (saveSubmitEntry.capturedImageReads || []).some(r => r && activeImageReads.has(r) && r.chatId === removedFromId) ||
        (inFlightImageReads.get(removedFromId) || 0) > 0
      );
      const midDraft = saveSubmitEntry.capturedLiveDraft || { text: "", images: [] };
      const hasMidDraft = Boolean((midDraft.text && midDraft.text.length) || (midDraft.images && midDraft.images.length) || hasRemReads);
      restoreDeletedDraftSafely(origTargetChatId, origPromptText, origImages, saveRes);
      if (hasMidDraft){
        const parkedId = parkDraftSeparately(midDraft.text, midDraft.images, { forceCreate: hasRemReads });
        if (hasRemReads && parkedId) rehomeActiveImageReads(removedFromId, parkedId, saveSubmitEntry.capturedImageReads);
      }
      return;
    }
    // R15 P0-5 + R16 P0-6 + R17 P0-4 + R19 P0-1 + R21 P0-3: Keep tombstone exclusion (`currentReqExcluded` /
    // `abortedByTombstone`) independent of whether the IDB tx succeeded (`rescued_prior_only`) or hit `quota`!
    const excludedByTombstone = Boolean(
      (saveRes && (saveRes.currentReqExcluded || saveRes.reason === "rescued_prior_only")) ||
      runToken.abortedByTombstone
    );
    if ((!saveRes.ok && saveRes.reason === "pending_rescue_sync") || excludedByTombstone){
      const isPriorRescueOnly = Boolean(saveRes && saveRes.reason === "rescued_prior_only");
      if (!isPriorRescueOnly){
        targetChat.messages = prevMessagesSnap;
        targetChat.title = prevTitleSnap;
        if (!saveRes.ok){
          targetChat.saveFailed = true;
          targetChat.saveErrorMsg = t("storageFull");
        }
      }
      if (!chats.some(x => x.id === targetChatId)){
        restoreDeletedDraftSafely(origTargetChatId, origPromptText, origImages, saveRes);
        refreshLoadBanner();
        renderSidebar();
        return;
      }
      const liveAfterSave = captureLiveDraftForChat(targetChatId);
      const curText = liveAfterSave.text || "";
      const curImgs = liveAfterSave.images || [];
      const hasInFlightAfter = (inFlightImageReads.get(targetChatId) || 0) > 0;
      const composerChanged = Boolean(curText.length > 0 || curImgs.length > 0 || hasInFlightAfter);
      // R18 P1-1: ONLY touch `editingState` when BOTH `activeChatId === targetChatId` AND the live edit session
      // still matches `prevEditingSnap` (NEVER clearing another chat's or a newer edit session's Edit mode!).
      const sameOwnedEdit = Boolean(
        activeChatId === targetChatId && prevEditingSnap && editingState &&
        editingState.chatId === targetChatId && editingState.editSessionId === prevEditingSnap.editSessionId
      );
      if (!composerChanged){
        if (activeChatId === targetChatId){
          const editTargetExists = Boolean(prevEditingSnap && targetChat.messages.some(m => m && m.id === prevEditingSnap.msgId));
          if (prevEditingSnap && !editingState && (!isPriorRescueOnly || editTargetExists)){
            editingState = Object.assign({}, prevEditingSnap, { chatId: targetChatId });
            renderEditBanner();
          }
          promptEl.value = origPromptText;
          promptEl.style.height = "auto";
          promptEl.style.height = Math.min(200, promptEl.scrollHeight) + "px";
          pendingImages = origImages.slice();
          renderImageStrip();
        } else {
          chatDrafts.set(targetChatId, { text: origPromptText, images: origImages.slice() });
        }
      } else {
        if (sameOwnedEdit) clearEditMode(false);
        parkDraftSeparately(origPromptText, origImages);
      }
      refreshLoadBanner();
      renderSidebar();
      if (activeChatId === targetChatId) renderChat();
      return;
    }
    renderSidebar();
    if (activeChatId === targetChatId) renderChat();
    if (ctrl.signal.aborted) return;
    handedOff = true;
    return runAssistantTurn({ targetChatId, targetUserMsgId: uMsg.id, runToken, requestStartedAt: reqStartedAt });
  } finally {
    const finId = (runToken && runToken.chatId) ? runToken.chatId : targetChatId;
    if (!handedOff && activeRuns.get(finId) === runToken){
      activeRuns.delete(finId);
      updateSendBtnForActive();
    }
  }
}
)HTML";

    static constexpr std::string_view kPart5b = R"HTML(sendBtn.onclick = sendOrStop;
promptEl.addEventListener("keydown", e => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing && e.keyCode !== 229){
    e.preventDefault();
    sendOrStop();
  }
});
promptEl.addEventListener("input", () => {
  const ac = activeChat();
  if (ac && promptEl.value) ac._autoBlankOriginId = null;
  promptEl.style.height = "auto";
  promptEl.style.height = Math.min(200, promptEl.scrollHeight) + "px";
});
promptEl.addEventListener("paste", e => {
  const items = (e.clipboardData && e.clipboardData.items) || [];
  const files = [];
  for (const it of items) if (it.type && it.type.startsWith("image/")) files.push(it.getAsFile());
  if (files.length){ addImageFiles(files); e.preventDefault(); }
});
promptEl.addEventListener("dragover", e => { e.preventDefault(); promptEl.classList.add("dragover"); });
promptEl.addEventListener("dragleave", () => promptEl.classList.remove("dragover"));
promptEl.addEventListener("drop", e => {
  e.preventDefault(); promptEl.classList.remove("dragover");
  if (e.dataTransfer && e.dataTransfer.files) addImageFiles(e.dataTransfer.files);
});
$("attachBtn").onclick = () => $("imgFile").click();
$("imgFile").onchange = e => { addImageFiles(e.target.files || []); e.target.value = ""; };
$("maxTok").onchange = () => { $("maxTok").dataset.touched = "1"; };
$("newChatBtn").onclick = async () => {
  chatGen++;
  leaveActiveChatComposer();
  const nc = makeBlankChat();
  chats.unshift(nc); activeChatId = nc.id;
  restoreDraftFor(nc.id);
  lastDeleteErrorMsg = "";
  updateSendBtnForActive();
  await saveChat(nc); refreshLoadBanner(); renderSidebar(); renderChat();
  $("sidebar").classList.remove("open");
};
$("exportMdBtn").onclick = () => {
  const c = activeChat();
  const md = c.messages.map(m => `### ${m.role.toUpperCase()}\n\n${m.reasoning ? "<details><summary>Thinking</summary>\n\n"+m.reasoning+"\n</details>\n\n" : ""}${m.text}\n`).join("\n---\n\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([md], { type: "text/markdown" }));
  a.download = (c.title || "chat").replace(/[^\w.-]+/g, "_") + ".md";
  a.click();
};
$("exportJsonBtn").onclick = () => {
  const c = activeChat();
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(c, null, 2)], { type: "application/json" }));
  a.download = (c.title || "chat").replace(/[^\w.-]+/g, "_") + ".json";
  a.click();
};
$("langBtn").onclick = () => { lang = lang === "ko" ? "en" : "ko"; localStorage.setItem("vxd_lang", lang); applyI18n(); renderSidebar(); };
$("themeBtn").onclick = () => { theme = theme === "dark" ? "light" : "dark"; applyTheme(); };
$("settingsBtn").onclick = () => $("settingsPane").classList.toggle("open");
$("closeSettingsBtn").onclick = () => $("settingsPane").classList.remove("open");
$("menuBtn").onclick = () => $("sidebar").classList.add("open");
$("closeSideBtn").onclick = () => $("sidebar").classList.remove("open");
$("modelSelect").onchange = async () => {
  const id = $("modelSelect").value;
  if (!id || id === loadedModelId) return;
  try {
    await ensureSelectedModelLoaded(id);
  } catch (e) {
    serverBannerMsg = (e && e.message) ? e.message : String(e);
    refreshLoadBanner();
  }
};

initChatSyncChannel();
applyTheme();
applyI18n();
renderSidebar();
migrateLegacyChatsOnce().then(() => syncChatsFromStorage());
pollStatus();
setInterval(pollStatus, 4000);
</script>
</body>
</html>
)HTML";

    std::string out;
    out.reserve(kPart1.size() + kPart2.size() + kPart2e.size() + kPart2i.size() + kPart2l.size() + kPart2j.size() + kPart2m.size() + kPart2g.size() + kPart2n.size() + kPart2c.size() + kPart2d.size() + kPart2h.size() + kPart2h2.size() + kPart2f.size() + kPart2b.size() + kPart2b2.size() + kPart2k.size() + kPart3.size() + kPart4.size() + kPart4b.size() + kPart4c.size() + kPart5.size() + kPart5c.size() + kPart5b.size());
    out.append(kPart1);
    out.append(kPart2);
    out.append(kPart2e);
    out.append(kPart2i);
    out.append(kPart2l);
    out.append(kPart2j);
    out.append(kPart2m);
    out.append(kPart2g);
    out.append(kPart2n);
    out.append(kPart2c);
    out.append(kPart2d);
    out.append(kPart2h);
    out.append(kPart2h2);
    out.append(kPart2f);
    out.append(kPart2b);
    out.append(kPart2b2);
    out.append(kPart2k);
    out.append(kPart3);
    out.append(kPart4);
    out.append(kPart4b);
    out.append(kPart4c);
    out.append(kPart5);
    out.append(kPart5c);
    out.append(kPart5b);
    return out;
  }();
  return html;
}

}  // namespace axd::server
