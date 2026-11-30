import React, { useState, useEffect, useRef, useMemo } from 'react';
import {
  Sparkles, MessageSquare, Search, Image as ImageIcon, Video, Wand2, FileText,
  LayoutGrid, Settings, Plus, Trash2, Copy, Check, Send, Paperclip, RefreshCw,
  Edit3, Sun, Moon, Menu, X, ChevronRight, Download, AlertCircle, Globe,
  Code2, BookOpen, AlignLeft, Languages, Upload, ExternalLink, Shield,
  Server, Cpu, Layers, CheckCircle2, Clock, Loader2, ArrowRight, Smartphone,
  Database, Sliders, FileCode, HelpCircle, ChevronDown, Info, Play
} from 'lucide-react';
import { initializeApp } from 'firebase/app';
import {
  getAuth, signInAnonymously, signInWithCustomToken, onAuthStateChanged
} from 'firebase/auth';
import {
  getFirestore, doc, setDoc, deleteDoc, onSnapshot, collection, addDoc
} from 'firebase/firestore';

// ============================================================================
// FIREBASE INITIALIZATION (SAFE & ENVIRONMENT-AWARE)
// ============================================================================
const appId = typeof __app_id !== 'undefined' ? __app_id : 'nexora-ai-default';
let app = null;
let auth = null;
let db = null;

try {
  if (typeof __firebase_config !== 'undefined' && __firebase_config) {
    const firebaseConfig = JSON.parse(__firebase_config);
    app = initializeApp(firebaseConfig);
    auth = getAuth(app);
    db = getFirestore(app);
  }
} catch (err) {
  console.error('Firebase init warning:', err);
}

// ============================================================================
// GEMINI API HELPERS WITH EXPONENTIAL BACKOFF
// ============================================================================
const GEMINI_TEXT_MODEL = 'gemini-3-flash-preview';
const GEMINI_IMAGE_MODEL = 'gemini-3.1-flash-image';

async function fetchWithBackoff(url, options, maxRetries = 4) {
  let delay = 1000;
  for (let attempt = 0; attempt <= maxRetries; attempt++) {
    try {
      const response = await fetch(url, options);
      if (response.ok) return response;
      if ((response.status === 429 || response.status >= 500) && attempt < maxRetries) {
        await new Promise((res) => setTimeout(res, delay));
        delay *= 2;
        continue;
      }
      const errBody = await response.text().catch(() => '');
      throw new Error(`API Error (${response.status}): ${errBody.slice(0, 220) || response.statusText}`);
    } catch (err) {
      if (attempt === maxRetries) throw err;
      await new Promise((res) => setTimeout(res, delay));
      delay *= 2;
    }
  }
}

async function callGeminiText({
  contents,
  systemInstruction,
  useSearch = false,
  responseSchema = null,
  temperature = 0.7
}) {
  const apiKey = import.meta.env.VITE_GEMINI_API_KEY || "";

  const apiUrl = `https://generativelanguage.googleapis.com/v1beta/models/${GEMINI_TEXT_MODEL}:generateContent?key=${apiKey}`;

  const payload = {
    contents,
    generationConfig: {
      temperature
    }
  };

  if (systemInstruction) {
    payload.systemInstruction = { parts: [{ text: systemInstruction }] };
  }
  if (useSearch) {
    payload.tools = [{ google_search: {} }];
  }
  if (responseSchema) {
    payload.generationConfig.responseMimeType = 'application/json';
    payload.generationConfig.responseSchema = responseSchema;
  }

  const response = await fetchWithBackoff(apiUrl, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload)
  });

  const result = await response.json();
  const candidate = result?.candidates?.[0];
  const text = candidate?.content?.parts?.map((p) => p.text || '').join('') || '';

  if (!text) {
    throw new Error('The AI model returned an empty response. Please try again.');
  }

  // Extract real grounding sources if available (never fabricate)
  const sources = [];
  const seenUrls = new Set();
  const metadata = candidate?.groundingMetadata;

  if (metadata?.groundingAttributions) {
    for (const attr of metadata.groundingAttributions) {
      const uri = attr?.web?.uri;
      const title = attr?.web?.title;
      if (uri && !seenUrls.has(uri)) {
        seenUrls.add(uri);
        sources.push({ uri, title: title || uri });
      }
    }
  }
  if (metadata?.groundingChunks) {
    for (const chunk of metadata.groundingChunks) {
      const uri = chunk?.web?.uri;
      const title = chunk?.web?.title;
      if (uri && !seenUrls.has(uri)) {
        seenUrls.add(uri);
        sources.push({ uri, title: title || uri });
      }
    }
  }

  return { text, sources };
}

async function callGeminiImage({ prompt, aspectRatio = '1:1', referenceImage = null }) {
  const apiKey = '';
  const apiUrl = `https://generativelanguage.googleapis.com/v1beta/models/${GEMINI_IMAGE_MODEL}:generateContent?key=${apiKey}`;

  const parts = [{ text: prompt }];
  if (referenceImage?.base64 && referenceImage?.mimeType) {
    parts.push({
      inlineData: {
        mimeType: referenceImage.mimeType,
        data: referenceImage.base64
      }
    });
  }

  const payload = {
    contents: [{ role: 'user', parts }],
    generationConfig: {
      responseModalities: referenceImage ? ['TEXT', 'IMAGE'] : ['IMAGE'],
      imageConfig: { aspectRatio }
    }
  };

  const response = await fetchWithBackoff(apiUrl, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload)
  });

  const result = await response.json();
  const imgPart = result?.candidates?.[0]?.content?.parts?.find((p) => p.inlineData?.data);

  if (!imgPart) {
    const fallbackText = result?.candidates?.[0]?.content?.parts?.find((p) => p.text)?.text;
    throw new Error(fallbackText || 'No image was returned by the image generation model.');
  }

  const mimeType = imgPart.inlineData.mimeType || 'image/png';
  return `data:${mimeType};base64,${imgPart.inlineData.data}`;
}

// ============================================================================
// UTILITY FUNCTIONS
// ============================================================================
function fileToBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const result = String(reader.result || '');
      const base64 = result.includes(',') ? result.split(',')[1] : result;
      resolve({ base64, dataUrl: result });
    };
    reader.onerror = () => reject(new Error('Failed to read file.'));
    reader.readAsDataURL(file);
  });
}

function fileToText(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ''));
    reader.onerror = () => reject(new Error('Failed to read text file.'));
    reader.readAsText(file);
  });
}

function downloadTextFile(filename, content) {
  const blob = new Blob([content], { type: 'text/markdown;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

function downloadDataUrl(filename, dataUrl) {
  const a = document.createElement('a');
  a.href = dataUrl;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
}

// Compress image dataUrl so it fits safely under Firestore's 1MB document limit
async function compressImageForStorage(dataUrl, maxWidth = 720, quality = 0.72) {
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => {
      const scale = Math.min(1, maxWidth / img.width);
      const canvas = document.createElement('canvas');
      canvas.width = Math.round(img.width * scale);
      canvas.height = Math.round(img.height * scale);
      const ctx = canvas.getContext('2d');
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
      resolve(canvas.toDataURL('image/jpeg', quality));
    };
    img.onerror = () => resolve(null);
    img.src = dataUrl;
  });
}

// ============================================================================
// BRAND LOGO COMPONENT
// ============================================================================
const NexoraLogo = ({ size = 32 }) => (
  <svg width={size} height={size} viewBox="0 0 40 40" fill="none" xmlns="http://www.w3.org/2000/svg" className="shrink-0">
    <defs>
      <linearGradient id="nexoraGrad" x1="0" y1="0" x2="40" y2="40" gradientUnits="userSpaceOnUse">
        <stop offset="0%" stopColor="#6366F1" />
        <stop offset="50%" stopColor="#8B5CF6" />
        <stop offset="100%" stopColor="#06B6D4" />
      </linearGradient>
    </defs>
    <rect width="40" height="40" rx="11" fill="url(#nexoraGrad)" />
    <path
      d="M12 28V12L28 28V12"
      stroke="white"
      strokeWidth="3.2"
      strokeLinecap="round"
      strokeLinejoin="round"
    />
    <circle cx="28" cy="12" r="2.6" fill="#22D3EE" />
    <circle cx="12" cy="28" r="2.6" fill="#E0E7FF" />
  </svg>
);

// ============================================================================
// RICH MARKDOWN RENDERER WITH CODE BLOCK COPY BUTTONS
// ============================================================================
const CodeBlock = ({ language, code, isDark }) => {
  const [copied, setCopied] = useState(false);

  const handleCopy = () => {
    navigator.clipboard.writeText(code);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  return (
    <div className={`my-3 rounded-xl overflow-hidden border ${isDark ? 'border-white/10 bg-[#07090E]' : 'border-slate-200 bg-slate-900'}`}>
      <div className="flex items-center justify-between px-3.5 py-2 bg-white/5 border-b border-white/10 text-xs text-slate-300">
        <span className="font-mono uppercase tracking-wider text-cyan-400">{language || 'code'}</span>
        <button
          onClick={handleCopy}
          className="flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-white/10 hover:bg-white/20 text-slate-200 transition-colors"
        >
          {copied ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
          <span>{copied ? 'Copied' : 'Copy'}</span>
        </button>
      </div>
      <pre className="p-3.5 overflow-x-auto text-xs sm:text-sm font-mono text-slate-100 leading-relaxed">
        <code>{code}</code>
      </pre>
    </div>
  );
};

function renderInlineMarkdown(text, isDark) {
  // Split by inline code, bold, italic, links
  const parts = [];
  let remaining = text;
  let key = 0;

  const regex = /(`[^`]+`|\*\*[^*]+\*\*|\*[^*]+\*|\[([^\]]+)\]\((https?:\/\/[^\s)]+)\))/;

  while (remaining.length > 0) {
    const match = remaining.match(regex);
    if (!match) {
      parts.push(<span key={key++}>{remaining}</span>);
      break;
    }
    if (match.index > 0) {
      parts.push(<span key={key++}>{remaining.slice(0, match.index)}</span>);
    }
    const token = match[0];
    if (token.startsWith('`')) {
      parts.push(
        <code
          key={key++}
          className={`px-1.5 py-0.5 rounded text-xs font-mono ${
            isDark ? 'bg-indigo-500/20 text-cyan-300' : 'bg-indigo-50 text-indigo-700'
          }`}
        >
          {token.slice(1, -1)}
        </code>
      );
    } else if (token.startsWith('**')) {
      parts.push(<strong key={key++} className="font-semibold">{token.slice(2, -2)}</strong>);
    } else if (token.startsWith('*')) {
      parts.push(<em key={key++} className="italic">{token.slice(1, -1)}</em>);
    } else if (token.startsWith('[')) {
      parts.push(
        <a
          key={key++}
          href={match[3]}
          target="_blank"
          rel="noopener noreferrer"
          className="text-indigo-400 hover:text-cyan-400 underline underline-offset-2 inline-flex items-center gap-0.5"
        >
          {match[2]}
          <ExternalLink className="w-3 h-3 inline" />
        </a>
      );
    }
    remaining = remaining.slice(match.index + token.length);
  }
  return parts;
}

const MarkdownRenderer = ({ content, isDark }) => {
  if (!content) return null;

  // Split out fenced code blocks first
  const segments = [];
  const codeBlockRegex = /```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g;
  let lastIndex = 0;
  let match;

  while ((match = codeBlockRegex.exec(content)) !== null) {
    if (match.index > lastIndex) {
      segments.push({ type: 'text', value: content.slice(lastIndex, match.index) });
    }
    segments.push({ type: 'code', language: match[1], value: match[2].replace(/\n$/, '') });
    lastIndex = codeBlockRegex.lastIndex;
  }
  if (lastIndex < content.length) {
    segments.push({ type: 'text', value: content.slice(lastIndex) });
  }

  const renderTextBlock = (text, blockKey) => {
    const lines = text.split('\n');
    const elements = [];
    let i = 0;

    while (i < lines.length) {
      const line = lines[i];

      // Table detection
      if (line.trim().startsWith('|') && i + 1 < lines.length && lines[i + 1].trim().includes('---')) {
        const headers = line.split('|').filter((c) => c.trim() !== '').map((c) => c.trim());
        i += 2;
        const rows = [];
        while (i < lines.length && lines[i].trim().startsWith('|')) {
          rows.push(lines[i].split('|').filter((c) => c.trim() !== '').map((c) => c.trim()));
          i++;
        }
        elements.push(
          <div key={`tbl-${blockKey}-${i}`} className="my-3 overflow-x-auto rounded-xl border border-white/10">
            <table className="w-full text-xs sm:text-sm text-left">
              <thead className={isDark ? 'bg-white/5 text-slate-200' : 'bg-slate-100 text-slate-800'}>
                <tr>
                  {headers.map((h, idx) => (
                    <th key={idx} className="px-3 py-2 font-semibold border-b border-white/10">
                      {renderInlineMarkdown(h, isDark)}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {rows.map((r, rIdx) => (
                  <tr key={rIdx} className={isDark ? 'border-b border-white/5' : 'border-b border-slate-100'}>
                    {r.map((cell, cIdx) => (
                      <td key={cIdx} className="px-3 py-2">
                        {renderInlineMarkdown(cell, isDark)}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        );
        continue;
      }

      if (line.startsWith('### ')) {
        elements.push(
          <h3 key={`h3-${blockKey}-${i}`} className="text-base font-bold mt-4 mb-1.5 tracking-tight">
            {renderInlineMarkdown(line.slice(4), isDark)}
          </h3>
        );
      } else if (line.startsWith('## ')) {
        elements.push(
          <h2 key={`h2-${blockKey}-${i}`} className="text-lg font-bold mt-5 mb-2 tracking-tight">
            {renderInlineMarkdown(line.slice(3), isDark)}
          </h2>
        );
      } else if (line.startsWith('# ')) {
        elements.push(
          <h1 key={`h1-${blockKey}-${i}`} className="text-xl font-bold mt-5 mb-2 tracking-tight">
            {renderInlineMarkdown(line.slice(2), isDark)}
          </h1>
        );
      } else if (/^[-*•]\s+/.test(line.trim())) {
        const listItems = [];
        while (i < lines.length && /^[-*•]\s+/.test(lines[i].trim())) {
          listItems.push(lines[i].trim().replace(/^[-*•]\s+/, ''));
          i++;
        }
        elements.push(
          <ul key={`ul-${blockKey}-${i}`} className="list-disc pl-5 my-2 space-y-1">
            {listItems.map((item, idx) => (
              <li key={idx} className="leading-relaxed">{renderInlineMarkdown(item, isDark)}</li>
            ))}
          </ul>
        );
        continue;
      } else if (/^\d+\.\s+/.test(line.trim())) {
        const listItems = [];
        while (i < lines.length && /^\d+\.\s+/.test(lines[i].trim())) {
          listItems.push(lines[i].trim().replace(/^\d+\.\s+/, ''));
          i++;
        }
        elements.push(
          <ol key={`ol-${blockKey}-${i}`} className="list-decimal pl-5 my-2 space-y-1">
            {listItems.map((item, idx) => (
              <li key={idx} className="leading-relaxed">{renderInlineMarkdown(item, isDark)}</li>
            ))}
          </ol>
        );
        continue;
      } else if (line.trim() === '---') {
        elements.push(<hr key={`hr-${blockKey}-${i}`} className="my-4 border-white/10" />);
      } else if (line.trim() !== '') {
        elements.push(
          <p key={`p-${blockKey}-${i}`} className="my-1.5 leading-relaxed">
            {renderInlineMarkdown(line, isDark)}
          </p>
        );
      }
      i++;
    }
    return elements;
  };

  return (
    <div className="text-sm sm:text-[15px] break-words">
      {segments.map((seg, idx) =>
        seg.type === 'code' ? (
          <CodeBlock key={idx} language={seg.language} code={seg.value} isDark={isDark} />
        ) : (
          <div key={idx}>{renderTextBlock(seg.value, idx)}</div>
        )
      )}
    </div>
  );
};

// ============================================================================
// MAIN APPLICATION COMPONENT
// ============================================================================
export default function App() {
  // Splash screen
  const [showSplash, setShowSplash] = useState(true);

  // Firebase user state
  const [user, setUser] = useState(null);
  const [authReady, setAuthReady] = useState(false);

  // Navigation & UI state
  const [activeTab, setActiveTab] = useState('chat');
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [installModalOpen, setInstallModalOpen] = useState(false);
  const [confirmModal, setConfirmModal] = useState(null);
  const [toast, setToast] = useState(null);

  // Settings (persisted in Firestore)
  const [settings, setSettings] = useState({
    theme: 'dark',
    language: 'auto',
    backendUrl: ''
  });

  // Usage stats (persisted in Firestore)
  const [usage, setUsage] = useState({
    totalRequests: 0,
    chatMessages: 0,
    imagesGenerated: 0,
    researchReports: 0,
    toolsUsed: 0
  });

  // Conversations (persisted in Firestore)
  const [conversations, setConversations] = useState([]);
  const [activeConvId, setActiveConvId] = useState(null);
  const [historySearch, setHistorySearch] = useState('');

  // Saved Image Gallery (persisted in Firestore)
  const [savedGallery, setSavedGallery] = useState([]);

  // Cross-module prefill state (e.g., Prompt Studio -> Image/Video Generator)
  const [sharedImagePrompt, setSharedImagePrompt] = useState('');
  const [sharedVideoPrompt, setSharedVideoPrompt] = useState('');

  const isDark = settings.theme === 'dark';

  const showToast = (message, type = 'info') => {
    setToast({ message, type, id: Date.now() });
    setTimeout(() => setToast((prev) => (prev?.message === message ? null : prev)), 3200);
  };

  // Splash timer
  useEffect(() => {
    const t = setTimeout(() => setShowSplash(false), 900);
    return () => clearTimeout(t);
  }, []);

  // ==========================================================================
  // FIREBASE AUTH (RULE 3: AUTH FIRST)
  // ==========================================================================
  useEffect(() => {
    if (!auth) {
      setAuthReady(true);
      return;
    }

    const initAuth = async () => {
      try {
        if (typeof __initial_auth_token !== 'undefined' && __initial_auth_token) {
          await signInWithCustomToken(auth, __initial_auth_token);
        } else {
          await signInAnonymously(auth);
        }
      } catch (err) {
        console.error('Auth error:', err);
      } finally {
        setAuthReady(true);
      }
    };

    initAuth();
    const unsubscribe = onAuthStateChanged(auth, (u) => {
      setUser(u);
      setAuthReady(true);
    });

    return () => unsubscribe();
  }, []);

  // ==========================================================================
  // FIRESTORE LISTENERS (RULE 1 & RULE 2: STRICT PATHS, NO COMPLEX QUERIES)
  // ==========================================================================
  useEffect(() => {
    if (!user || !db) return;

    // 1. Settings listener
    const settingsRef = doc(db, 'artifacts', appId, 'users', user.uid, 'profile', 'settings');
    const unsubSettings = onSnapshot(
      settingsRef,
      (snap) => {
        if (snap.exists()) {
          setSettings((prev) => ({ ...prev, ...snap.data() }));
        }
      },
      (err) => console.error('Settings sync error:', err)
    );

    // 2. Usage listener
    const usageRef = doc(db, 'artifacts', appId, 'users', user.uid, 'profile', 'usage');
    const unsubUsage = onSnapshot(
      usageRef,
      (snap) => {
        if (snap.exists()) {
          setUsage((prev) => ({ ...prev, ...snap.data() }));
        }
      },
      (err) => console.error('Usage sync error:', err)
    );

    // 3. Conversations listener (sorted in JS memory)
    const convsRef = collection(db, 'artifacts', appId, 'users', user.uid, 'conversations');
    const unsubConvs = onSnapshot(
      convsRef,
      (snap) => {
        const list = snap.docs.map((d) => ({ id: d.id, ...d.data() }));
        list.sort((a, b) => (b.updatedAt || 0) - (a.updatedAt || 0));
        setConversations(list);
      },
      (err) => console.error('Conversations sync error:', err)
    );

    // 4. Gallery listener (sorted in JS memory)
    const galleryRef = collection(db, 'artifacts', appId, 'users', user.uid, 'gallery');
    const unsubGallery = onSnapshot(
      galleryRef,
      (snap) => {
        const list = snap.docs.map((d) => ({ id: d.id, ...d.data() }));
        list.sort((a, b) => (b.createdAt || 0) - (a.createdAt || 0));
        setSavedGallery(list);
      },
      (err) => console.error('Gallery sync error:', err)
    );

    return () => {
      unsubSettings();
      unsubUsage();
      unsubConvs();
      unsubGallery();
    };
  }, [user]);

  // Persist settings helper
  const updateSettings = async (patch) => {
    const next = { ...settings, ...patch };
    setSettings(next);
    if (user && db) {
      try {
        await setDoc(doc(db, 'artifacts', appId, 'users', user.uid, 'profile', 'settings'), next, { merge: true });
      } catch (err) {
        console.error('Failed to save settings:', err);
      }
    }
  };

  // Increment usage helper
  const trackUsage = async (field) => {
    const next = {
      ...usage,
      totalRequests: (usage.totalRequests || 0) + 1,
      [field]: (usage[field] || 0) + 1
    };
    setUsage(next);
    if (user && db) {
      try {
        await setDoc(doc(db, 'artifacts', appId, 'users', user.uid, 'profile', 'usage'), next, { merge: true });
      } catch (err) {
        console.error('Failed to update usage:', err);
      }
    }
  };

  // Save conversation helper
  const saveConversation = async (conv) => {
    // Strip heavy base64 payloads from stored history to stay safely under 1MB Firestore doc limit
    const sanitizedMessages = (conv.messages || []).map((m) => ({
      ...m,
      attachment: m.attachment
        ? { name: m.attachment.name, type: m.attachment.type, size: m.attachment.size }
        : null
    }));

    const payload = {
      ...conv,
      messages: sanitizedMessages,
      updatedAt: Date.now()
    };

    setConversations((prev) => {
      const exists = prev.some((c) => c.id === payload.id);
      const updated = exists ? prev.map((c) => (c.id === payload.id ? payload : c)) : [payload, ...prev];
      return updated.sort((a, b) => (b.updatedAt || 0) - (a.updatedAt || 0));
    });

    if (user && db) {
      try {
        await setDoc(doc(db, 'artifacts', appId, 'users', user.uid, 'conversations', payload.id), payload);
      } catch (err) {
        console.error('Save conversation error:', err);
      }
    }
  };

  const deleteConversation = async (convId) => {
    setConversations((prev) => prev.filter((c) => c.id !== convId));
    if (activeConvId === convId) setActiveConvId(null);
    if (user && db) {
      try {
        await deleteDoc(doc(db, 'artifacts', appId, 'users', user.uid, 'conversations', convId));
      } catch (err) {
        console.error('Delete conversation error:', err);
      }
    }
    showToast('Conversation deleted');
  };

  const clearAllConversations = async () => {
    const ids = conversations.map((c) => c.id);
    setConversations([]);
    setActiveConvId(null);
    if (user && db) {
      for (const id of ids) {
        try {
          await deleteDoc(doc(db, 'artifacts', appId, 'users', user.uid, 'conversations', id));
        } catch (err) {
          console.error(err);
        }
      }
    }
    showToast('All conversations cleared');
  };

  const saveImageToGallery = async (item) => {
    const compressedUrl = await compressImageForStorage(item.imageUrl);
    const entry = {
      prompt: item.prompt,
      style: item.style,
      aspectRatio: item.aspectRatio,
      imageUrl: compressedUrl || item.imageUrl,
      createdAt: Date.now()
    };

    if (user && db) {
      try {
        await addDoc(collection(db, 'artifacts', appId, 'users', user.uid, 'gallery'), entry);
        showToast('Image saved to gallery', 'success');
      } catch (err) {
        console.error('Gallery save error:', err);
        setSavedGallery((prev) => [{ id: `local-${Date.now()}`, ...entry }, ...prev]);
        showToast('Saved to session gallery', 'info');
      }
    } else {
      setSavedGallery((prev) => [{ id: `local-${Date.now()}`, ...entry }, ...prev]);
      showToast('Image saved to gallery', 'success');
    }
  };

  const deleteGalleryImage = async (id) => {
    setSavedGallery((prev) => prev.filter((g) => g.id !== id));
    if (user && db && !String(id).startsWith('local-')) {
      try {
        await deleteDoc(doc(db, 'artifacts', appId, 'users', user.uid, 'gallery', id));
      } catch (err) {
        console.error(err);
      }
    }
    showToast('Image removed from gallery');
  };

  const startNewChat = () => {
    setActiveConvId(null);
    setActiveTab('chat');
    setSidebarOpen(false);
  };

  const filteredConversations = useMemo(() => {
    if (!historySearch.trim()) return conversations;
    const q = historySearch.toLowerCase();
    return conversations.filter((c) => (c.title || '').toLowerCase().includes(q));
  }, [conversations, historySearch]);

  const activeConversation = useMemo(
    () => conversations.find((c) => c.id === activeConvId) || null,
    [conversations, activeConvId]
  );

  const navItems = [
    { id: 'chat', label: 'AI Chat', icon: MessageSquare, badge: 'Gemini' },
    { id: 'research', label: 'Deep Research', icon: Search, badge: '5-Stage' },
    { id: 'image', label: 'Image Generator', icon: ImageIcon, badge: 'HD' },
    { id: 'video', label: 'Video Generator', icon: Video, badge: 'Studio' },
    { id: 'prompt', label: 'Prompt Studio', icon: Wand2 },
    { id: 'documents', label: 'File & PDF Assistant', icon: FileText },
    { id: 'tools', label: 'AI Tools Hub', icon: LayoutGrid, badge: '10' }
  ];

  // Splash Screen
  if (showSplash) {
    return (
      <div className="fixed inset-0 z-50 flex flex-col items-center justify-center bg-[#090B10] text-white">
        <div className="relative flex items-center justify-center mb-5">
          <div className="absolute inset-0 rounded-2xl bg-indigo-500/30 blur-2xl animate-pulse" />
          <NexoraLogo size={64} />
        </div>
        <h1 className="text-2xl font-bold tracking-widest bg-gradient-to-r from-indigo-400 via-purple-300 to-cyan-400 bg-clip-text text-transparent">
          NEXORA AI
        </h1>
        <p className="text-xs text-slate-400 mt-2 tracking-wide">Initializing Intelligent Workspace...</p>
      </div>
    );
  }

  return (
    <div
      className={`min-h-screen flex transition-colors duration-200 ${
        isDark ? 'bg-[#090B10] text-slate-100' : 'bg-slate-50 text-slate-900'
      }`}
    >
      {/* Mobile Sidebar Backdrop */}
      {sidebarOpen && (
        <div
          className="fixed inset-0 z-30 bg-black/60 backdrop-blur-sm lg:hidden"
          onClick={() => setSidebarOpen(false)}
        />
      )}

      {/* ==================================================================== */}
      {/* SIDEBAR NAVIGATION */}
      {/* ==================================================================== */}
      <aside
        className={`fixed lg:static inset-y-0 left-0 z-40 w-72 flex flex-col border-r transition-transform duration-300 ease-out ${
          sidebarOpen ? 'translate-x-0' : '-translate-x-full lg:translate-x-0'
        } ${isDark ? 'bg-[#0D1018] border-white/10' : 'bg-white border-slate-200'}`}
      >
        {/* Brand Header */}
        <div className="flex items-center justify-between px-4 py-4 border-b border-white/10">
          <div className="flex items-center gap-2.5">
            <NexoraLogo size={34} />
            <div>
              <div className="font-bold text-base tracking-wide flex items-center gap-1.5">
                NEXORA <span className="text-cyan-400">AI</span>
              </div>
              <div className="text-[10px] uppercase tracking-widest text-slate-400">Intelligent Suite</div>
            </div>
          </div>
          <button
            onClick={() => setSidebarOpen(false)}
            className="lg:hidden p-1.5 rounded-lg hover:bg-white/10"
            aria-label="Close menu"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* New Chat Button */}
        <div className="p-3">
          <button
            onClick={startNewChat}
            className="w-full flex items-center justify-center gap-2 py-2.5 px-4 rounded-xl font-medium text-sm text-white bg-gradient-to-r from-indigo-600 via-violet-600 to-cyan-600 hover:opacity-95 shadow-lg shadow-indigo-500/20 transition-all active:scale-[0.98]"
          >
            <Plus className="w-4 h-4" />
            <span>New Chat</span>
          </button>
        </div>

        {/* Module Navigation */}
        <nav className="px-3 space-y-1">
          <div className="px-2 pt-1 pb-1 text-[10px] font-semibold uppercase tracking-wider text-slate-400">
            Workspace Modules
          </div>
          {navItems.map((item) => {
            const Icon = item.icon;
            const active =
              activeTab === item.id ||
              (item.id === 'tools' && ['coding', 'story', 'summarizer', 'translator'].includes(activeTab));
            return (
              <button
                key={item.id}
                onClick={() => {
                  setActiveTab(item.id);
                  setSidebarOpen(false);
                }}
                className={`w-full flex items-center justify-between px-3 py-2.5 rounded-xl text-sm font-medium transition-all ${
                  active
                    ? isDark
                      ? 'bg-indigo-500/15 text-indigo-300 border border-indigo-500/30'
                      : 'bg-indigo-50 text-indigo-700 border border-indigo-200'
                    : isDark
                    ? 'text-slate-300 hover:bg-white/5'
                    : 'text-slate-600 hover:bg-slate-100'
                }`}
              >
                <span className="flex items-center gap-2.5">
                  <Icon className={`w-4 h-4 ${active ? 'text-cyan-400' : ''}`} />
                  {item.label}
                </span>
                {item.badge && (
                  <span
                    className={`text-[10px] px-1.5 py-0.5 rounded-md font-semibold ${
                      isDark ? 'bg-white/10 text-slate-300' : 'bg-slate-200/80 text-slate-600'
                    }`}
                  >
                    {item.badge}
                  </span>
                )}
              </button>
            );
          })}
        </nav>

        {/* Conversation History */}
        <div className="flex-1 flex flex-col min-h-0 mt-4 px-3">
          <div className="flex items-center justify-between px-2 mb-2">
            <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
              Recent Chats ({conversations.length})
            </span>
          </div>
          <div className="relative mb-2">
            <Search className="w-3.5 h-3.5 absolute left-3 top-1/2 -translate-y-1/2 text-slate-400" />
            <input
              type="text"
              value={historySearch}
              onChange={(e) => setHistorySearch(e.target.value)}
              placeholder="Search history..."
              className={`w-full pl-8 pr-3 py-1.5 rounded-lg text-xs outline-none border ${
                isDark
                  ? 'bg-white/5 border-white/10 text-slate-200 placeholder:text-slate-500 focus:border-indigo-500/50'
                  : 'bg-slate-100 border-slate-200 text-slate-800 placeholder:text-slate-400 focus:border-indigo-400'
              }`}
            />
          </div>
          <div className="flex-1 overflow-y-auto space-y-1 pr-1">
            {filteredConversations.length === 0 ? (
              <div className="text-xs text-slate-500 text-center py-6 px-2">
                No conversations yet. Start a new chat above.
              </div>
            ) : (
              filteredConversations.map((conv) => (
                <div
                  key={conv.id}
                  onClick={() => {
                    setActiveConvId(conv.id);
                    setActiveTab('chat');
                    setSidebarOpen(false);
                  }}
                  className={`group flex items-center justify-between px-2.5 py-2 rounded-lg text-xs cursor-pointer transition-colors ${
                    activeConvId === conv.id && activeTab === 'chat'
                      ? isDark
                        ? 'bg-white/10 text-white'
                        : 'bg-indigo-50 text-indigo-700'
                      : isDark
                      ? 'text-slate-400 hover:bg-white/5 hover:text-slate-200'
                      : 'text-slate-600 hover:bg-slate-100'
                  }`}
                >
                  <span className="truncate flex-1 pr-2">{conv.title || 'Untitled Chat'}</span>
                  <button
                    onClick={(e) => {
                      e.stopPropagation();
                      setConfirmModal({
                        title: 'Delete Conversation?',
                        message: 'This will permanently remove this chat from your history.',
                        onConfirm: () => deleteConversation(conv.id)
                      });
                    }}
                    className="opacity-0 group-hover:opacity-100 p-1 rounded hover:bg-rose-500/20 hover:text-rose-400 transition-opacity"
                    aria-label="Delete conversation"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </div>
              ))
            )}
          </div>
        </div>

        {/* Sidebar Footer */}
        <div className={`p-3 border-t space-y-1.5 ${isDark ? 'border-white/10' : 'border-slate-200'}`}>
          <button
            onClick={() => setInstallModalOpen(true)}
            className={`w-full flex items-center justify-between px-3 py-2 rounded-xl text-xs font-medium transition-colors ${
              isDark
                ? 'bg-cyan-500/10 text-cyan-300 border border-cyan-500/20 hover:bg-cyan-500/20'
                : 'bg-cyan-50 text-cyan-700 border border-cyan-200 hover:bg-cyan-100'
            }`}
          >
            <span className="flex items-center gap-2">
              <Smartphone className="w-4 h-4" />
              Android APK & Install Guide
            </span>
            <ChevronRight className="w-3.5 h-3.5" />
          </button>

          <div className="flex items-center gap-1.5">
            <button
              onClick={() => {
                setActiveTab('settings');
                setSidebarOpen(false);
              }}
              className={`flex-1 flex items-center gap-2 px-3 py-2 rounded-xl text-xs font-medium transition-colors ${
                activeTab === 'settings'
                  ? 'bg-indigo-500/20 text-indigo-300'
                  : isDark
                  ? 'hover:bg-white/5 text-slate-300'
                  : 'hover:bg-slate-100 text-slate-700'
              }`}
            >
              <Settings className="w-4 h-4" />
              <span>Settings & Profile</span>
            </button>
            <button
              onClick={() => updateSettings({ theme: isDark ? 'light' : 'dark' })}
              className={`p-2 rounded-xl border transition-colors ${
                isDark
                  ? 'border-white/10 hover:bg-white/10 text-amber-300'
                  : 'border-slate-200 hover:bg-slate-100 text-indigo-600'
              }`}
              title="Toggle Theme"
            >
              {isDark ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
            </button>
          </div>
        </div>
      </aside>

      {/* ==================================================================== */}
      {/* MAIN CONTENT AREA */}
      {/* ==================================================================== */}
      <div className="flex-1 flex flex-col min-w-0 h-screen overflow-hidden">
        {/* Top Mobile/Desktop Header */}
        <header
          className={`flex items-center justify-between px-4 py-3 border-b shrink-0 ${
            isDark ? 'bg-[#0D1018]/90 border-white/10' : 'bg-white/90 border-slate-200'
          } backdrop-blur-md`}
        >
          <div className="flex items-center gap-3">
            <button
              onClick={() => setSidebarOpen(true)}
              className="lg:hidden p-2 rounded-lg hover:bg-white/10"
              aria-label="Open menu"
            >
              <Menu className="w-5 h-5" />
            </button>
            <div>
              <h2 className="font-semibold text-sm sm:text-base capitalize flex items-center gap-2">
                {activeTab === 'chat' && 'AI Chat Assistant'}
                {activeTab === 'research' && 'Deep Research Engine'}
                {activeTab === 'image' && 'AI Image Generator'}
                {activeTab === 'video' && 'AI Video Generator Studio'}
                {activeTab === 'prompt' && 'AI Prompt Studio'}
                {activeTab === 'documents' && 'File & PDF Assistant'}
                {activeTab === 'tools' && 'AI Tools Hub'}
                {activeTab === 'coding' && 'Coding Assistant'}
                {activeTab === 'story' && 'Story Writer'}
                {activeTab === 'summarizer' && 'Smart Summarizer'}
                {activeTab === 'translator' && 'Neural Translator'}
                {activeTab === 'settings' && 'Settings & Profile'}
              </h2>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <div
              className={`hidden sm:flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs border ${
                isDark ? 'bg-white/5 border-white/10 text-slate-300' : 'bg-slate-100 border-slate-200 text-slate-600'
              }`}
            >
              <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse" />
              <span>Gemini Connected</span>
            </div>
            <button
              onClick={() => setActiveTab('tools')}
              className={`px-3 py-1.5 rounded-lg text-xs font-medium border transition-colors ${
                isDark
                  ? 'border-white/10 hover:bg-white/10 text-slate-200'
                  : 'border-slate-200 hover:bg-slate-100 text-slate-700'
              }`}
            >
              Tools Hub
            </button>
          </div>
        </header>

        {/* Active Module Workspace */}
        <main className="flex-1 overflow-y-auto">
          {activeTab === 'chat' && (
            <ChatModule
              isDark={isDark}
              settings={settings}
              conversation={activeConversation}
              onSaveConversation={saveConversation}
              onSelectConversation={setActiveConvId}
              trackUsage={() => trackUsage('chatMessages')}
              showToast={showToast}
            />
          )}

          {activeTab === 'research' && (
            <DeepResearchModule
              isDark={isDark}
              settings={settings}
              onOpenSettings={() => setActiveTab('settings')}
              trackUsage={() => trackUsage('researchReports')}
              showToast={showToast}
            />
          )}

          {activeTab === 'image' && (
            <ImageGeneratorModule
              isDark={isDark}
              initialPrompt={sharedImagePrompt}
              onConsumeInitialPrompt={() => setSharedImagePrompt('')}
              savedGallery={savedGallery}
              onSaveToGallery={saveImageToGallery}
              onDeleteFromGallery={deleteGalleryImage}
              trackUsage={() => trackUsage('imagesGenerated')}
              showToast={showToast}
            />
          )}

          {activeTab === 'video' && (
            <VideoGeneratorModule
              isDark={isDark}
              settings={settings}
              initialPrompt={sharedVideoPrompt}
              onConsumeInitialPrompt={() => setSharedVideoPrompt('')}
              onUpdateBackendUrl={(url) => updateSettings({ backendUrl: url })}
              trackUsage={() => trackUsage('toolsUsed')}
              showToast={showToast}
            />
          )}

          {activeTab === 'prompt' && (
            <PromptStudioModule
              isDark={isDark}
              onSendToImage={(p) => {
                setSharedImagePrompt(p);
                setActiveTab('image');
              }}
              onSendToVideo={(p) => {
                setSharedVideoPrompt(p);
                setActiveTab('video');
              }}
              trackUsage={() => trackUsage('toolsUsed')}
              showToast={showToast}
            />
          )}

          {activeTab === 'documents' && (
            <DocumentAnalysisModule
              isDark={isDark}
              trackUsage={() => trackUsage('toolsUsed')}
              showToast={showToast}
            />
          )}

          {activeTab === 'tools' && (
            <ToolsHubModule isDark={isDark} onSelectTool={(id) => setActiveTab(id)} />
          )}

          {activeTab === 'coding' && (
            <CodingAssistantModule
              isDark={isDark}
              onBack={() => setActiveTab('tools')}
              trackUsage={() => trackUsage('toolsUsed')}
              showToast={showToast}
            />
          )}

          {activeTab === 'story' && (
            <StoryWriterModule
              isDark={isDark}
              onBack={() => setActiveTab('tools')}
              trackUsage={() => trackUsage('toolsUsed')}
              showToast={showToast}
            />
          )}

          {activeTab === 'summarizer' && (
            <SummarizerModule
              isDark={isDark}
              onBack={() => setActiveTab('tools')}
              trackUsage={() => trackUsage('toolsUsed')}
              showToast={showToast}
            />
          )}

          {activeTab === 'translator' && (
            <TranslatorModule
              isDark={isDark}
              onBack={() => setActiveTab('tools')}
              trackUsage={() => trackUsage('toolsUsed')}
              showToast={showToast}
            />
          )}

          {activeTab === 'settings' && (
            <SettingsModule
              isDark={isDark}
              settings={settings}
              usage={usage}
              user={user}
              onUpdateSettings={updateSettings}
              onClearHistory={() =>
                setConfirmModal({
                  title: 'Clear All Chat History?',
                  message: 'This will permanently delete all saved conversations from your account.',
                  onConfirm: clearAllConversations
                })
              }
              onOpenInstallGuide={() => setInstallModalOpen(true)}
              showToast={showToast}
            />
          )}
        </main>
      </div>

      {/* ==================================================================== */}
      {/* CUSTOM CONFIRMATION MODAL (NO window.confirm) */}
      {/* ==================================================================== */}
      {confirmModal && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 backdrop-blur-sm p-4">
          <div
            className={`w-full max-w-md rounded-2xl p-6 border shadow-2xl ${
              isDark ? 'bg-[#121622] border-white/10' : 'bg-white border-slate-200'
            }`}
          >
            <h3 className="text-lg font-bold mb-2">{confirmModal.title}</h3>
            <p className="text-sm text-slate-400 mb-6">{confirmModal.message}</p>
            <div className="flex justify-end gap-3">
              <button
                onClick={() => setConfirmModal(null)}
                className={`px-4 py-2 rounded-xl text-sm font-medium ${
                  isDark ? 'bg-white/10 hover:bg-white/15' : 'bg-slate-100 hover:bg-slate-200'
                }`}
              >
                Cancel
              </button>
              <button
                onClick={() => {
                  confirmModal.onConfirm();
                  setConfirmModal(null);
                }}
                className="px-4 py-2 rounded-xl text-sm font-medium bg-rose-600 hover:bg-rose-500 text-white"
              >
                Confirm
              </button>
            </div>
          </div>
        </div>
      )}

      {/* ==================================================================== */}
      {/* ANDROID APK / PWA & BACKEND ARCHITECTURE MODAL */}
      {/* ==================================================================== */}
      {installModalOpen && (
        <InstallAndBackendModal isDark={isDark} onClose={() => setInstallModalOpen(false)} showToast={showToast} />
      )}

      {/* ==================================================================== */}
      {/* TOAST NOTIFICATION */}
      {/* ==================================================================== */}
      {toast && (
        <div className="fixed bottom-5 right-5 z-50 animate-fade-in">
          <div
            className={`flex items-center gap-2.5 px-4 py-3 rounded-xl shadow-xl border text-sm font-medium ${
              toast.type === 'error'
                ? 'bg-rose-950/95 border-rose-500/40 text-rose-100'
                : toast.type === 'success'
                ? 'bg-emerald-950/95 border-emerald-500/40 text-emerald-100'
                : 'bg-[#151A28]/95 border-indigo-500/40 text-slate-100'
            }`}
          >
            {toast.type === 'error' ? (
              <AlertCircle className="w-4 h-4 text-rose-400" />
            ) : (
              <CheckCircle2 className="w-4 h-4 text-cyan-400" />
            )}
            <span>{toast.message}</span>
          </div>
        </div>
      )}
    </div>
  );
}

// ============================================================================
// MODULE 1: AI CHAT ASSISTANT
// ============================================================================
function ChatModule({
  isDark,
  settings,
  conversation,
  onSaveConversation,
  onSelectConversation,
  trackUsage,
  showToast
}) {
  const [input, setInput] = useState('');
  const [attachment, setAttachment] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [editingIndex, setEditingIndex] = useState(null);
  const [editValue, setEditValue] = useState('');
  const [localMessages, setLocalMessages] = useState([]);
  const fileInputRef = useRef(null);
  const bottomRef = useRef(null);

  useEffect(() => {
    setLocalMessages(conversation?.messages || []);
    setError(null);
  }, [conversation?.id]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [localMessages, loading]);

  const handleFileChange = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      if (file.type.startsWith('image/') || file.type === 'application/pdf') {
        const { base64, dataUrl } = await fileToBase64(file);
        setAttachment({
          name: file.name,
          type: file.type,
          size: file.size,
          base64,
          previewUrl: file.type.startsWith('image/') ? dataUrl : null
        });
      } else {
        const textContent = await fileToText(file);
        setAttachment({
          name: file.name,
          type: file.type || 'text/plain',
          size: file.size,
          textContent: textContent.slice(0, 60000)
        });
      }
      showToast(`Attached ${file.name}`);
    } catch (err) {
      showToast('Failed to read attachment', 'error');
    }
    e.target.value = '';
  };

  const buildSystemInstruction = () => {
    const langHint =
      settings.language === 'hi'
        ? 'Prefer responding in Hindi (Devanagari script) unless the user asks for another language.'
        : settings.language === 'en'
        ? 'Respond primarily in English unless the user writes in another language.'
        : 'Respond naturally in the same language the user uses (including English, Hindi, Hinglish, or any other language).';

    return `You are NEXORA AI, a helpful, accurate, and intelligent AI assistant. Use clear Markdown formatting with headings, lists, and fenced code blocks with language identifiers when writing code. ${langHint}`;
  };

  const sendToGemini = async (updatedMessages, convId, convTitle) => {
    setLoading(true);
    setError(null);
    try {
      const contents = updatedMessages.map((msg) => {
        const parts = [{ text: msg.text || 'Analyze the attached file.' }];
        if (msg.attachment?.base64 && msg.attachment?.type) {
          parts.push({
            inlineData: {
              mimeType: msg.attachment.type,
              data: msg.attachment.base64
            }
          });
        } else if (msg.attachment?.textContent) {
          parts.push({
            text: `\n\n[Attached File: ${msg.attachment.name}]\n${msg.attachment.textContent}`
          });
        }
        return { role: msg.role === 'user' ? 'user' : 'model', parts };
      });

      const { text } = await callGeminiText({
        contents,
        systemInstruction: buildSystemInstruction()
      });

      const assistantMsg = {
        id: `m-${Date.now()}`,
        role: 'assistant',
        text,
        timestamp: Date.now()
      };

      const finalMessages = [...updatedMessages, assistantMsg];
      setLocalMessages(finalMessages);

      await onSaveConversation({
        id: convId,
        title: convTitle,
        messages: finalMessages
      });
      onSelectConversation(convId);
      trackUsage();
    } catch (err) {
      setError(err.message || 'Failed to get AI response.');
    } finally {
      setLoading(false);
    }
  };

  const handleSend = async (overrideText = null) => {
    const textToSend = (overrideText !== null ? overrideText : input).trim();
    if (!textToSend && !attachment) return;
    if (loading) return;

    const convId = conversation?.id || `conv-${Date.now()}`;
    const convTitle =
      conversation?.title || (textToSend || attachment?.name || 'New Conversation').slice(0, 46);

    const userMsg = {
      id: `u-${Date.now()}`,
      role: 'user',
      text: textToSend,
      attachment: attachment || null,
      timestamp: Date.now()
    };

    const nextMessages = [...localMessages, userMsg];
    setLocalMessages(nextMessages);
    setInput('');
    setAttachment(null);

    await sendToGemini(nextMessages, convId, convTitle);
  };

  const handleRegenerate = async (index) => {
    if (loading) return;
    const truncated = localMessages.slice(0, index);
    if (truncated.length === 0) return;
    setLocalMessages(truncated);
    await sendToGemini(
      truncated,
      conversation?.id || `conv-${Date.now()}`,
      conversation?.title || 'Conversation'
    );
  };

  const handleSaveEdit = async (index) => {
    if (!editValue.trim() || loading) return;
    const truncated = localMessages.slice(0, index);
    const editedMsg = { ...localMessages[index], text: editValue.trim() };
    const nextMessages = [...truncated, editedMsg];
    setEditingIndex(null);
    setLocalMessages(nextMessages);
    await sendToGemini(
      nextMessages,
      conversation?.id || `conv-${Date.now()}`,
      conversation?.title || editValue.trim().slice(0, 46)
    );
  };

  const starters = [
    { title: 'Explain Quantum Computing', prompt: 'Explain quantum computing simply with a real-world analogy.' },
    { title: 'Hindi Story & Poetry', prompt: 'भविष्य के भारत पर एक प्रेरक छोटी कहानी हिंदी में लिखें।' },
    { title: 'Build a REST API', prompt: 'Write a clean Node.js Express REST API with error handling and rate limiting.' },
    { title: 'Solve Math Step-by-Step', prompt: 'Solve the integral of x * e^x dx step by step and explain integration by parts.' }
  ];

  return (
    <div className="flex flex-col h-full max-w-4xl mx-auto px-3 sm:px-6">
      {/* Messages Viewport */}
      <div className="flex-1 overflow-y-auto py-6 space-y-6">
        {localMessages.length === 0 ? (
          <div className="flex flex-col items-center justify-center min-h-[60vh] text-center">
            <div className="mb-4 p-3 rounded-2xl bg-gradient-to-br from-indigo-500/20 to-cyan-500/20 border border-indigo-500/30">
              <NexoraLogo size={48} />
            </div>
            <h1 className="text-2xl sm:text-3xl font-bold tracking-tight mb-2">
              How can <span className="text-transparent bg-clip-text bg-gradient-to-r from-indigo-400 to-cyan-400">NEXORA AI</span> help today?
            </h1>
            <p className="text-sm text-slate-400 max-w-md mb-8">
              Ask questions in English or Hindi, upload images or documents, write code, or explore complex topics.
            </p>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 w-full max-w-2xl">
              {starters.map((s, idx) => (
                <button
                  key={idx}
                  onClick={() => handleSend(s.prompt)}
                  className={`text-left p-4 rounded-2xl border transition-all hover:scale-[1.01] ${
                    isDark
                      ? 'bg-[#111520] border-white/10 hover:border-indigo-500/40'
                      : 'bg-white border-slate-200 hover:border-indigo-400 shadow-sm'
                  }`}
                >
                  <div className="font-semibold text-sm mb-1">{s.title}</div>
                  <div className="text-xs text-slate-400 line-clamp-2">{s.prompt}</div>
                </button>
              ))}
            </div>
          </div>
        ) : (
          localMessages.map((msg, idx) => (
            <div
              key={msg.id || idx}
              className={`flex gap-3 ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}
            >
              {msg.role === 'assistant' && (
                <div className="shrink-0 mt-1">
                  <NexoraLogo size={28} />
                </div>
              )}

              <div
                className={`max-w-[88%] sm:max-w-[80%] rounded-2xl px-4 py-3 ${
                  msg.role === 'user'
                    ? 'bg-gradient-to-r from-indigo-600 to-violet-600 text-white shadow-md shadow-indigo-500/15'
                    : isDark
                    ? 'bg-[#121622] border border-white/10 text-slate-100'
                    : 'bg-white border border-slate-200 text-slate-800 shadow-sm'
                }`}
              >
                {msg.attachment && (
                  <div className="mb-2 flex items-center gap-2 px-2.5 py-1.5 rounded-lg bg-black/20 text-xs">
                    <Paperclip className="w-3.5 h-3.5 shrink-0" />
                    <span className="truncate">{msg.attachment.name}</span>
                  </div>
                )}

                {msg.attachment?.previewUrl && (
                  <img
                    src={msg.attachment.previewUrl}
                    alt={msg.attachment.name}
                    className="max-h-56 rounded-xl mb-2 object-contain"
                  />
                )}

                {editingIndex === idx ? (
                  <div className="space-y-2">
                    <textarea
                      value={editValue}
                      onChange={(e) => setEditValue(e.target.value)}
                      rows={3}
                      className="w-full p-2 rounded-lg bg-black/25 text-white text-sm outline-none border border-white/20"
                    />
                    <div className="flex justify-end gap-2">
                      <button
                        onClick={() => setEditingIndex(null)}
                        className="px-2.5 py-1 rounded-lg bg-white/10 text-xs"
                      >
                        Cancel
                      </button>
                      <button
                        onClick={() => handleSaveEdit(idx)}
                        className="px-3 py-1 rounded-lg bg-cyan-500 text-slate-950 font-semibold text-xs"
                      >
                        Save & Resend
                      </button>
                    </div>
                  </div>
                ) : msg.role === 'assistant' ? (
                  <MarkdownRenderer content={msg.text} isDark={isDark} />
                ) : (
                  <div className="text-sm sm:text-[15px] whitespace-pre-wrap">{msg.text}</div>
                )}

                {/* Action Bar */}
                {editingIndex !== idx && (
                  <div
                    className={`flex items-center gap-2 mt-2 pt-1.5 text-[11px] ${
                      msg.role === 'user' ? 'text-indigo-200' : 'text-slate-400'
                    }`}
                  >
                    <button
                      onClick={() => {
                        navigator.clipboard.writeText(msg.text);
                        showToast('Message copied');
                      }}
                      className="flex items-center gap-1 hover:text-cyan-400 transition-colors"
                    >
                      <Copy className="w-3 h-3" /> Copy
                    </button>

                    {msg.role === 'user' && (
                      <button
                        onClick={() => {
                          setEditingIndex(idx);
                          setEditValue(msg.text);
                        }}
                        className="flex items-center gap-1 hover:text-white transition-colors"
                      >
                        <Edit3 className="w-3 h-3" /> Edit
                      </button>
                    )}

                    {msg.role === 'assistant' && idx === localMessages.length - 1 && (
                      <button
                        onClick={() => handleRegenerate(idx)}
                        className="flex items-center gap-1 hover:text-cyan-400 transition-colors"
                      >
                        <RefreshCw className="w-3 h-3" /> Regenerate
                      </button>
                    )}
                  </div>
                )}
              </div>
            </div>
          ))
        )}

        {loading && (
          <div className="flex items-center gap-3">
            <NexoraLogo size={28} />
            <div
              className={`px-4 py-3 rounded-2xl border flex items-center gap-2.5 text-sm ${
                isDark ? 'bg-[#121622] border-white/10 text-slate-300' : 'bg-white border-slate-200 text-slate-600'
              }`}
            >
              <Loader2 className="w-4 h-4 animate-spin text-cyan-400" />
              <span>NEXORA AI is thinking...</span>
            </div>
          </div>
        )}

        {error && (
          <div className="p-4 rounded-2xl border border-rose-500/40 bg-rose-500/10 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
            <div className="flex items-start gap-2.5 text-sm text-rose-300">
              <AlertCircle className="w-5 h-5 shrink-0 mt-0.5 text-rose-400" />
              <span>{error}</span>
            </div>
            <button
              onClick={() =>
                sendToGemini(
                  localMessages,
                  conversation?.id || `conv-${Date.now()}`,
                  conversation?.title || 'Conversation'
                )
              }
              className="px-3.5 py-1.5 rounded-xl bg-rose-600 hover:bg-rose-500 text-white text-xs font-medium shrink-0"
            >
              Retry
            </button>
          </div>
        )}

        <div ref={bottomRef} />
      </div>

      {/* Composer */}
      <div className="pb-4 pt-2 shrink-0">
        {attachment && (
          <div
            className={`mb-2 inline-flex items-center gap-2 px-3 py-1.5 rounded-xl border text-xs ${
              isDark ? 'bg-indigo-500/15 border-indigo-500/30 text-indigo-200' : 'bg-indigo-50 border-indigo-200 text-indigo-700'
            }`}
          >
            <Paperclip className="w-3.5 h-3.5" />
            <span className="max-w-[200px] truncate">{attachment.name}</span>
            <button onClick={() => setAttachment(null)} className="hover:text-rose-400">
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
        )}

        <div
          className={`flex items-end gap-2 p-2 rounded-2xl border transition-colors ${
            isDark
              ? 'bg-[#121622] border-white/15 focus-within:border-indigo-500/60'
              : 'bg-white border-slate-300 focus-within:border-indigo-500 shadow-sm'
          }`}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept="image/*,.pdf,.txt,.md,.csv,.json"
            onChange={handleFileChange}
            className="hidden"
          />
          <button
            onClick={() => fileInputRef.current?.click()}
            className={`p-2.5 rounded-xl transition-colors ${
              isDark ? 'hover:bg-white/10 text-slate-300' : 'hover:bg-slate-100 text-slate-600'
            }`}
            title="Attach Image, PDF, or Text File"
          >
            <Paperclip className="w-5 h-5" />
          </button>

          <textarea
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                handleSend();
              }
            }}
            rows={1}
            placeholder="Message NEXORA AI (English, Hindi, Code, Files)..."
            className="flex-1 bg-transparent py-2.5 px-1 text-sm sm:text-[15px] outline-none resize-none max-h-36"
          />

          <button
            onClick={() => handleSend()}
            disabled={loading || (!input.trim() && !attachment)}
            className="p-2.5 rounded-xl bg-gradient-to-r from-indigo-600 to-cyan-600 text-white disabled:opacity-40 hover:opacity-95 transition-opacity"
            aria-label="Send message"
          >
            <Send className="w-5 h-5" />
          </button>
        </div>
      </div>
    </div>
  );
}

// ============================================================================
// MODULE 2: DEEP RESEARCH MODE (5-STAGE PIPELINE, REAL GROUNDING ONLY)
// ============================================================================
const RESEARCH_STAGES = [
  'Understanding question',
  'Searching the web',
  'Reading sources',
  'Analyzing information',
  'Preparing report'
];

function DeepResearchModule({ isDark, settings, onOpenSettings, trackUsage, showToast }) {
  const [query, setQuery] = useState('');
  const [running, setRunning] = useState(false);
  const [stageIndex, setStageIndex] = useState(-1);
  const [report, setReport] = useState(null);
  const [error, setError] = useState(null);

  const runResearch = async () => {
    if (!query.trim() || running) return;
    setRunning(true);
    setError(null);
    setReport(null);

    try {
      // Stage 1: Understanding question
      setStageIndex(0);
      const planRes = await callGeminiText({
        contents: [
          {
            role: 'user',
            parts: [
              {
                text: `Decompose this research topic into 3 focused investigative sub-questions and identify key verification angles:\n\nTopic: ${query}`
              }
            ]
          }
        ],
        systemInstruction: 'You are a senior research strategist. Keep your decomposition concise and analytical.'
      });

      // Stage 2: Searching the web (via Gemini Google Search Grounding + optional user backend)
      setStageIndex(1);
      let backendSources = [];
      let backendContext = '';

      if (settings.backendUrl?.trim()) {
        try {
          const cleanUrl = settings.backendUrl.replace(/\/$/, '');
          const res = await fetch(`${cleanUrl}/api/research/search`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ query })
          });
          if (res.ok) {
            const data = await res.json();
            if (Array.isArray(data.results)) {
              backendSources = data.results
                .filter((r) => r.url)
                .map((r) => ({ uri: r.url, title: r.title || r.url }));
              backendContext = data.results
                .map((r, i) => `[Source ${i + 1}] ${r.title} (${r.url}): ${r.snippet || ''}`)
                .join('\n');
            }
          }
        } catch (backendErr) {
          console.warn('Optional backend search unreachable:', backendErr);
        }
      }

      // Stage 3: Reading sources via grounded Gemini search
      setStageIndex(2);
      const groundedRes = await callGeminiText({
        contents: [
          {
            role: 'user',
            parts: [
              {
                text: `Perform deep research on the following question:\n"${query}"\n\nResearch Plan:\n${planRes.text}\n${
                  backendContext ? `\nVerified External Search Snippets:\n${backendContext}` : ''
                }\n\nSTRICT RULES:\n1. Never invent, guess, or fabricate URLs or source names.\n2. Compare perspectives and explicitly highlight any conflicting information or uncertainties.\n3. Structure your response with these exact Markdown headings:\n## Executive Summary\n## Key Findings\n## Conflicting Perspectives & Verification Notes\n## Conclusion`
              }
            ]
          }
        ],
        systemInstruction:
          'You are NEXORA Deep Research Engine. Provide thorough, objective, well-structured analytical reports. Never fabricate citations or fake links.',
        useSearch: true,
        temperature: 0.3
      });

      // Stage 4: Analyzing information
      setStageIndex(3);
      await new Promise((r) => setTimeout(r, 350));

      // Combine strictly real sources (deduplicated)
      const allSources = [];
      const seen = new Set();
      for (const s of [...backendSources, ...groundedRes.sources]) {
        if (s.uri && !seen.has(s.uri)) {
          seen.add(s.uri);
          allSources.push(s);
        }
      }

      // Stage 5: Preparing report
      setStageIndex(4);
      await new Promise((r) => setTimeout(r, 300));

      setReport({
        query,
        plan: planRes.text,
        markdown: groundedRes.text,
        sources: allSources,
        generatedAt: new Date().toLocaleString()
      });
      trackUsage();
    } catch (err) {
      setError(err.message || 'Deep research failed. Please try again.');
    } finally {
      setRunning(false);
    }
  };

  const exportMarkdown = () => {
    if (!report) return;
    const refs =
      report.sources.length > 0
        ? `\n\n## Verified References\n${report.sources.map((s, i) => `${i + 1}. [${s.title}](${s.uri})`).join('\n')}`
        : '\n\n## Verified References\nNo external web citations were returned for this query.';
    downloadTextFile(
      `nexora-research-${Date.now()}.md`,
      `# Deep Research Report: ${report.query}\nGenerated: ${report.generatedAt}\n\n${report.markdown}${refs}`
    );
    showToast('Report exported as Markdown', 'success');
  };

  return (
    <div className="max-w-5xl mx-auto p-4 sm:p-6 space-y-6">
      {/* Header & Input Card */}
      <div
        className={`rounded-2xl p-5 sm:p-6 border ${
          isDark ? 'bg-[#111520] border-white/10' : 'bg-white border-slate-200 shadow-sm'
        }`}
      >
        <div className="flex items-center gap-2.5 mb-2">
          <div className="p-2 rounded-xl bg-indigo-500/20 text-cyan-400">
            <Globe className="w-5 h-5" />
          </div>
          <div>
            <h2 className="text-lg font-bold">NEXORA Deep Research</h2>
            <p className="text-xs text-slate-400">
              Multi-stage web-grounded investigation with conflict analysis & verified citations.
            </p>
          </div>
        </div>

        <div className="mt-4 flex flex-col sm:flex-row gap-3">
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && runResearch()}
            placeholder="e.g., Compare solid-state battery breakthroughs vs lithium-iron-phosphate in 2026..."
            className={`flex-1 px-4 py-3 rounded-xl border text-sm outline-none ${
              isDark
                ? 'bg-[#090B10] border-white/15 focus:border-indigo-500'
                : 'bg-slate-50 border-slate-300 focus:border-indigo-500'
            }`}
          />
          <button
            onClick={runResearch}
            disabled={running || !query.trim()}
            className="px-6 py-3 rounded-xl font-semibold text-sm text-white bg-gradient-to-r from-indigo-600 to-cyan-600 hover:opacity-95 disabled:opacity-40 flex items-center justify-center gap-2 shrink-0"
          >
            {running ? <Loader2 className="w-4 h-4 animate-spin" /> : <Search className="w-4 h-4" />}
            <span>{running ? 'Researching...' : 'Start Research'}</span>
          </button>
        </div>

        {/* 5-Stage Progress Tracker */}
        {(running || report) && (
          <div className="mt-6 grid grid-cols-1 sm:grid-cols-5 gap-2">
            {RESEARCH_STAGES.map((label, idx) => {
              const completed = !running && report ? true : idx < stageIndex;
              const active = running && idx === stageIndex;
              return (
                <div
                  key={label}
                  className={`flex items-center gap-2 px-3 py-2.5 rounded-xl border text-xs font-medium transition-all ${
                    active
                      ? 'border-cyan-400/60 bg-cyan-500/10 text-cyan-300'
                      : completed
                      ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-400'
                      : isDark
                      ? 'border-white/5 bg-white/[0.02] text-slate-500'
                      : 'border-slate-200 bg-slate-50 text-slate-400'
                  }`}
                >
                  {active ? (
                    <Loader2 className="w-3.5 h-3.5 animate-spin shrink-0" />
                  ) : completed ? (
                    <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
                  ) : (
                    <Clock className="w-3.5 h-3.5 shrink-0" />
                  )}
                  <span className="truncate">{label}</span>
                </div>
              );
            })}
          </div>
        )}
      </div>

      {error && (
        <div className="p-4 rounded-2xl border border-rose-500/40 bg-rose-500/10 flex items-center justify-between gap-3">
          <div className="flex items-center gap-2 text-sm text-rose-300">
            <AlertCircle className="w-5 h-5 shrink-0" />
            <span>{error}</span>
          </div>
          <button
            onClick={runResearch}
            className="px-3.5 py-1.5 rounded-xl bg-rose-600 text-white text-xs font-medium"
          >
            Retry
          </button>
        </div>
      )}

      {/* Research Report Output */}
      {report && (
        <div className="space-y-4">
          <div
            className={`rounded-2xl p-5 sm:p-7 border ${
              isDark ? 'bg-[#111520] border-white/10' : 'bg-white border-slate-200 shadow-sm'
            }`}
          >
            <div className="flex flex-wrap items-center justify-between gap-3 pb-4 mb-5 border-b border-white/10">
              <div>
                <div className="text-xs text-cyan-400 font-semibold uppercase tracking-wider">
                  Deep Research Report
                </div>
                <h3 className="text-xl font-bold mt-0.5">{report.query}</h3>
                <div className="text-xs text-slate-400 mt-1">Generated {report.generatedAt}</div>
              </div>
              <div className="flex items-center gap-2">
                <button
                  onClick={() => {
                    navigator.clipboard.writeText(report.markdown);
                    showToast('Report copied');
                  }}
                  className={`px-3 py-2 rounded-xl text-xs font-medium border flex items-center gap-1.5 ${
                    isDark ? 'border-white/10 hover:bg-white/10' : 'border-slate-200 hover:bg-slate-100'
                  }`}
                >
                  <Copy className="w-3.5 h-3.5" /> Copy
                </button>
                <button
                  onClick={exportMarkdown}
                  className="px-3.5 py-2 rounded-xl text-xs font-medium bg-indigo-600 hover:bg-indigo-500 text-white flex items-center gap-1.5"
                >
                  <Download className="w-3.5 h-3.5" /> Export .MD
                </button>
              </div>
            </div>

            <MarkdownRenderer content={report.markdown} isDark={isDark} />

            {/* Verified Sources Section (Strict Honesty) */}
            <div className="mt-8 pt-6 border-t border-white/10">
              <h4 className="text-sm font-bold uppercase tracking-wider mb-3 flex items-center gap-2">
                <Globe className="w-4 h-4 text-cyan-400" />
                Verified Sources & Citations ({report.sources.length})
              </h4>

              {report.sources.length > 0 ? (
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                  {report.sources.map((src, idx) => (
                    <a
                      key={idx}
                      href={src.uri}
                      target="_blank"
                      rel="noopener noreferrer"
                      className={`flex items-center justify-between gap-2 p-3 rounded-xl border text-xs transition-colors ${
                        isDark
                          ? 'bg-white/[0.03] border-white/10 hover:border-cyan-400/50 text-slate-200'
                          : 'bg-slate-50 border-slate-200 hover:border-indigo-400 text-slate-700'
                      }`}
                    >
                      <span className="truncate font-medium">
                        [{idx + 1}] {src.title}
                      </span>
                      <ExternalLink className="w-3.5 h-3.5 shrink-0 text-cyan-400" />
                    </a>
                  ))}
                </div>
              ) : (
                <div
                  className={`p-4 rounded-xl border ${
                    isDark
                      ? 'bg-amber-500/10 border-amber-500/30 text-amber-200'
                      : 'bg-amber-50 border-amber-200 text-amber-900'
                  }`}
                >
                  <div className="flex items-start gap-3">
                    <Info className="w-5 h-5 shrink-0 mt-0.5 text-amber-400" />
                    <div className="text-xs space-y-2">
                      <p className="font-semibold text-sm">
                        No External Web Citations Returned — Backend Search Provider Setup
                      </p>
                      <p className="opacity-90 leading-relaxed">
                        NEXORA AI never fabricates URLs or fake sources. Live Google Search grounding did not return
                        external web citations for this query. To guarantee live webpage scraping and multi-source
                        citations on every query, connect a NEXORA Search Backend using{' '}
                        <code className="px-1 py-0.5 rounded bg-black/20">TAVILY_API_KEY</code> or{' '}
                        <code className="px-1 py-0.5 rounded bg-black/20">SERPER_API_KEY</code> at{' '}
                        <code className="px-1 py-0.5 rounded bg-black/20">POST /api/research/search</code>.
                      </p>
                      <button
                        onClick={onOpenSettings}
                        className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-amber-500 text-slate-950 font-semibold"
                      >
                        <Server className="w-3.5 h-3.5" /> Configure Backend Server URL
                      </button>
                    </div>
                  </div>
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

// ============================================================================
// MODULE 3: AI IMAGE GENERATOR
// ============================================================================
const IMAGE_STYLES = [
  'Photorealistic',
  'Cinematic',
  'Anime',
  '3D Render',
  'Digital Art',
  'Minimalist',
  'Oil Painting'
];
const ASPECT_RATIOS = ['1:1', '16:9', '9:16', '4:3', '3:4'];
const QUALITY_LEVELS = ['Standard', 'High Detail', 'Ultra 8K Masterpiece'];

function ImageGeneratorModule({
  isDark,
  initialPrompt,
  onConsumeInitialPrompt,
  savedGallery,
  onSaveToGallery,
  onDeleteFromGallery,
  trackUsage,
  showToast
}) {
  const [prompt, setPrompt] = useState('');
  const [style, setStyle] = useState('Cinematic');
  const [aspectRatio, setAspectRatio] = useState('16:9');
  const [quality, setQuality] = useState('High Detail');
  const [refImage, setRefImage] = useState(null);
  const [enhancing, setEnhancing] = useState(false);
  const [generating, setGenerating] = useState(false);
  const [resultUrl, setResultUrl] = useState(null);
  const [error, setError] = useState(null);
  const fileRef = useRef(null);

  useEffect(() => {
    if (initialPrompt) {
      setPrompt(initialPrompt);
      onConsumeInitialPrompt();
    }
  }, [initialPrompt]);

  const handleReferenceUpload = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const { base64, dataUrl } = await fileToBase64(file);
      setRefImage({ name: file.name, mimeType: file.type, base64, previewUrl: dataUrl });
      showToast('Reference image attached');
    } catch {
      showToast('Could not read reference image', 'error');
    }
    e.target.value = '';
  };

  const enhancePrompt = async () => {
    if (!prompt.trim() || enhancing) return;
    setEnhancing(true);
    try {
      const { text } = await callGeminiText({
        contents: [
          {
            role: 'user',
            parts: [
              {
                text: `Rewrite and enhance this image generation prompt for a ${style} style with ${quality} quality. Return ONLY the enhanced prompt text with no quotes or preamble:\n\n${prompt}`
              }
            ]
          }
        ]
      });
      setPrompt(text.trim());
      showToast('Prompt enhanced with AI', 'success');
    } catch (err) {
      showToast(err.message || 'Enhancement failed', 'error');
    } finally {
      setEnhancing(false);
    }
  };

  const generateImage = async () => {
    if (!prompt.trim() || generating) return;
    setGenerating(true);
    setError(null);
    try {
      const fullPrompt = `${prompt.trim()}. Style: ${style}. Quality: ${quality}, crisp lighting, rich composition.`;
      const url = await callGeminiImage({
        prompt: fullPrompt,
        aspectRatio,
        referenceImage: refImage
      });
      setResultUrl(url);
      trackUsage();
      showToast('Image generated successfully', 'success');
    } catch (err) {
      setError(err.message || 'Image generation failed.');
    } finally {
      setGenerating(false);
    }
  };

  return (
    <div className="max-w-6xl mx-auto p-4 sm:p-6 space-y-6">
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Controls Column */}
        <div
          className={`lg:col-span-5 rounded-2xl p-5 border space-y-4 ${
            isDark ? 'bg-[#111520] border-white/10' : 'bg-white border-slate-200 shadow-sm'
          }`}
        >
          <div>
            <div className="flex items-center justify-between mb-1.5">
              <label className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                Image Prompt
              </label>
              <button
                onClick={enhancePrompt}
                disabled={enhancing || !prompt.trim()}
                className="text-xs font-medium text-cyan-400 hover:text-cyan-300 flex items-center gap-1 disabled:opacity-40"
              >
                {enhancing ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Sparkles className="w-3.5 h-3.5" />}
                Enhance Prompt
              </button>
            </div>
            <textarea
              rows={4}
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              placeholder="Describe the image you want to create... e.g., A futuristic cyberpunk street in Mumbai during monsoon rain, neon reflections..."
              className={`w-full p-3 rounded-xl border text-sm outline-none resize-none ${
                isDark
                  ? 'bg-[#090B10] border-white/15 focus:border-indigo-500'
                  : 'bg-slate-50 border-slate-300 focus:border-indigo-500'
              }`}
            />
          </div>

          {/* Style Presets */}
          <div>
            <label className="block text-xs font-semibold uppercase tracking-wider text-slate-400 mb-2">
              Visual Style
            </label>
            <div className="flex flex-wrap gap-1.5">
              {IMAGE_STYLES.map((s) => (
                <button
                  key={s}
                  onClick={() => setStyle(s)}
                  className={`px-3 py-1.5 rounded-lg text-xs font-medium border transition-colors ${
                    style === s
                      ? 'bg-indigo-600 border-indigo-500 text-white'
                      : isDark
                      ? 'bg-white/5 border-white/10 text-slate-300 hover:bg-white/10'
                      : 'bg-slate-100 border-slate-200 text-slate-700 hover:bg-slate-200'
                  }`}
                >
                  {s}
                </button>
              ))}
            </div>
          </div>

          {/* Aspect Ratio & Quality */}
          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="block text-xs font-semibold uppercase tracking-wider text-slate-400 mb-1.5">
                Aspect Ratio
              </label>
              <select
                value={aspectRatio}
                onChange={(e) => setAspectRatio(e.target.value)}
                className={`w-full px-3 py-2 rounded-xl border text-xs font-medium outline-none ${
                  isDark ? 'bg-[#090B10] border-white/15' : 'bg-slate-50 border-slate-300'
                }`}
              >
                {ASPECT_RATIOS.map((r) => (
                  <option key={r} value={r}>{r}</option>
                ))}
              </select>
            </div>
            <div>
              <label className="block text-xs font-semibold uppercase tracking-wider text-slate-400 mb-1.5">
                Detail Level
              </label>
              <select
                value={quality}
                onChange={(e) => setQuality(e.target.value)}
                className={`w-full px-3 py-2 rounded-xl border text-xs font-medium outline-none ${
                  isDark ? 'bg-[#090B10] border-white/15' : 'bg-slate-50 border-slate-300'
                }`}
              >
                {QUALITY_LEVELS.map((q) => (
                  <option key={q} value={q}>{q}</option>
                ))}
              </select>
            </div>
          </div>

          {/* Reference Image */}
          <div>
            <label className="block text-xs font-semibold uppercase tracking-wider text-slate-400 mb-1.5">
              Reference Image (Optional Image-to-Image)
            </label>
            <input ref={fileRef} type="file" accept="image/*" onChange={handleReferenceUpload} className="hidden" />
            {refImage ? (
              <div className="flex items-center justify-between p-2 rounded-xl border border-indigo-500/30 bg-indigo-500/10">
                <div className="flex items-center gap-2 min-w-0">
                  <img src={refImage.previewUrl} alt="ref" className="w-10 h-10 rounded-lg object-cover" />
                  <span className="text-xs truncate">{refImage.name}</span>
                </div>
                <button onClick={() => setRefImage(null)} className="p-1.5 hover:text-rose-400">
                  <X className="w-4 h-4" />
                </button>
              </div>
            ) : (
              <button
                onClick={() => fileRef.current?.click()}
                className={`w-full py-2.5 px-3 rounded-xl border border-dashed text-xs flex items-center justify-center gap-2 transition-colors ${
                  isDark ? 'border-white/20 hover:border-cyan-400 text-slate-400' : 'border-slate-300 hover:border-indigo-400 text-slate-500'
                }`}
              >
                <Upload className="w-4 h-4" /> Upload Reference Image
              </button>
            )}
          </div>

          <button
            onClick={generateImage}
            disabled={generating || !prompt.trim()}
            className="w-full py-3 rounded-xl font-semibold text-sm text-white bg-gradient-to-r from-indigo-600 via-violet-600 to-cyan-600 hover:opacity-95 disabled:opacity-40 flex items-center justify-center gap-2 shadow-lg shadow-indigo-500/20"
          >
            {generating ? <Loader2 className="w-4 h-4 animate-spin" /> : <ImageIcon className="w-4 h-4" />}
            <span>{generating ? 'Generating Image...' : 'Generate Image'}</span>
          </button>
        </div>

        {/* Preview Column */}
        <div
          className={`lg:col-span-7 rounded-2xl p-5 border flex flex-col justify-between min-h-[420px] ${
            isDark ? 'bg-[#111520] border-white/10' : 'bg-white border-slate-200 shadow-sm'
          }`}
        >
          <div className="flex-1 flex items-center justify-center rounded-xl overflow-hidden bg-black/20 border border-white/5 relative">
            {generating ? (
              <div className="flex flex-col items-center gap-3 p-8 text-center">
                <Loader2 className="w-10 h-10 animate-spin text-cyan-400" />
                <div className="text-sm font-medium">Rendering with Gemini Image Engine...</div>
                <div className="text-xs text-slate-400">Applying {style} aesthetics ({aspectRatio})</div>
              </div>
            ) : error ? (
              <div className="p-6 text-center space-y-3">
                <AlertCircle className="w-10 h-10 text-rose-400 mx-auto" />
                <div className="text-sm text-rose-300 max-w-md">{error}</div>
                <button
                  onClick={generateImage}
                  className="px-4 py-2 rounded-xl bg-rose-600 text-white text-xs font-semibold"
                >
                  Retry Generation
                </button>
              </div>
            ) : resultUrl ? (
              <img src={resultUrl} alt="Generated output" className="max-h-[480px] w-full object-contain" />
            ) : (
              <div className="text-center p-8 text-slate-400">
                <ImageIcon className="w-12 h-12 mx-auto mb-3 opacity-30" />
                <p className="text-sm font-medium">Your generated artwork will appear here</p>
                <p className="text-xs opacity-75 mt-1">Powered by real Gemini Image Generation API</p>
              </div>
            )}
          </div>

          {resultUrl && !generating && (
            <div className="flex flex-wrap items-center justify-end gap-2 mt-4">
              <button
                onClick={generateImage}
                className={`px-3.5 py-2 rounded-xl text-xs font-medium border flex items-center gap-1.5 ${
                  isDark ? 'border-white/15 hover:bg-white/10' : 'border-slate-200 hover:bg-slate-100'
                }`}
              >
                <RefreshCw className="w-3.5 h-3.5" /> Regenerate
              </button>
              <button
                onClick={() => onSaveToGallery({ prompt, style, aspectRatio, imageUrl: resultUrl })}
                className="px-3.5 py-2 rounded-xl text-xs font-medium bg-indigo-600 hover:bg-indigo-500 text-white flex items-center gap-1.5"
              >
                <Database className="w-3.5 h-3.5" /> Save to Gallery
              </button>
              <button
                onClick={() => downloadDataUrl(`nexora-art-${Date.now()}.png`, resultUrl)}
                className="px-3.5 py-2 rounded-xl text-xs font-medium bg-cyan-600 hover:bg-cyan-500 text-white flex items-center gap-1.5"
              >
                <Download className="w-3.5 h-3.5" /> Download PNG
              </button>
            </div>
          )}
        </div>
      </div>

      {/* Saved Gallery */}
      {savedGallery.length > 0 && (
        <div
          className={`rounded-2xl p-5 border ${
            isDark ? 'bg-[#111520] border-white/10' : 'bg-white border-slate-200 shadow-sm'
          }`}
        >
          <h3 className="text-sm font-bold uppercase tracking-wider mb-4">
            Saved Gallery ({savedGallery.length})
          </h3>
          <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 gap-4">
            {savedGallery.map((item) => (
              <div
                key={item.id}
                className={`group rounded-xl overflow-hidden border ${
                  isDark ? 'border-white/10 bg-[#090B10]' : 'border-slate-200 bg-slate-50'
                }`}
              >
                <div className="aspect-square overflow-hidden relative">
                  <img src={item.imageUrl} alt={item.prompt} className="w-full h-full object-cover" />
                  <div className="absolute inset-0 bg-black/60 opacity-0 group-hover:opacity-100 transition-opacity flex items-center justify-center gap-2">
                    <button
                      onClick={() => downloadDataUrl(`nexora-${item.id}.jpg`, item.imageUrl)}
                      className="p-2 rounded-lg bg-white/20 hover:bg-white/30 text-white"
                      title="Download"
                    >
                      <Download className="w-4 h-4" />
                    </button>
                    <button
                      onClick={() => onDeleteFromGallery(item.id)}
                      className="p-2 rounded-lg bg-rose-500/80 hover:bg-rose-500 text-white"
                      title="Delete"
                    >
                      <Trash2 className="w-4 h-4" />
                    </button>
                  </div>
                </div>
                <div className="p-2.5">
                  <p className="text-xs line-clamp-2 opacity-85">{item.prompt}</p>
                  <div className="text-[10px] text-slate-400 mt-1">
                    {item.style} • {item.aspectRatio}
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

// ============================================================================
// MODULE 4: AI VIDEO GENERATOR (HONEST BACKEND JOB QUEUE, ZERO FAKING)
// ============================================================================
function VideoGeneratorModule({
  isDark,
  settings,
  initialPrompt,
  onConsumeInitialPrompt,
  onUpdateBackendUrl,
  trackUsage,
  showToast
}) {
  const [mode, setMode] = useState('text-to-video');
  const [prompt, setPrompt] = useState('');
  const [duration, setDuration] = useState('8s');
  const [aspectRatio, setAspectRatio] = useState('16:9');
  const [refImage, setRefImage] = useState(null);
  const [enhancing, setEnhancing] = useState(false);
  const [backendInput, setBackendInput] = useState(settings.backendUrl || '');
  const [jobs, setJobs] = useState([]);
  const [submitting, setSubmitting] = useState(false);
  const fileRef = useRef(null);

  useEffect(() => {
    setBackendInput(settings.backendUrl || '');
  }, [settings.backendUrl]);

  useEffect(() => {
    if (initialPrompt) {
      setPrompt(initialPrompt);
      onConsumeInitialPrompt();
    }
  }, [initialPrompt]);

  // Poll active backend video jobs
  useEffect(() => {
    const activeJobs = jobs.filter((j) => j.status === 'queued' || j.status === 'processing');
    if (activeJobs.length === 0 || !settings.backendUrl) return;

    const cleanUrl = settings.backendUrl.replace(/\/$/, '');
    const interval = setInterval(async () => {
      for (const job of activeJobs) {
        try {
          const res = await fetch(`${cleanUrl}/api/video/status/${job.jobId}`);
          if (res.ok) {
            const data = await res.json();
            setJobs((prev) =>
              prev.map((item) =>
                item.jobId === job.jobId
                  ? {
                      ...item,
                      status: data.status || item.status,
                      progress: data.progress ?? item.progress,
                      videoUrl: data.videoUrl || item.videoUrl,
                      error: data.error || null
                    }
                  : item
              )
            );
          }
        } catch (err) {
          console.error('Status poll error:', err);
        }
      }
    }, 4000);

    return () => clearInterval(interval);
  }, [jobs, settings.backendUrl]);

  const handleImageUpload = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const { base64, dataUrl } = await fileToBase64(file);
      setRefImage({ name: file.name, mimeType: file.type, base64, previewUrl: dataUrl });
    } catch {
      showToast('Failed to read image', 'error');
    }
    e.target.value = '';
  };

  const enhanceVideoPrompt = async () => {
    if (!prompt.trim() || enhancing) return;
    setEnhancing(true);
    try {
      const { text } = await callGeminiText({
        contents: [
          {
            role: 'user',
            parts: [
              {
                text: `Enhance this into a cinematic AI video generation prompt (${duration}, ${aspectRatio}) specifying camera movement, lighting, motion dynamics, and visual atmosphere. Return ONLY the enhanced prompt:\n\n${prompt}`
              }
            ]
          }
        ]
      });
      setPrompt(text.trim());
      trackUsage();
      showToast('Video prompt enhanced with Gemini AI', 'success');
    } catch (err) {
      showToast(err.message || 'Prompt enhancement failed', 'error');
    } finally {
      setEnhancing(false);
    }
  };

  const dispatchVideoJob = async () => {
    if (!settings.backendUrl?.trim()) {
      showToast('Connect a Video Backend Server URL first', 'error');
      return;
    }
    if (!prompt.trim()) return;
    setSubmitting(true);
    try {
      const cleanUrl = settings.backendUrl.replace(/\/$/, '');
      const res = await fetch(`${cleanUrl}/api/video/generate`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          mode,
          prompt: prompt.trim(),
          duration,
          aspectRatio,
          referenceImage: mode === 'image-to-video' && refImage ? refImage.base64 : null
        })
      });
      if (!res.ok) {
        const msg = await res.text();
        throw new Error(msg || `Backend returned HTTP ${res.status}`);
      }
      const data = await res.json();
      setJobs((prev) => [
        {
          jobId: data.jobId || `job-${Date.now()}`,
          prompt: prompt.trim(),
          duration,
          aspectRatio,
          status: data.status || 'queued',
          progress: data.progress || 0,
          videoUrl: data.videoUrl || null,
          error: null,
          createdAt: new Date().toLocaleTimeString()
        },
        ...prev
      ]);
      trackUsage();
      showToast('Video job dispatched to backend worker', 'success');
    } catch (err) {
      showToast(`Backend dispatch failed: ${err.message}`, 'error');
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="max-w-6xl mx-auto p-4 sm:p-6 space-y-6">
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Video Controls */}
        <div
          className={`lg:col-span-5 rounded-2xl p-5 border space-y-4 ${
            isDark ? 'bg-[#111520] border-white/10' : 'bg-white border-slate-200 shadow-sm'
          }`}
        >
          {/* Mode Tabs */}
          <div className={`grid grid-cols-2 p-1 rounded-xl ${isDark ? 'bg-[#090B10]' : 'bg-slate-100'}`}>
            {['text-to-video', 'image-to-video'].map((m) => (
              <button
                key={m}
                onClick={() => setMode(m)}
                className={`py-2 rounded-lg text-xs font-semibold capitalize transition-colors ${
                  mode === m
                    ? 'bg-indigo-600 text-white shadow'
                    : isDark
                    ? 'text-slate-400 hover:text-white'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {m.replace(/-/g, ' ')}
              </button>
            ))}
          </div>

          {mode === 'image-to-video' && (
            <div>
              <label className="block text-xs font-semibold uppercase tracking-wider text-slate-400 mb-1.5">
                Starting Frame / Reference Image
              </label>
              <input ref={fileRef} type="file" accept="image/*" onChange={handleImageUpload} className="hidden" />
              {refImage ? (
                <div className="flex items-center justify-between p-2 rounded-xl border border-indigo-500/30 bg-indigo-500/10">
                  <div className="flex items-center gap-2 min-w-0">
                    <img src={refImage.previewUrl} alt="frame" className="w-10 h-10 rounded-lg object-cover" />
                    <span className="text-xs truncate">{refImage.name}</span>
                  </div>
                  <button onClick={() => setRefImage(null)} className="p-1.5 hover:text-rose-400">
                    <X className="w-4 h-4" />
                  </button>
                </div>
              ) : (
                <button
                  onClick={() => fileRef.current?.click()}
                  className={`w-full py-3 rounded-xl border border-dashed text-xs flex items-center justify-center gap-2 ${
                    isDark ? 'border-white/20 text-slate-400 hover:border-cyan-400' : 'border-slate-300 text-slate-500'
                  }`}
                >
                  <Upload className="w-4 h-4" /> Upload Image to Animate
                </button>
              )}
            </div>
          )}

          <div>
            <div className="flex items-center justify-between mb-1.5">
              <label className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                Video Prompt
              </label>
              <button
                onClick={enhanceVideoPrompt}
                disabled={enhancing || !prompt.trim()}
                className="text-xs font-medium text-cyan-400 hover:text-cyan-300 flex items-center gap-1 disabled:opacity-40"
              >
                {enhancing ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Sparkles className="w-3.5 h-3.5" />}
                Enhance with Gemini
              </button>
            </div>
            <textarea
              rows={4}
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              placeholder="e.g., Drone flythrough over a futuristic solar-powered city at golden hour, smooth gimbal tracking shot..."
              className={`w-full p-3 rounded-xl border text-sm outline-none resize-none ${
                isDark ? 'bg-[#090B10] border-white/15 focus:border-indigo-500' : 'bg-slate-50 border-slate-300'
              }`}
            />
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="block text-xs font-semibold uppercase tracking-wider text-slate-400 mb-1.5">
                Duration
              </label>
              <div className="grid grid-cols-4 gap-1">
                {['4s', '8s', '10s', '15s'].map((d) => (
                  <button
                    key={d}
                    onClick={() => setDuration(d)}
                    className={`py-2 rounded-lg text-xs font-semibold border ${
                      duration === d
                        ? 'bg-indigo-600 border-indigo-500 text-white'
                        : isDark
                        ? 'bg-white/5 border-white/10 text-slate-300'
                        : 'bg-slate-100 border-slate-200 text-slate-700'
                    }`}
                  >
                    {d}
                  </button>
                ))}
              </div>
            </div>

            <div>
              <label className="block text-xs font-semibold uppercase tracking-wider text-slate-400 mb-1.5">
                Aspect Ratio
              </label>
              <div className="grid grid-cols-3 gap-1">
                {['16:9', '9:16', '1:1'].map((r) => (
                  <button
                    key={r}
                    onClick={() => setAspectRatio(r)}
                    className={`py-2 rounded-lg text-xs font-semibold border ${
                      aspectRatio === r
                        ? 'bg-indigo-600 border-indigo-500 text-white'
                        : isDark
                        ? 'bg-white/5 border-white/10 text-slate-300'
                        : 'bg-slate-100 border-slate-200 text-slate-700'
                    }`}
                  >
                    {r}
                  </button>
                ))}
              </div>
            </div>
          </div>

          <button
            onClick={dispatchVideoJob}
            disabled={submitting || !prompt.trim() || !settings.backendUrl?.trim()}
            className="w-full py-3 rounded-xl font-semibold text-sm text-white bg-gradient-to-r from-indigo-600 to-cyan-600 hover:opacity-95 disabled:opacity-40 flex items-center justify-center gap-2"
          >
            {submitting ? <Loader2 className="w-4 h-4 animate-spin" /> : <Video className="w-4 h-4" />}
            <span>
              {settings.backendUrl?.trim() ? 'Generate Video via Backend' : 'Connect Video Backend Required'}
            </span>
          </button>
        </div>

        {/* Backend Setup & Real Job Queue Panel */}
        <div className="lg:col-span-7 space-y-4">
          {!settings.backendUrl?.trim() ? (
            <div
              className={`rounded-2xl p-6 border space-y-4 ${
                isDark ? 'bg-[#111520] border-amber-500/30' : 'bg-white border-amber-300 shadow-sm'
              }`}
            >
              <div className="flex items-start gap-3">
                <div className="p-2.5 rounded-xl bg-amber-500/15 text-amber-400 shrink-0">
                  <Server className="w-6 h-6" />
                </div>
                <div>
                  <h3 className="text-base font-bold">Connect Video Backend / Provider Setup</h3>
                  <p className="text-xs text-slate-400 mt-1 leading-relaxed">
                    NEXORA AI never fakes video generation with static slideshows or pretend progress bars. Real AI
                    video generation (Google Veo / <code className="text-cyan-400">gemini-omni-1.2-flash</code>,
                    Runway Gen-3, or Luma Dream Machine) requires a server-side API key and async job worker.
                  </p>
                </div>
              </div>

              <div className="space-y-2">
                <label className="block text-xs font-semibold uppercase tracking-wider text-slate-400">
                  NEXORA Node.js Backend URL
                </label>
                <div className="flex gap-2">
                  <input
                    type="url"
                    value={backendInput}
                    onChange={(e) => setBackendInput(e.target.value)}
                    placeholder="https://your-nexora-backend.onrender.com or http://localhost:4000"
                    className={`flex-1 px-3.5 py-2.5 rounded-xl border text-xs outline-none ${
                      isDark ? 'bg-[#090B10] border-white/15' : 'bg-slate-50 border-slate-300'
                    }`}
                  />
                  <button
                    onClick={() => {
                      onUpdateBackendUrl(backendInput.trim());
                      showToast('Backend URL saved', 'success');
                    }}
                    className="px-4 py-2.5 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-semibold shrink-0"
                  >
                    Connect
                  </button>
                </div>
              </div>

              <div className={`p-4 rounded-xl text-xs space-y-2 ${isDark ? 'bg-[#090B10]' : 'bg-slate-100'}`}>
                <div className="font-semibold text-cyan-400">Required Backend API Contract:</div>
                <ul className="list-disc pl-4 space-y-1 text-slate-400 font-mono text-[11px]">
                  <li>POST /api/video/generate → returns &#123; jobId, status: "queued" &#125;</li>
                  <li>GET /api/video/status/:jobId → returns &#123; status, progress, videoUrl &#125;</li>
                  <li>Server ENV: GEMINI_API_KEY (Veo) or RUNWAY_API_KEY / LUMA_API_KEY</li>
                </ul>
              </div>
            </div>
          ) : (
            <div
              className={`rounded-2xl p-4 border flex flex-wrap items-center justify-between gap-2 ${
                isDark ? 'bg-emerald-500/10 border-emerald-500/30' : 'bg-emerald-50 border-emerald-200'
              }`}
            >
              <div className="flex items-center gap-2 text-xs">
                <CheckCircle2 className="w-4 h-4 text-emerald-400" />
                <span>
                  Connected to Video Backend: <strong className="font-mono">{settings.backendUrl}</strong>
                </span>
              </div>
              <button
                onClick={() => onUpdateBackendUrl('')}
                className="text-xs text-rose-400 hover:underline"
              >
                Disconnect
              </button>
            </div>
          )}

          {/* Job Queue List */}
          <div
            className={`rounded-2xl p-5 border ${
              isDark ? 'bg-[#111520] border-white/10' : 'bg-white border-slate-200 shadow-sm'
            }`}
          >
            <h3 className="text-sm font-bold uppercase tracking-wider mb-3 flex items-center gap-2">
              <Layers className="w-4 h-4 text-cyan-400" />
              Video Render Queue ({jobs.length})
            </h3>

            {jobs.length === 0 ? (
              <div className="text-center py-10 text-xs text-slate-400">
                <Video className="w-10 h-10 mx-auto mb-2 opacity-30" />
                No active video jobs. Enhance your prompt with Gemini and dispatch to your connected backend.
              </div>
            ) : (
              <div className="space-y-4">
                {jobs.map((job) => (
                  <div
                    key={job.jobId}
                    className={`p-4 rounded-xl border space-y-3 ${
                      isDark ? 'bg-[#090B10] border-white/10' : 'bg-slate-50 border-slate-200'
                    }`}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <div>
                        <p className="text-sm font-medium line-clamp-2">{job.prompt}</p>
                        <div className="text-[11px] text-slate-400 mt-0.5">
                          ID: {job.jobId} • {job.duration} • {job.aspectRatio} • {job.createdAt}
                        </div>
                      </div>
                      <span
                        className={`px-2.5 py-1 rounded-full text-[10px] font-bold uppercase ${
                          job.status === 'completed'
                            ? 'bg-emerald-500/20 text-emerald-400'
                            : job.status === 'failed'
                            ? 'bg-rose-500/20 text-rose-400'
                            : 'bg-cyan-500/20 text-cyan-300'
                        }`}
                      >
                        {job.status}
                      </span>
                    </div>

                    {job.videoUrl && (
                      <div className="space-y-2">
                        <video src={job.videoUrl} controls className="w-full rounded-xl max-h-72 bg-black" />
                        <div className="flex justify-end">
                          <a
                            href={job.videoUrl}
                            download={`nexora-video-${job.jobId}.mp4`}
                            className="px-3.5 py-1.5 rounded-lg bg-cyan-600 text-white text-xs font-medium inline-flex items-center gap-1.5"
                          >
                            <Download className="w-3.5 h-3.5" /> Download MP4
                          </a>
                        </div>
                      </div>
                    )}

                    {job.error && (
                      <div className="text-xs text-rose-400 flex items-center justify-between">
                        <span>{job.error}</span>
                        <button
                          onClick={dispatchVideoJob}
                          className="px-2.5 py-1 rounded bg-rose-600 text-white"
                        >
                          Retry
                        </button>
                      </div>
                    )}
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

// ============================================================================
// MODULE 5: AI PROMPT STUDIO
// ============================================================================
const PROMPT_MODES = [
  'Images',
  'Videos',
  'Stories',
  'YouTube Content',
  'Coding',
  'Research',
  'General AI Prompts'
];

function PromptStudioModule({ isDark, onSendToImage, onSendToVideo, trackUsage, showToast }) {
  const [mode, setMode] = useState('Videos');
  const [idea, setIdea] = useState('');
  const [loading, setLoading] = useState(false);
  const [structured, setStructured] = useState(null);
  const [error, setError] = useState(null);

  const generateProfessionalPrompt = async () => {
    if (!idea.trim() || loading) return;
    setLoading(true);
    setError(null);
    try {
      const schema = {
        type: 'OBJECT',
        properties: {
          subject: { type: 'STRING' },
          environment: { type: 'STRING' },
          composition: { type: 'STRING' },
          lighting: { type: 'STRING' },
          cameraMovement: { type: 'STRING' },
          style: { type: 'STRING' },
          details: { type: 'STRING' },
          negativePrompt: { type: 'STRING' },
          aspectRatio: { type: 'STRING' },
          outputInstructions: { type: 'STRING' },
          masterPrompt: { type: 'STRING' }
        },
        required: [
          'subject', 'environment', 'composition', 'lighting', 'cameraMovement',
          'style', 'details', 'negativePrompt', 'aspectRatio', 'outputInstructions', 'masterPrompt'
        ]
      };

      const { text } = await callGeminiText({
        contents: [
          {
            role: 'user',
            parts: [
              {
                text: `Transform this simple idea into a production-grade professional prompt for mode "${mode}":\n\nIdea: ${idea}`
              }
            ]
          }
        ],
        systemInstruction:
          'You are an elite AI Prompt Engineer. Populate every field with rich, actionable, domain-appropriate specifications. If a visual field like lighting or cameraMovement is less applicable to Coding/Research, adapt it to architecture/framing/tone.',
        responseSchema: schema
      });

      setStructured(JSON.parse(text));
      trackUsage();
      showToast('Professional prompt generated', 'success');
    } catch (err) {
      setError(err.message || 'Failed to generate prompt.');
    } finally {
      setLoading(false);
    }
  };

  const updateField = (field, value) => {
    setStructured((prev) => (prev ? { ...prev, [field]: value } : null));
  };

  return (
    <div className="max-w-5xl mx-auto p-4 sm:p-6 space-y-6">
      <div
        className={`rounded-2xl p-5 sm:p-6 border space-y-4 ${
          isDark ? 'bg-[#111520] border-white/10' : 'bg-white border-slate-200 shadow-sm'
        }`}
      >
        <div className="flex flex-wrap gap-2">
          {PROMPT_MODES.map((m) => (
            <button
              key={m}
              onClick={() => setMode(m)}
              className={`px-3.5 py-1.5 rounded-xl text-xs font-semibold border transition-colors ${
                mode === m
                  ? 'bg-indigo-600 border-indigo-500 text-white'
                  : isDark
                  ? 'bg-white/5 border-white/10 text-slate-300 hover:bg-white/10'
                  : 'bg-slate-100 border-slate-200 text-slate-700'
              }`}
            >
              {m}
            </button>
          ))}
        </div>

        <div className="flex flex-col sm:flex-row gap-3">
          <input
            type="text"
            value={idea}
            onChange={(e) => setIdea(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && generateProfessionalPrompt()}
            placeholder='Enter a simple idea, e.g. "Make a futuristic city video"'
            className={`flex-1 px-4 py-3 rounded-xl border text-sm outline-none ${
              isDark ? 'bg-[#090B10] border-white/15 focus:border-indigo-500' : 'bg-slate-50 border-slate-300'
            }`}
          />
          <button
            onClick={generateProfessionalPrompt}
            disabled={loading || !idea.trim()}
            className="px-6 py-3 rounded-xl font-semibold text-sm text-white bg-gradient-to-r from-indigo-600 to-cyan-600 disabled:opacity-40 flex items-center justify-center gap-2 shrink-0"
          >
            {loading ? <Loader2 className="w-4 h-4 animate-spin" /> : <Wand2 className="w-4 h-4" />}
            <span>Craft Prompt</span>
          </button>
        </div>
      </div>

      {error && (
        <div className="p-4 rounded-xl border border-rose-500/40 bg-rose-500/10 text-sm text-rose-300">{error}</div>
      )}

      {structured && (
        <div
          className={`rounded-2xl p-5 sm:p-6 border space-y-5 ${
            isDark ? 'bg-[#111520] border-white/10' : 'bg-white border-slate-200 shadow-sm'
          }`}
        >
          {/* Master Prompt */}
          <div>
            <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
              <label className="text-xs font-bold uppercase tracking-wider text-cyan-400">
                Assembled Master Prompt (Editable)
              </label>
              <div className="flex flex-wrap gap-2">
                <button
                  onClick={() => {
                    navigator.clipboard.writeText(structured.masterPrompt);
                    showToast('Full prompt copied', 'success');
                  }}
                  className="px-3 py-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-medium flex items-center gap-1.5"
                >
                  <Copy className="w-3.5 h-3.5" /> Copy Full Prompt
                </button>
                <button
                  onClick={() => onSendToImage(structured.masterPrompt)}
                  className={`px-3 py-1.5 rounded-lg text-xs font-medium border flex items-center gap-1 ${
                    isDark ? 'border-white/15 hover:bg-white/10' : 'border-slate-200 hover:bg-slate-100'
                  }`}
                >
                  <ImageIcon className="w-3.5 h-3.5 text-cyan-400" /> Use in Image Gen
                </button>
                <button
                  onClick={() => onSendToVideo(structured.masterPrompt)}
                  className={`px-3 py-1.5 rounded-lg text-xs font-medium border flex items-center gap-1 ${
                    isDark ? 'border-white/15 hover:bg-white/10' : 'border-slate-200 hover:bg-slate-100'
                  }`}
                >
                  <Video className="w-3.5 h-3.5 text-violet-400" /> Use in Video Gen
                </button>
              </div>
            </div>
            <textarea
              rows={4}
              value={structured.masterPrompt}
              onChange={(e) => updateField('masterPrompt', e.target.value)}
              className={`w-full p-3.5 rounded-xl border text-sm outline-none ${
                isDark ? 'bg-[#090B10] border-cyan-500/30' : 'bg-slate-50 border-indigo-300'
              }`}
            />
          </div>

          {/* Breakdown Fields */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {[
              ['subject', 'Subject'],
              ['environment', 'Environment'],
              ['composition', 'Composition'],
              ['lighting', 'Lighting'],
              ['cameraMovement', 'Camera Movement'],
              ['style', 'Style'],
              ['details', 'Fine Details'],
              ['negativePrompt', 'Negative Prompt'],
              ['aspectRatio', 'Aspect Ratio / Format'],
              ['outputInstructions', 'Output-Specific Instructions']
            ].map(([key, label]) => (
              <div key={key}>
                <label className="block text-[11px] font-semibold uppercase tracking-wider text-slate-400 mb-1">
                  {label}
                </label>
                <textarea
                  rows={2}
                  value={structured[key] || ''}
                  onChange={(e) => updateField(key, e.target.value)}
                  className={`w-full p-2.5 rounded-xl border text-xs outline-none ${
                    isDark ? 'bg-[#090B10] border-white/10' : 'bg-slate-50 border-slate-200'
                  }`}
                />
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

// ============================================================================
// MODULE 6: FILE & DOCUMENT ANALYSIS (PDF, TXT, MD, CSV, IMAGES)
// ============================================================================
function DocumentAnalysisModule({ isDark, trackUsage, showToast }) {
  const [fileData, setFileData] = useState(null);
  const [qaHistory, setQaHistory] = useState([]);
  const [question, setQuestion] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const fileInputRef = useRef(null);

  const handleFileSelect = async (file) => {
    if (!file) return;
    setError(null);
    setQaHistory([]);
    try {
      if (file.type === 'application/pdf' || file.type.startsWith('image/')) {
        const { base64, dataUrl } = await fileToBase64(file);
        setFileData({
          name: file.name,
          type: file.type,
          size: `${(file.size / 1024).toFixed(1)} KB`,
          base64,
          previewUrl: file.type.startsWith('image/') ? dataUrl : null
        });
      } else {
        const text = await fileToText(file);
        setFileData({
          name: file.name,
          type: file.type || 'text/plain',
          size: `${(file.size / 1024).toFixed(1)} KB`,
          textContent: text.slice(0, 80000)
        });
      }
      showToast(`Loaded ${file.name}`, 'success');
    } catch (err) {
      setError('Could not read the selected file.');
    }
  };

  const askDocument = async (promptText) => {
    if (!fileData || !promptText.trim() || loading) return;
    setLoading(true);
    setError(null);

    const userEntry = { role: 'user', text: promptText.trim() };
    const nextHistory = [...qaHistory, userEntry];
    setQaHistory(nextHistory);
    setQuestion('');

    try {
      const firstTurnParts = [{ text: `Document Name: ${fileData.name}\n\nInstruction: ${promptText.trim()}` }];
      if (fileData.base64) {
        firstTurnParts.push({
          inlineData: { mimeType: fileData.type, data: fileData.base64 }
        });
      } else if (fileData.textContent) {
        firstTurnParts.push({ text: `\n\n--- DOCUMENT CONTENT ---\n${fileData.textContent}` });
      }

      const contents = [
        { role: 'user', parts: firstTurnParts },
        ...qaHistory.map((m) => ({
          role: m.role === 'user' ? 'user' : 'model',
          parts: [{ text: m.text }]
        }))
      ];

      if (qaHistory.length > 0) {
        contents.push({ role: 'user', parts: [{ text: promptText.trim() }] });
      }

      const { text } = await callGeminiText({
        contents,
        systemInstruction:
          'You are NEXORA Document & PDF Intelligence. Answer strictly based on the uploaded file, citing sections or details accurately in clean Markdown.'
      });

      setQaHistory([...nextHistory, { role: 'assistant', text }]);
      trackUsage();
    } catch (err) {
      setError(err.message || 'Document analysis failed.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="max-w-5xl mx-auto p-4 sm:p-6 space-y-6">
      {/* Upload Dropzone */}
      <div
        onDragOver={(e) => e.preventDefault()}
        onDrop={(e) => {
          e.preventDefault();
          handleFileSelect(e.dataTransfer.files?.[0]);
        }}
        className={`rounded-2xl p-6 border-2 border-dashed text-center transition-colors ${
          isDark
            ? 'bg-[#111520] border-white/15 hover:border-cyan-400/60'
            : 'bg-white border-slate-300 hover:border-indigo-400'
        }`}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept=".pdf,.txt,.md,.csv,.json,image/*"
          onChange={(e) => handleFileSelect(e.target.files?.[0])}
          className="hidden"
        />
        <Upload className="w-10 h-10 mx-auto mb-3 text-cyan-400" />
        <h3 className="text-base font-bold">Upload PDF, Text, Markdown, CSV, or Image</h3>
        <p className="text-xs text-slate-400 mt-1 mb-4">
          Files are analyzed directly using Gemini Multimodal Intelligence.
        </p>
        <button
          onClick={() => fileInputRef.current?.click()}
          className="px-5 py-2.5 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-semibold"
        >
          Choose File
        </button>

        {fileData && (
          <div className="mt-5 inline-flex items-center gap-3 px-4 py-2 rounded-xl bg-emerald-500/15 border border-emerald-500/30 text-xs text-emerald-300">
            <FileText className="w-4 h-4" />
            <span className="font-semibold">{fileData.name}</span>
            <span className="opacity-75">({fileData.size})</span>
          </div>
        )}
      </div>

      {/* Quick Actions */}
      {fileData && (
        <div className="space-y-4">
          <div className="flex flex-wrap gap-2">
            {[
              { label: 'Summarize Document', prompt: 'Provide a comprehensive executive summary of this document.' },
              { label: 'Extract Key Points', prompt: 'Extract the most important facts, figures, and key takeaways as bullet points.' },
              { label: 'Generate Study Notes', prompt: 'Create structured study notes with headings, definitions, and review questions.' },
              { label: 'Explain Difficult Sections', prompt: 'Identify the most complex or technical sections in this document and explain them simply.' }
            ].map((act) => (
              <button
                key={act.label}
                disabled={loading}
                onClick={() => askDocument(act.prompt)}
                className={`px-3.5 py-2 rounded-xl text-xs font-semibold border transition-colors ${
                  isDark
                    ? 'bg-indigo-500/15 border-indigo-500/30 text-indigo-200 hover:bg-indigo-500/25'
                    : 'bg-indigo-50 border-indigo-200 text-indigo-700 hover:bg-indigo-100'
                }`}
              >
                {act.label}
              </button>
            ))}
          </div>

          {error && (
            <div className="p-3 rounded-xl border border-rose-500/40 bg-rose-500/10 text-xs text-rose-300">{error}</div>
          )}

          {/* Q&A Output */}
          <div
            className={`rounded-2xl p-5 border space-y-4 ${
              isDark ? 'bg-[#111520] border-white/10' : 'bg-white border-slate-200 shadow-sm'
            }`}
          >
            {qaHistory.length === 0 ? (
              <p className="text-xs text-slate-400 text-center py-6">
                Click a quick action above or ask any question about <strong>{fileData.name}</strong>.
              </p>
            ) : (
              <div className="space-y-4 max-h-[460px] overflow-y-auto pr-1">
                {qaHistory.map((m, idx) => (
                  <div
                    key={idx}
                    className={`p-4 rounded-xl ${
                      m.role === 'user'
                        ? 'bg-indigo-600 text-white ml-8'
                        : isDark
                        ? 'bg-[#090B10] border border-white/10 mr-4'
                        : 'bg-slate-50 border border-slate-200 mr-4'
                    }`}
                  >
                    {m.role === 'assistant' ? (
                      <MarkdownRenderer content={m.text} isDark={isDark} />
                    ) : (
                      <div className="text-sm">{m.text}</div>
                    )}
                  </div>
                ))}
                {loading && (
                  <div className="flex items-center gap-2 text-xs text-cyan-400">
                    <Loader2 className="w-4 h-4 animate-spin" /> Analyzing document...
                  </div>
                )}
              </div>
            )}

            <div className="flex gap-2 pt-2 border-t border-white/10">
              <input
                type="text"
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                onKeyDown={(e) => e.key === 'Enter' && askDocument(question)}
                placeholder="Ask a specific question about this file..."
                className={`flex-1 px-4 py-2.5 rounded-xl border text-sm outline-none ${
                  isDark ? 'bg-[#090B10] border-white/15' : 'bg-slate-50 border-slate-300'
                }`}
              />
              <button
                onClick={() => askDocument(question)}
                disabled={loading || !question.trim()}
                className="px-5 py-2.5 rounded-xl bg-gradient-to-r from-indigo-600 to-cyan-600 text-white text-xs font-semibold disabled:opacity-40"
              >
                Ask AI
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

// ============================================================================
// MODULE 7: AI TOOLS HUB + 4 DEDICATED SPECIALIZED TOOLS
// ============================================================================
function ToolsHubModule({ isDark, onSelectTool }) {
  const tools = [
    { id: 'chat', name: 'AI Chat', desc: 'Multi-turn conversational assistant in English & Hindi.', icon: MessageSquare, color: 'from-indigo-500 to-blue-500' },
    { id: 'research', name: 'Deep Research', desc: '5-stage web-grounded investigation with verified citations.', icon: Search, color: 'from-cyan-500 to-teal-500' },
    { id: 'image', name: 'Image Generator', desc: 'Create HD artwork with styles, ratios & reference images.', icon: ImageIcon, color: 'from-fuchsia-500 to-purple-600' },
    { id: 'video', name: 'Video Generator', desc: 'Text/Image-to-Video studio with real backend job polling.', icon: Video, color: 'from-rose-500 to-orange-500' },
    { id: 'prompt', name: 'Prompt Studio', desc: 'Transform simple ideas into expert multi-field prompts.', icon: Wand2, color: 'from-violet-500 to-indigo-500' },
    { id: 'documents', name: 'PDF Assistant', desc: 'Analyze PDFs, text files, and images with instant Q&A.', icon: FileText, color: 'from-emerald-500 to-cyan-500' },
    { id: 'coding', name: 'Coding Assistant', desc: 'Generate, debug, explain & refactor code across languages.', icon: Code2, color: 'from-sky-500 to-indigo-600' },
    { id: 'story', name: 'Story Writer', desc: 'Craft immersive stories & scripts in English or Hindi.', icon: BookOpen, color: 'from-amber-500 to-rose-500' },
    { id: 'summarizer', name: 'Summarizer', desc: 'Condense long articles into bullets, ELI5, or takeaways.', icon: AlignLeft, color: 'from-teal-500 to-emerald-500' },
    { id: 'translator', name: 'Translator', desc: 'Accurate neural translation with tone & language control.', icon: Languages, color: 'from-blue-500 to-cyan-500' }
  ];

  return (
    <div className="max-w-6xl mx-auto p-4 sm:p-6">
      <div className="mb-6">
        <h2 className="text-xl font-bold">NEXORA AI Tools Hub</h2>
        <p className="text-xs sm:text-sm text-slate-400 mt-1">
          10 specialized intelligent workspaces — every tool opens a full functional interface.
        </p>
      </div>
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
        {tools.map((t) => {
          const Icon = t.icon;
          return (
            <button
              key={t.id}
              onClick={() => onSelectTool(t.id)}
              className={`group text-left p-5 rounded-2xl border transition-all hover:-translate-y-0.5 ${
                isDark
                  ? 'bg-[#111520] border-white/10 hover:border-indigo-500/50'
                  : 'bg-white border-slate-200 hover:border-indigo-400 shadow-sm'
              }`}
            >
              <div className="flex items-center justify-between mb-3">
                <div className={`p-2.5 rounded-xl bg-gradient-to-br ${t.color} text-white shadow-md`}>
                  <Icon className="w-5 h-5" />
                </div>
                <ArrowRight className="w-4 h-4 text-slate-400 group-hover:text-cyan-400 group-hover:translate-x-1 transition-all" />
              </div>
              <h3 className="font-bold text-base mb-1">{t.name}</h3>
              <p className="text-xs text-slate-400 leading-relaxed">{t.desc}</p>
            </button>
          );
        })}
      </div>
    </div>
  );
}

// --- Coding Assistant ---
function CodingAssistantModule({ isDark, onBack, trackUsage, showToast }) {
  const [language, setLanguage] = useState('JavaScript / TypeScript');
  const [mode, setMode] = useState('Generate');
  const [input, setInput] = useState('');
  const [output, setOutput] = useState('');
  const [loading, setLoading] = useState(false);

  const runCodeTask = async () => {
    if (!input.trim() || loading) return;
    setLoading(true);
    try {
      const { text } = await callGeminiText({
        contents: [
          {
            role: 'user',
            parts: [{ text: `Task Mode: ${mode}\nTarget Language: ${language}\n\nRequest / Code:\n${input}` }]
          }
        ],
        systemInstruction:
          'You are a Principal Software Engineer. Provide clean, production-ready code with clear explanations and fenced code blocks.'
      });
      setOutput(text);
      trackUsage();
    } catch (err) {
      showToast(err.message || 'Coding assistant failed', 'error');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="max-w-5xl mx-auto p-4 sm:p-6 space-y-5">
      <button onClick={onBack} className="text-xs text-cyan-400 hover:underline">← Back to Tools Hub</button>
      <div className={`rounded-2xl p-5 border space-y-4 ${isDark ? 'bg-[#111520] border-white/10' : 'bg-white border-slate-200'}`}>
        <div className="flex flex-wrap gap-3">
          <select
            value={language}
            onChange={(e) => setLanguage(e.target.value)}
            className={`px-3 py-2 rounded-xl border text-xs font-medium ${isDark ? 'bg-[#090B10] border-white/15' : 'bg-slate-50 border-slate-300'}`}
          >
            {['JavaScript / TypeScript', 'Python', 'Java', 'Kotlin (Android)', 'C++', 'Go', 'Rust', 'SQL', 'HTML / CSS'].map((l) => (
              <option key={l} value={l}>{l}</option>
            ))}
          </select>
          <div className="flex flex-wrap gap-1.5">
            {['Generate', 'Debug', 'Explain', 'Refactor', 'Optimize'].map((m) => (
              <button
                key={m}
                onClick={() => setMode(m)}
                className={`px-3 py-1.5 rounded-xl text-xs font-semibold border ${
                  mode === m ? 'bg-indigo-600 border-indigo-500 text-white' : isDark ? 'bg-white/5 border-white/10' : 'bg-slate-100 border-slate-200'
                }`}
              >
                {m}
              </button>
            ))}
          </div>
        </div>
        <textarea
          rows={6}
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Describe the feature to build or paste your code to debug/refactor..."
          className={`w-full p-3.5 rounded-xl border font-mono text-xs sm:text-sm outline-none ${
            isDark ? 'bg-[#090B10] border-white/15' : 'bg-slate-50 border-slate-300'
          }`}
        />
        <button
          onClick={runCodeTask}
          disabled={loading || !input.trim()}
          className="px-6 py-2.5 rounded-xl bg-gradient-to-r from-indigo-600 to-cyan-600 text-white text-sm font-semibold flex items-center gap-2 disabled:opacity-40"
        >
          {loading ? <Loader2 className="w-4 h-4 animate-spin" /> : <Code2 className="w-4 h-4" />}
          <span>{loading ? 'Processing...' : `${mode} Code`}</span>
        </button>
      </div>
      {output && (
        <div className={`rounded-2xl p-5 border ${isDark ? 'bg-[#111520] border-white/10' : 'bg-white border-slate-200'}`}>
          <MarkdownRenderer content={output} isDark={isDark} />
        </div>
      )}
    </div>
  );
}

// --- Story Writer ---
function StoryWriterModule({ isDark, onBack, trackUsage, showToast }) {
  const [genre, setGenre] = useState('Sci-Fi');
  const [tone, setTone] = useState('Cinematic');
  const [length, setLength] = useState('Medium');
  const [language, setLanguage] = useState('English');
  const [premise, setPremise] = useState('');
  const [story, setStory] = useState('');
  const [loading, setLoading] = useState(false);

  const writeStory = async () => {
    if (!premise.trim() || loading) return;
    setLoading(true);
    try {
      const { text } = await callGeminiText({
        contents: [
          {
            role: 'user',
            parts: [
              {
                text: `Write a ${length.toLowerCase()} ${genre} story in ${language} with a ${tone} tone based on this premise:\n\n${premise}`
              }
            ]
          }
        ],
        systemInstruction: 'You are an award-winning novelist and screenwriter. Craft engaging characters, vivid imagery, and a compelling narrative arc.'
      });
      setStory(text);
      trackUsage();
    } catch (err) {
      showToast(err.message || 'Story generation failed', 'error');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="max-w-5xl mx-auto p-4 sm:p-6 space-y-5">
      <button onClick={onBack} className="text-xs text-cyan-400 hover:underline">← Back to Tools Hub</button>
      <div className={`rounded-2xl p-5 border space-y-4 ${isDark ? 'bg-[#111520] border-white/10' : 'bg-white border-slate-200'}`}>
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
          {[
            ['Genre', genre, setGenre, ['Sci-Fi', 'Fantasy', 'Thriller', 'Romance', 'Mystery', 'Historical', 'Horror']],
            ['Tone', tone, setTone, ['Cinematic', 'Emotional', 'Humorous', 'Dark', 'Inspirational']],
            ['Length', length, setLength, ['Short', 'Medium', 'Detailed']],
            ['Language', language, setLanguage, ['English', 'Hindi', 'Hinglish']]
          ].map(([label, val, setter, opts]) => (
            <div key={label}>
              <label className="block text-[11px] uppercase text-slate-400 font-semibold mb-1">{label}</label>
              <select
                value={val}
                onChange={(e) => setter(e.target.value)}
                className={`w-full px-3 py-2 rounded-xl border text-xs ${isDark ? 'bg-[#090B10] border-white/15' : 'bg-slate-50 border-slate-300'}`}
              >
                {opts.map((o) => <option key={o} value={o}>{o}</option>)}
              </select>
            </div>
          ))}
        </div>
        <textarea
          rows={4}
          value={premise}
          onChange={(e) => setPremise(e.target.value)}
          placeholder="Enter your story idea, characters, or setting..."
          className={`w-full p-3.5 rounded-xl border text-sm outline-none ${isDark ? 'bg-[#090B10] border-white/15' : 'bg-slate-50 border-slate-300'}`}
        />
        <button
          onClick={writeStory}
          disabled={loading || !premise.trim()}
          className="px-6 py-2.5 rounded-xl bg-gradient-to-r from-amber-500 to-rose-600 text-white text-sm font-semibold flex items-center gap-2 disabled:opacity-40"
        >
          {loading ? <Loader2 className="w-4 h-4 animate-spin" /> : <BookOpen className="w-4 h-4" />}
          <span>{loading ? 'Writing Story...' : 'Generate Story'}</span>
        </button>
      </div>
      {story && (
        <div className={`rounded-2xl p-6 border space-y-4 ${isDark ? 'bg-[#111520] border-white/10' : 'bg-white border-slate-200'}`}>
          <div className="flex justify-end gap-2">
            <button
              onClick={() => {
                navigator.clipboard.writeText(story);
                showToast('Story copied');
              }}
              className="px-3 py-1.5 rounded-lg bg-white/10 text-xs flex items-center gap-1"
            >
              <Copy className="w-3.5 h-3.5" /> Copy
            </button>
            <button
              onClick={() => downloadTextFile(`nexora-story-${Date.now()}.md`, story)}
              className="px-3 py-1.5 rounded-lg bg-indigo-600 text-white text-xs flex items-center gap-1"
            >
              <Download className="w-3.5 h-3.5" /> Save .MD
            </button>
          </div>
          <MarkdownRenderer content={story} isDark={isDark} />
        </div>
      )}
    </div>
  );
}

// --- Summarizer ---
function SummarizerModule({ isDark, onBack, trackUsage, showToast }) {
  const [format, setFormat] = useState('Bullet Points');
  const [textInput, setTextInput] = useState('');
  const [summary, setSummary] = useState('');
  const [loading, setLoading] = useState(false);

  const runSummary = async () => {
    if (!textInput.trim() || loading) return;
    setLoading(true);
    try {
      const { text } = await callGeminiText({
        contents: [
          {
            role: 'user',
            parts: [{ text: `Summarize the following text in "${format}" format:\n\n${textInput}` }]
          }
        ]
      });
      setSummary(text);
      trackUsage();
    } catch (err) {
      showToast(err.message || 'Summarization failed', 'error');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="max-w-5xl mx-auto p-4 sm:p-6 space-y-5">
      <button onClick={onBack} className="text-xs text-cyan-400 hover:underline">← Back to Tools Hub</button>
      <div className={`rounded-2xl p-5 border space-y-4 ${isDark ? 'bg-[#111520] border-white/10' : 'bg-white border-slate-200'}`}>
        <div className="flex flex-wrap gap-2">
          {['Bullet Points', 'Executive Summary', 'ELI5 (Explain Simply)', 'Key Takeaways & Action Items'].map((f) => (
            <button
              key={f}
              onClick={() => setFormat(f)}
              className={`px-3 py-1.5 rounded-xl text-xs font-semibold border ${
                format === f ? 'bg-indigo-600 border-indigo-500 text-white' : isDark ? 'bg-white/5 border-white/10' : 'bg-slate-100 border-slate-200'
              }`}
            >
              {f}
            </button>
          ))}
        </div>
        <textarea
          rows={6}
          value={textInput}
          onChange={(e) => setTextInput(e.target.value)}
          placeholder="Paste long text, articles, meeting notes, or essays here..."
          className={`w-full p-3.5 rounded-xl border text-sm outline-none ${isDark ? 'bg-[#090B10] border-white/15' : 'bg-slate-50 border-slate-300'}`}
        />
        <button
          onClick={runSummary}
          disabled={loading || !textInput.trim()}
          className="px-6 py-2.5 rounded-xl bg-gradient-to-r from-teal-500 to-emerald-600 text-white text-sm font-semibold flex items-center gap-2 disabled:opacity-40"
        >
          {loading ? <Loader2 className="w-4 h-4 animate-spin" /> : <AlignLeft className="w-4 h-4" />}
          <span>{loading ? 'Summarizing...' : 'Summarize'}</span>
        </button>
      </div>
      {summary && (
        <div className={`rounded-2xl p-5 border space-y-3 ${isDark ? 'bg-[#111520] border-white/10' : 'bg-white border-slate-200'}`}>
          <div className="flex justify-between items-center">
            <span className="text-xs font-bold uppercase text-emerald-400">{format}</span>
            <button
              onClick={() => {
                navigator.clipboard.writeText(summary);
                showToast('Summary copied');
              }}
              className="text-xs flex items-center gap-1 hover:text-cyan-400"
            >
              <Copy className="w-3.5 h-3.5" /> Copy
            </button>
          </div>
          <MarkdownRenderer content={summary} isDark={isDark} />
        </div>
      )}
    </div>
  );
}

// --- Translator ---
function TranslatorModule({ isDark, onBack, trackUsage, showToast }) {
  const langs = ['Auto-Detect', 'English', 'Hindi', 'Spanish', 'French', 'German', 'Japanese', 'Korean', 'Arabic', 'Bengali', 'Tamil', 'Marathi'];
  const [sourceLang, setSourceLang] = useState('Auto-Detect');
  const [targetLang, setTargetLang] = useState('Hindi');
  const [tone, setTone] = useState('Natural');
  const [sourceText, setSourceText] = useState('');
  const [translated, setTranslated] = useState('');
  const [loading, setLoading] = useState(false);

  const runTranslate = async () => {
    if (!sourceText.trim() || loading) return;
    setLoading(true);
    try {
      const { text } = await callGeminiText({
        contents: [
          {
            role: 'user',
            parts: [
              {
                text: `Translate the following text from ${sourceLang} to ${targetLang} in a ${tone} tone. Return ONLY the translated text:\n\n${sourceText}`
              }
            ]
          }
        ]
      });
      setTranslated(text.trim());
      trackUsage();
    } catch (err) {
      showToast(err.message || 'Translation failed', 'error');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="max-w-5xl mx-auto p-4 sm:p-6 space-y-5">
      <button onClick={onBack} className="text-xs text-cyan-400 hover:underline">← Back to Tools Hub</button>
      <div className={`rounded-2xl p-5 border space-y-4 ${isDark ? 'bg-[#111520] border-white/10' : 'bg-white border-slate-200'}`}>
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
          <select
            value={sourceLang}
            onChange={(e) => setSourceLang(e.target.value)}
            className={`px-3 py-2 rounded-xl border text-xs ${isDark ? 'bg-[#090B10] border-white/15' : 'bg-slate-50 border-slate-300'}`}
          >
            {langs.map((l) => <option key={l} value={l}>From: {l}</option>)}
          </select>
          <select
            value={targetLang}
            onChange={(e) => setTargetLang(e.target.value)}
            className={`px-3 py-2 rounded-xl border text-xs ${isDark ? 'bg-[#090B10] border-white/15' : 'bg-slate-50 border-slate-300'}`}
          >
            {langs.filter((l) => l !== 'Auto-Detect').map((l) => <option key={l} value={l}>To: {l}</option>)}
          </select>
          <select
            value={tone}
            onChange={(e) => setTone(e.target.value)}
            className={`px-3 py-2 rounded-xl border text-xs ${isDark ? 'bg-[#090B10] border-white/15' : 'bg-slate-50 border-slate-300'}`}
          >
            {['Natural', 'Formal', 'Casual', 'Technical'].map((t) => <option key={t} value={t}>Tone: {t}</option>)}
          </select>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <textarea
            rows={6}
            value={sourceText}
            onChange={(e) => setSourceText(e.target.value)}
            placeholder="Enter text to translate..."
            className={`w-full p-3.5 rounded-xl border text-sm outline-none ${isDark ? 'bg-[#090B10] border-white/15' : 'bg-slate-50 border-slate-300'}`}
          />
          <div className={`p-3.5 rounded-xl border text-sm min-h-[150px] flex flex-col justify-between ${isDark ? 'bg-[#090B10] border-white/10' : 'bg-slate-50 border-slate-200'}`}>
            <div className="whitespace-pre-wrap">{translated || <span className="text-slate-500">Translation will appear here...</span>}</div>
            {translated && (
              <div className="flex justify-end mt-2">
                <button
                  onClick={() => {
                    navigator.clipboard.writeText(translated);
                    showToast('Translation copied');
                  }}
                  className="text-xs text-cyan-400 flex items-center gap-1"
                >
                  <Copy className="w-3.5 h-3.5" /> Copy
                </button>
              </div>
            )}
          </div>
        </div>

        <button
          onClick={runTranslate}
          disabled={loading || !sourceText.trim()}
          className="px-6 py-2.5 rounded-xl bg-gradient-to-r from-blue-600 to-cyan-600 text-white text-sm font-semibold flex items-center gap-2 disabled:opacity-40"
        >
          {loading ? <Loader2 className="w-4 h-4 animate-spin" /> : <Languages className="w-4 h-4" />}
          <span>{loading ? 'Translating...' : 'Translate Now'}</span>
        </button>
      </div>
    </div>
  );
}

// ============================================================================
// MODULE 8: SETTINGS & PROFILE
// ============================================================================
function SettingsModule({
  isDark,
  settings,
  usage,
  user,
  onUpdateSettings,
  onClearHistory,
  onOpenInstallGuide,
  showToast
}) {
  const [backendUrl, setBackendUrl] = useState(settings.backendUrl || '');
  const [testing, setTesting] = useState(false);

  const testBackend = async () => {
    if (!backendUrl.trim()) {
      showToast('Enter a Backend Server URL first', 'error');
      return;
    }
    setTesting(true);
    try {
      const cleanUrl = backendUrl.replace(/\/$/, '');
      const res = await fetch(`${cleanUrl}/api/health`);
      if (res.ok) {
        onUpdateSettings({ backendUrl: cleanUrl });
        showToast('Backend connected and healthy!', 'success');
      } else {
        throw new Error(`HTTP ${res.status}`);
      }
    } catch (err) {
      showToast(`Could not reach backend (${err.message})`, 'error');
    } finally {
      setTesting(false);
    }
  };

  return (
    <div className="max-w-4xl mx-auto p-4 sm:p-6 space-y-6">
      {/* Usage Stats */}
      <div className={`rounded-2xl p-5 border ${isDark ? 'bg-[#111520] border-white/10' : 'bg-white border-slate-200'}`}>
        <h3 className="text-sm font-bold uppercase tracking-wider mb-4 flex items-center gap-2">
          <Cpu className="w-4 h-4 text-cyan-400" /> API Usage & Session Profile
        </h3>
        <div className="grid grid-cols-2 sm:grid-cols-5 gap-3 mb-4">
          {[
            ['Total Calls', usage.totalRequests],
            ['Chat Replies', usage.chatMessages],
            ['Images', usage.imagesGenerated],
            ['Research', usage.researchReports],
            ['Tools Used', usage.toolsUsed]
          ].map(([label, val]) => (
            <div key={label} className={`p-3 rounded-xl border ${isDark ? 'bg-[#090B10] border-white/10' : 'bg-slate-50 border-slate-200'}`}>
              <div className="text-xl font-bold text-cyan-400">{val || 0}</div>
              <div className="text-[11px] text-slate-400">{label}</div>
            </div>
          ))}
        </div>
        <div className="text-xs text-slate-400 font-mono break-all">
          Session ID: {user?.uid || 'Guest Session'}
        </div>
      </div>

      {/* Preferences */}
      <div className={`rounded-2xl p-5 border space-y-4 ${isDark ? 'bg-[#111520] border-white/10' : 'bg-white border-slate-200'}`}>
        <h3 className="text-sm font-bold uppercase tracking-wider flex items-center gap-2">
          <Sliders className="w-4 h-4 text-indigo-400" /> Preferences
        </h3>
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
          <div>
            <label className="block text-xs text-slate-400 mb-1.5">Theme Appearance</label>
            <div className="grid grid-cols-2 gap-2">
              {['dark', 'light'].map((t) => (
                <button
                  key={t}
                  onClick={() => onUpdateSettings({ theme: t })}
                  className={`py-2.5 rounded-xl border text-xs font-semibold capitalize ${
                    settings.theme === t ? 'bg-indigo-600 border-indigo-500 text-white' : isDark ? 'bg-white/5 border-white/10' : 'bg-slate-100 border-slate-200'
                  }`}
                >
                  {t} Mode
                </button>
              ))}
            </div>
          </div>
          <div>
            <label className="block text-xs text-slate-400 mb-1.5">Default AI Language</label>
            <select
              value={settings.language}
              onChange={(e) => onUpdateSettings({ language: e.target.value })}
              className={`w-full px-3 py-2.5 rounded-xl border text-xs ${isDark ? 'bg-[#090B10] border-white/15' : 'bg-slate-50 border-slate-300'}`}
            >
              <option value="auto">Auto-Detect (English, Hindi & More)</option>
              <option value="en">English</option>
              <option value="hi">Hindi (हिंदी)</option>
            </select>
          </div>
        </div>
      </div>

      {/* Optional Self-Hosted Backend */}
      <div className={`rounded-2xl p-5 border space-y-3 ${isDark ? 'bg-[#111520] border-white/10' : 'bg-white border-slate-200'}`}>
        <h3 className="text-sm font-bold uppercase tracking-wider flex items-center gap-2">
          <Server className="w-4 h-4 text-cyan-400" /> Self-Hosted NEXORA Backend (Video & Custom Search)
        </h3>
        <p className="text-xs text-slate-400">
          Connect your Node.js NEXORA server to unlock server-side Video Generation (Veo/Runway) and Tavily/Serper Search.
        </p>
        <div className="flex flex-col sm:flex-row gap-2">
          <input
            type="url"
            value={backendUrl}
            onChange={(e) => setBackendUrl(e.target.value)}
            placeholder="https://your-nexora-api.onrender.com"
            className={`flex-1 px-3.5 py-2.5 rounded-xl border text-xs outline-none ${isDark ? 'bg-[#090B10] border-white/15' : 'bg-slate-50 border-slate-300'}`}
          />
          <button
            onClick={() => {
              onUpdateSettings({ backendUrl: backendUrl.trim() });
              showToast('Backend URL updated', 'success');
            }}
            className="px-4 py-2.5 rounded-xl bg-indigo-600 text-white text-xs font-semibold"
          >
            Save URL
          </button>
          <button
            onClick={testBackend}
            disabled={testing}
            className={`px-4 py-2.5 rounded-xl border text-xs font-semibold ${isDark ? 'border-white/15 hover:bg-white/10' : 'border-slate-300 hover:bg-slate-100'}`}
          >
            {testing ? 'Testing...' : 'Test Connection'}
          </button>
        </div>
      </div>

      {/* Privacy & Android Packaging */}
      <div className={`rounded-2xl p-5 border flex flex-wrap items-center justify-between gap-4 ${isDark ? 'bg-[#111520] border-white/10' : 'bg-white border-slate-200'}`}>
        <div className="flex items-center gap-3">
          <Shield className="w-5 h-5 text-emerald-400" />
          <div>
            <div className="text-sm font-bold">Privacy & Data Controls</div>
            <div className="text-xs text-slate-400">Clear stored conversation history or view Android APK build steps.</div>
          </div>
        </div>
        <div className="flex gap-2">
          <button
            onClick={onOpenInstallGuide}
            className="px-4 py-2 rounded-xl bg-cyan-600 hover:bg-cyan-500 text-white text-xs font-semibold"
          >
            Android APK Guide
          </button>
          <button
            onClick={onClearHistory}
            className="px-4 py-2 rounded-xl bg-rose-600 hover:bg-rose-500 text-white text-xs font-semibold"
          >
            Clear All Chats
          </button>
        </div>
      </div>
    </div>
  );
}

// ============================================================================
// ANDROID APK / PWA & BACKEND BUILD GUIDE MODAL
// ============================================================================
function InstallAndBackendModal({ isDark, onClose, showToast }) {
  const apkCommands = `# 1. Initialize Capacitor in your React/Vite project
npm install @capacitor/core @capacitor/cli @capacitor/android
npx cap init "NEXORA AI" "com.nexora.ai.assistant" --web-dir dist

# 2. Build production web bundle & add Android platform
npm run build
npx cap add android
npx cap sync android

# 3. Compile signed/debug Android APK
cd android && ./gradlew assembleDebug
# Output APK: android/app/build/outputs/apk/debug/app-debug.apk`;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 backdrop-blur-sm p-4">
      <div
        className={`w-full max-w-2xl max-h-[85vh] overflow-y-auto rounded-2xl p-6 border shadow-2xl space-y-4 ${
          isDark ? 'bg-[#111520] border-white/15' : 'bg-white border-slate-200'
        }`}
      >
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2.5">
            <Smartphone className="w-5 h-5 text-cyan-400" />
            <h3 className="text-lg font-bold">Installable Android App (APK) & Backend Setup</h3>
          </div>
          <button onClick={onClose} className="p-1.5 rounded-lg hover:bg-white/10">
            <X className="w-5 h-5" />
          </button>
        </div>

        <p className="text-xs text-slate-400 leading-relaxed">
          Browser sandboxes cannot compile native Android binaries directly, so NEXORA AI is designed as a
          mobile-first PWA that packages cleanly into a native Android APK using Capacitor or Trusted Web Activity (TWA).
        </p>

        <div>
          <div className="flex items-center justify-between mb-1.5">
            <span className="text-xs font-bold uppercase text-cyan-400">Android APK Build Commands (Capacitor)</span>
            <button
              onClick={() => {
                navigator.clipboard.writeText(apkCommands);
                showToast('Build commands copied', 'success');
              }}
              className="text-xs text-indigo-400 hover:underline flex items-center gap-1"
            >
              <Copy className="w-3.5 h-3.5" /> Copy
            </button>
          </div>
          <pre className="p-3.5 rounded-xl bg-[#07090E] text-slate-200 text-xs font-mono overflow-x-auto border border-white/10">
            {apkCommands}
          </pre>
        </div>

        <div className={`p-4 rounded-xl border text-xs space-y-1.5 ${isDark ? 'bg-[#090B10] border-white/10' : 'bg-slate-50 border-slate-200'}`}>
          <div className="font-bold text-indigo-400">External API Keys Needed for Optional Self-Hosted Backend:</div>
          <ul className="list-disc pl-4 space-y-1 text-slate-400">
            <li><strong>Video Generation:</strong> <code className="text-cyan-400">GEMINI_API_KEY</code> (Veo / gemini-omni-1.2-flash) or <code className="text-cyan-400">RUNWAY_API_KEY</code></li>
            <li><strong>Deep Web Search (Optional):</strong> <code className="text-cyan-400">TAVILY_API_KEY</code> or <code className="text-cyan-400">SERPER_API_KEY</code></li>
            <li><strong>Built-in Now (Zero Setup Required):</strong> AI Chat, Image Generation, Prompt Studio, File/PDF Analysis, Coding, Story Writer, Summarizer, Translator & Cloud Sync.</li>
          </ul>
        </div>
      </div>
    </div>
  );
}
