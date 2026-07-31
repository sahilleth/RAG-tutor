export const CHAT_DB_NAME = "rag-tutor-ai-chat";
export const CHAT_DB_VERSION = 1;
export const CHAT_STORE_NAME = "conversations";
export const CHAT_RECORD_ID = "single-chat";
export const CHAT_EXPIRY_MS = 2 * 24 * 60 * 60 * 1000;
export const MATERIALS_FINGERPRINT_KEY = "rag-tutor-materials-fingerprint";

export type SourceCitation = {
  label: string;
  source_file?: string;
  page?: number;
  score?: number;
  preview?: string;
};

export type ChatMessage = {
  id: string;
  role: "assistant" | "user";
  content: string;
  sources?: string[];
  citations?: SourceCitation[];
};

type StoredChat = {
  id: string;
  messages: ChatMessage[];
  updatedAt: number;
  expiresAt: number;
  materialsFingerprint?: string;
};

export const starterMessage: ChatMessage = {
  id: "starter",
  role: "assistant",
  content:
    "Hi! I'm your study tutor — ask me anything from the PDFs you've uploaded. I'll answer with citations from your material.",
};

function createChatExpiry() {
  return Date.now() + CHAT_EXPIRY_MS;
}

function openChatDatabase() {
  if (typeof window === "undefined" || !window.indexedDB) {
    return Promise.resolve(null);
  }

  return new Promise<IDBDatabase | null>((resolve, reject) => {
    const request = window.indexedDB.open(CHAT_DB_NAME, CHAT_DB_VERSION);

    request.onupgradeneeded = () => {
      const database = request.result;

      if (!database.objectStoreNames.contains(CHAT_STORE_NAME)) {
        database.createObjectStore(CHAT_STORE_NAME, { keyPath: "id" });
      }
    };

    request.onsuccess = () => resolve(request.result);
    request.onerror = () =>
      reject(request.error ?? new Error("Unable to open chat database"));
  });
}

function readRequest<T>(request: IDBRequest<T>) {
  return new Promise<T>((resolve, reject) => {
    request.onsuccess = () => resolve(request.result);
    request.onerror = () =>
      reject(request.error ?? new Error("IndexedDB request failed"));
  });
}

function waitForTransaction(transaction: IDBTransaction) {
  return new Promise<void>((resolve, reject) => {
    transaction.oncomplete = () => resolve();
    transaction.onerror = () =>
      reject(transaction.error ?? new Error("IndexedDB transaction failed"));
    transaction.onabort = () =>
      reject(transaction.error ?? new Error("IndexedDB transaction aborted"));
  });
}

export async function getStoredChat() {
  const database = await openChatDatabase();

  if (!database) {
    return undefined;
  }

  try {
    const transaction = database.transaction(CHAT_STORE_NAME, "readonly");
    const storedChat = await readRequest<StoredChat | undefined>(
      transaction.objectStore(CHAT_STORE_NAME).get(CHAT_RECORD_ID),
    );
    await waitForTransaction(transaction);
    return storedChat;
  } finally {
    database.close();
  }
}

export async function saveStoredChat(
  messages: ChatMessage[],
  materialsFingerprint?: string,
) {
  const database = await openChatDatabase();

  if (!database) {
    return;
  }

  try {
    const transaction = database.transaction(CHAT_STORE_NAME, "readwrite");

    transaction.objectStore(CHAT_STORE_NAME).put({
      id: CHAT_RECORD_ID,
      messages,
      updatedAt: Date.now(),
      expiresAt: createChatExpiry(),
      materialsFingerprint,
    } satisfies StoredChat);

    await waitForTransaction(transaction);
  } finally {
    database.close();
  }
}

export async function clearStoredChat() {
  const database = await openChatDatabase();

  if (!database) {
    return;
  }

  try {
    const transaction = database.transaction(CHAT_STORE_NAME, "readwrite");
    transaction.objectStore(CHAT_STORE_NAME).delete(CHAT_RECORD_ID);
    await waitForTransaction(transaction);
  } finally {
    database.close();
  }
}

export async function syncChatWithMaterials(
  currentFingerprint: string,
): Promise<boolean> {
  const cachedFingerprint = getCachedMaterialsFingerprint();
  const storedChat = await getStoredChat();
  const materialsChanged = Boolean(
    !cachedFingerprint ||
      cachedFingerprint !== currentFingerprint ||
      (storedChat &&
        shouldResetChatForFingerprint(
          storedChat.materialsFingerprint,
          currentFingerprint,
        )),
  );

  if (materialsChanged) {
    await clearStoredChat();
  }

  setCachedMaterialsFingerprint(currentFingerprint);
  return materialsChanged;
}

export function getCachedMaterialsFingerprint() {
  if (typeof window === "undefined") {
    return null;
  }

  return window.localStorage.getItem(MATERIALS_FINGERPRINT_KEY);
}

export function setCachedMaterialsFingerprint(fingerprint: string) {
  if (typeof window === "undefined") {
    return;
  }

  window.localStorage.setItem(MATERIALS_FINGERPRINT_KEY, fingerprint);
}

export function shouldResetChatForFingerprint(
  storedFingerprint: string | undefined,
  currentFingerprint: string,
) {
  if (!storedFingerprint) {
    return true;
  }

  return storedFingerprint !== currentFingerprint;
}
