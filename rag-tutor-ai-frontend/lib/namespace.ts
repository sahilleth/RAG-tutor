const NAMESPACE_STORAGE_KEY = "rag-tutor-namespace";

export function getNamespace(): string {
  if (typeof window === "undefined") {
    return "";
  }

  return window.localStorage.getItem(NAMESPACE_STORAGE_KEY) || "";
}

export function createNamespace(): string {
  const created = crypto.randomUUID().replace(/-/g, "").slice(0, 24);
  window.localStorage.setItem(NAMESPACE_STORAGE_KEY, created);
  return created;
}

export function ensureNamespaceForNewLibrary(): string {
  const existing = getNamespace();
  if (existing) {
    return existing;
  }

  return createNamespace();
}

export function namespaceHeaders(): HeadersInit {
  const namespace = getNamespace();

  if (!namespace) {
    return {};
  }

  return {
    "X-RAG-Namespace": namespace,
  };
}
