"use client";

import Link from "next/link";
import { FormEvent, useEffect, useRef, useState } from "react";

import TutorMessageContent from "@/components/tutor-message-content";
import { parseApiError } from "@/lib/api/errors";
import {
  fetchMaterialsFingerprint,
  fetchUploadedMaterials,
  type UploadedMaterial,
} from "@/lib/api/ingestion";
import { getNamespace, namespaceHeaders } from "@/lib/namespace";
import {
  clearStoredChat,
  getStoredChat,
  MATERIALS_FINGERPRINT_KEY,
  saveStoredChat,
  starterMessage,
  syncChatWithMaterials,
  type ChatMessage,
  type SourceCitation,
} from "@/lib/chat-storage";

const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000";

type TutorResponse = {
  answer: string;
  sources?: string[];
  citations?: SourceCitation[];
};

function getSourcePreview(source: string) {
  const words = source.trim().split(/\s+/);

  if (words.length <= 15) {
    return source;
  }

  return `${words.slice(0, 15).join(" ")}...`;
}

function SourcesPanel({
  sources,
  citations,
}: {
  sources?: string[];
  citations?: SourceCitation[];
}) {
  const [expandedIndex, setExpandedIndex] = useState<number | null>(null);
  const items =
    citations && citations.length > 0
      ? citations.map((citation) => ({
          key: `${citation.label}-${citation.page ?? "na"}`,
          label: citation.label,
          page: citation.page,
          score: citation.score,
          preview: citation.preview,
        }))
      : (sources ?? []).map((source) => ({
          key: source,
          label: getSourcePreview(source),
          page: undefined,
          score: undefined,
          preview: source,
        }));

  if (items.length === 0) {
    return null;
  }

  return (
    <div className="mt-4 space-y-2">
      <p className="text-xs font-black uppercase tracking-normal text-graphite">
        From your materials
      </p>
      {items.map((item, index) => {
        const isExpanded = expandedIndex === index;

        return (
          <div
            key={item.key}
            className="border-2 border-ink bg-lemon text-ink"
          >
            <button
              type="button"
              onClick={() =>
                setExpandedIndex(isExpanded ? null : index)
              }
              className="flex w-full items-center justify-between gap-3 px-3 py-2 text-left text-xs font-black uppercase"
            >
              <span className="truncate">{item.label}</span>
              <span className="shrink-0">
                {typeof item.score === "number" && item.score > 0
                  ? item.score.toFixed(2)
                  : isExpanded
                    ? "Hide"
                    : "Show"}
              </span>
            </button>
            {isExpanded ? (
              <div className="border-t-2 border-ink bg-paper px-3 py-2 text-sm font-medium leading-6">
                {typeof item.page === "number" ? (
                  <p className="text-xs font-black uppercase text-graphite">
                    Page {item.page + 1}
                  </p>
                ) : null}
                <p className="mt-1 break-words">{item.preview}</p>
              </div>
            ) : null}
          </div>
        );
      })}
    </div>
  );
}

export default function ChatPage() {
  const [messages, setMessages] = useState<ChatMessage[]>([starterMessage]);
  const [question, setQuestion] = useState("");
  const [isAsking, setIsAsking] = useState(false);
  const [hasLoadedStoredChat, setHasLoadedStoredChat] = useState(false);
  const [materialsFingerprint, setMaterialsFingerprint] = useState<string>("");
  const [materials, setMaterials] = useState<UploadedMaterial[]>([]);
  const [activeSourceFile, setActiveSourceFile] = useState<string>("");
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    let isMounted = true;

    async function hydrateStoredChat() {
      try {
        const [fingerprint, uploadedMaterials] = await Promise.all([
          fetchMaterialsFingerprint(),
          fetchUploadedMaterials(),
        ]);

        if (!isMounted) {
          return;
        }

        setMaterials(uploadedMaterials);

        const materialsChanged = await syncChatWithMaterials(fingerprint);
        setMaterialsFingerprint(fingerprint);

        if (materialsChanged) {
          setMessages([starterMessage]);
          setQuestion("");
          setActiveSourceFile("");
          return;
        }

        const storedChat = await getStoredChat();

        if (!storedChat) {
          return;
        }

        if (storedChat.expiresAt <= Date.now()) {
          await clearStoredChat();
          return;
        }

        if (storedChat.messages.length > 0) {
          setMessages(storedChat.messages);
        }
      } catch (error) {
        console.warn("Unable to restore chat from IndexedDB", error);
      } finally {
        if (isMounted) {
          setHasLoadedStoredChat(true);
        }
      }
    }

    hydrateStoredChat();

    return () => {
      isMounted = false;
    };
  }, []);

  useEffect(() => {
    function handleMaterialsChange(event: StorageEvent) {
      if (event.key !== MATERIALS_FINGERPRINT_KEY) {
        return;
      }

      setMessages([starterMessage]);
      setQuestion("");
      setMaterialsFingerprint(event.newValue ?? "");
      setActiveSourceFile("");

      void fetchUploadedMaterials()
        .then(setMaterials)
        .catch((error) => {
          console.warn("Unable to refresh materials list", error);
        });
    }

    window.addEventListener("storage", handleMaterialsChange);
    return () => window.removeEventListener("storage", handleMaterialsChange);
  }, []);

  useEffect(() => {
    const hasStudentMessage = messages.some(
      (message) => message.role === "user",
    );

    if (!hasLoadedStoredChat || !hasStudentMessage || !materialsFingerprint) {
      return;
    }

    saveStoredChat(messages, materialsFingerprint).catch((error) => {
      console.warn("Unable to persist chat in IndexedDB", error);
    });
  }, [hasLoadedStoredChat, materialsFingerprint, messages]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, isAsking]);

  async function askWithStreaming(
    trimmedQuestion: string,
    history: { role: string; content: string }[],
    assistantId: string,
  ) {
    const response = await fetch(`${API_BASE_URL}/api/v1/tutor/ask/stream`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...namespaceHeaders(),
      },
      body: JSON.stringify({
        message: trimmedQuestion,
        history,
        source_file: activeSourceFile || null,
        namespace: getNamespace() || null,
      }),
    });

    if (!response.ok || !response.body) {
      throw new Error(await parseApiError(response));
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let streamedAnswer = "";

    while (true) {
      const { done, value } = await reader.read();
      if (done) {
        break;
      }

      buffer += decoder.decode(value, { stream: true });
      const events = buffer.split("\n\n");
      buffer = events.pop() ?? "";

      for (const event of events) {
        const dataLine = event
          .split("\n")
          .find((line) => line.startsWith("data: "));

        if (!dataLine) {
          continue;
        }

        const payload = JSON.parse(dataLine.slice(6)) as {
          type: string;
          content?: string;
          answer?: string;
          sources?: string[];
          citations?: SourceCitation[];
        };

        if (payload.type === "token" && payload.content) {
          streamedAnswer += payload.content;
          setMessages((currentMessages) =>
            currentMessages.map((message) =>
              message.id === assistantId
                ? { ...message, content: streamedAnswer }
                : message,
            ),
          );
        }

        if (payload.type === "done") {
          setMessages((currentMessages) =>
            currentMessages.map((message) =>
              message.id === assistantId
                ? {
                    ...message,
                    content: payload.answer ?? streamedAnswer,
                    sources: payload.sources ?? [],
                    citations: payload.citations ?? [],
                  }
                : message,
            ),
          );
        }
      }
    }
  }

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();

    const trimmedQuestion = question.trim();
    if (!trimmedQuestion || isAsking) {
      return;
    }

    const userMessage: ChatMessage = {
      id: crypto.randomUUID(),
      role: "user",
      content: trimmedQuestion,
    };
    const assistantId = crypto.randomUUID();
    const placeholderAssistant: ChatMessage = {
      id: assistantId,
      role: "assistant",
      content: "",
    };

    setMessages((currentMessages) => [
      ...currentMessages,
      userMessage,
      placeholderAssistant,
    ]);
    setQuestion("");
    setIsAsking(true);

    try {
      const history = [...messages, userMessage]
        .filter((message) => message.id !== "starter")
        .map((message) => ({
          role: message.role,
          content: message.content,
        }));

      await askWithStreaming(trimmedQuestion, history, assistantId);
    } catch (error) {
      console.error(error);
      setMessages((currentMessages) =>
        currentMessages.map((message) =>
          message.id === assistantId
            ? {
                ...message,
                content:
                  error instanceof Error
                    ? error.message
                    : "I couldn't reach your tutor right now. Check that the backend is running and try again.",
              }
            : message,
        ),
      );
    } finally {
      setIsAsking(false);
    }
  }

  return (
    <main className="flex min-h-screen flex-col bg-paper text-ink">
      <header className="sticky top-0 z-20 border-b-2 border-ink bg-chalk/95 px-5 py-4 backdrop-blur sm:px-8">
        <div className="mx-auto flex max-w-5xl flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
          <div className="min-w-0">
            <p className="text-xs font-black uppercase tracking-normal text-graphite">
              RAG Tutor AI
            </p>
            <h1 className="text-2xl font-black uppercase leading-none sm:text-4xl">
              Ask Your Tutor
            </h1>
          </div>
          <div className="flex w-full flex-col gap-3 sm:w-auto sm:flex-row sm:items-center">
            {materials.length > 0 ? (
              <label className="flex min-w-0 flex-col gap-1 text-xs font-black uppercase">
                Focus on
                <select
                  value={activeSourceFile}
                  onChange={(event) => setActiveSourceFile(event.target.value)}
                  className="min-w-0 border-2 border-ink bg-chalk px-3 py-2 text-sm font-semibold normal-case shadow-crisp-xs"
                  disabled={isAsking}
                >
                  <option value="">All uploaded PDFs</option>
                  {materials.map((material) => (
                    <option key={material.s3_key} value={material.s3_key}>
                      {material.filename}
                    </option>
                  ))}
                </select>
              </label>
            ) : null}
            <Link
              href="/"
              className="border-2 border-ink bg-lemon px-4 py-2 text-center text-sm font-black uppercase shadow-crisp-sm transition-transform hover:-translate-y-0.5"
            >
              Back to Studio
            </Link>
          </div>
        </div>
      </header>

      <section className="mx-auto flex w-full max-w-5xl flex-1 flex-col px-5 pb-36 pt-6 sm:px-8">
        <div className="flex flex-1 flex-col gap-5">
          {messages.map((message) => {
            const isUser = message.role === "user";

            return (
              <article
                key={message.id}
                className={`flex ${isUser ? "justify-end" : "justify-start"}`}
              >
                <div
                  className={`max-w-[min(760px,100%)] min-w-0 border-2 border-ink px-5 py-4 shadow-crisp-md ${
                    isUser
                      ? "bg-ink text-lemon"
                      : "bg-chalk text-ink"
                  }`}
                >
                  {message.content ? (
                    <div className="overflow-x-auto">
                      <TutorMessageContent
                        content={message.content}
                        variant={isUser ? "user" : "assistant"}
                      />
                    </div>
                  ) : isAsking ? (
                    <div className="flex items-center gap-2" aria-label="Tutor is thinking">
                      <span className="h-2.5 w-2.5 animate-bounce rounded-full bg-ink [animation-delay:-0.2s]" />
                      <span className="h-2.5 w-2.5 animate-bounce rounded-full bg-lemon [animation-delay:-0.1s]" />
                      <span className="h-2.5 w-2.5 animate-bounce rounded-full bg-ink" />
                    </div>
                  ) : null}

                  {!isUser ? (
                    <SourcesPanel
                      sources={message.sources}
                      citations={message.citations}
                    />
                  ) : null}
                </div>
              </article>
            );
          })}

          <div ref={bottomRef} />
        </div>
      </section>

      <div className="fixed inset-x-0 bottom-0 z-30 border-t-2 border-ink bg-paper/95 px-5 py-4 backdrop-blur sm:px-8">
        <form
          onSubmit={handleSubmit}
          className="mx-auto flex max-w-5xl flex-col gap-3 sm:flex-row sm:items-end"
        >
          <label className="sr-only" htmlFor="student-question">
            Ask the tutor
          </label>
          <textarea
            id="student-question"
            value={question}
            onChange={(event) => setQuestion(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter" && !event.shiftKey) {
                event.preventDefault();
                event.currentTarget.form?.requestSubmit();
              }
            }}
            placeholder="e.g. Summarize chapter 2, or explain this concept in simple terms…"
            rows={2}
            className="max-h-40 min-h-14 w-full flex-1 resize-none border-2 border-ink bg-chalk px-4 py-3 text-base font-semibold leading-7 shadow-crisp-sm outline-none focus:ring-4 focus:ring-lemon sm:rows-1"
            disabled={isAsking}
          />
          <button
            type="submit"
            disabled={isAsking || !question.trim()}
            className="min-h-14 w-full border-2 border-ink bg-ink px-5 text-sm font-black uppercase text-lemon shadow-crisp-sm transition-transform hover:-translate-y-0.5 disabled:cursor-not-allowed disabled:opacity-50 sm:w-auto"
          >
            {isAsking ? "Thinking…" : "Ask"}
          </button>
        </form>
      </div>
    </main>
  );
}
