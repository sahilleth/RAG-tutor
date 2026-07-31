"use client";

import { ChangeEvent, useEffect, useRef, useState } from "react";
import { useRouter } from "next/navigation";
import gsap from "gsap";

import { useCeleryTask } from "@/hooks/use-celery-task";
import {
  API_BASE_URL,
  fetchEmbeddingStatus,
  fetchIngestionTaskStatus,
  fetchMaterialsFingerprint,
  IngestionTaskResult,
  startIngestion,
  uploadMaterials,
} from "@/lib/api/ingestion";
import { parseApiError } from "@/lib/api/errors";
import { ensureNamespaceForNewLibrary, namespaceHeaders } from "@/lib/namespace";
import { syncChatWithMaterials } from "@/lib/chat-storage";

type StatusTone = "idle" | "working" | "success" | "error";

export default function HomeExperience() {
  const router = useRouter();
  const rootRef = useRef<HTMLElement>(null);
  const chatButtonRef = useRef<HTMLButtonElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [selectedFile, setSelectedFile] = useState<string>("");
  const [status, setStatus] = useState("");
  const [tone, setTone] = useState<StatusTone>("idle");
  const [isSubmittingTraining, setIsSubmittingTraining] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [isDeleting, setIsDeleting] = useState(false);
  const [isOpeningChat, setIsOpeningChat] = useState(false);
  const [hasEmbeddedData, setHasEmbeddedData] = useState(false);
  const [replaceLibrary, setReplaceLibrary] = useState(false);
  const [uploadProgress, setUploadProgress] = useState<number | null>(null);
  const ingestionTask = useCeleryTask<IngestionTaskResult>({
    fetchStatus: fetchIngestionTaskStatus,
    queuedMessage: "Queued — preparing to index",
    runningMessage: "Reading and indexing your PDFs",
    onSuccess: async (taskStatus) => {
      const fileCount = taskStatus.result?.files_processed?.length ?? 0;
      const pageCount = taskStatus.result?.total_pages_extracted ?? 0;

      setTone("success");
      setStatus(
        `Ready — ${fileCount} PDF${fileCount === 1 ? "" : "s"}, ${pageCount} page${pageCount === 1 ? "" : "s"}`,
      );

      await syncChatWithMaterials(await fetchMaterialsFingerprint());

      if (fileCount > 0 || pageCount > 0) {
        setHasEmbeddedData(true);
      } else {
        void refreshEmbeddedData(false);
      }
    },
    onFailure: (taskError) => {
      console.error(taskError);
      setTone("error");
      setStatus(taskError.message || "Indexing failed — please try again");
    },
  });
  const isTraining = isSubmittingTraining || ingestionTask.isActive;

  useEffect(() => {
    const ctx = gsap.context(() => {
      gsap.from("[data-animate='rise']", {
        y: 34,
        opacity: 0,
        duration: 0.8,
        ease: "power3.out",
        stagger: 0.08,
      });

      gsap.to("[data-animate='float']", {
        y: -12,
        duration: 2.2,
        ease: "sine.inOut",
        repeat: -1,
        yoyo: true,
        stagger: 0.2,
      });
    }, rootRef);

    return () => ctx.revert();
  }, []);

  useEffect(() => {
    let isMounted = true;

    async function verifyEmbeddedData() {
      try {
        const hasEmbeddings = await fetchEmbeddingStatus();

        if (isMounted) {
          setHasEmbeddedData(hasEmbeddings);
        }
      } catch (error) {
        console.warn("Unable to verify vector database status", error);

        if (isMounted) {
          setHasEmbeddedData(false);
        }
      }
    }

    verifyEmbeddedData();

    return () => {
      isMounted = false;
    };
  }, []);

  useEffect(() => {
    if (ingestionTask.isActive && ingestionTask.message) {
      setTone("working");
      setStatus(ingestionTask.message);
    }
  }, [ingestionTask.isActive, ingestionTask.message]);

  async function refreshEmbeddedData(fallback = false) {
    try {
      setHasEmbeddedData(await fetchEmbeddingStatus());
    } catch (error) {
      console.warn("Unable to refresh vector database status", error);
      setHasEmbeddedData(fallback);
    }
  }

  function handlePrimaryTutorAction() {
    if (hasEmbeddedData) {
      void handleOpenChat();
      return;
    }

    void handleTrainTutor();
  }

  async function handleOpenChat() {
    if (isOpeningChat || isDeleting) {
      return;
    }

    setIsOpeningChat(true);

    try {
      await syncChatWithMaterials(await fetchMaterialsFingerprint());
    } catch (error) {
      console.warn("Unable to sync chat with latest materials", error);
    }

    if (!rootRef.current || !chatButtonRef.current) {
      router.push("/chat");
      return;
    }

    gsap
      .timeline({
        onComplete: () => router.push("/chat"),
      })
      .to(chatButtonRef.current, {
        scale: 1.08,
        y: -8,
        duration: 0.18,
        ease: "back.out(2)",
      })
      .to(rootRef.current, {
        scale: 0.985,
        opacity: 0,
        y: -18,
        duration: 0.36,
        ease: "power2.inOut",
      });
  }

  async function handleTrainTutor() {
    if (isTraining || isDeleting) {
      return;
    }

    setIsSubmittingTraining(true);
    setTone("working");
    setStatus("Queued — preparing to index");

    try {
      const queuedTask = await startIngestion(false);
      ingestionTask.startPolling(
        queuedTask.task_id,
        queuedTask.message ?? "Queued — preparing to index",
      );
    } catch (error) {
      console.error(error);
      setTone("error");
      setStatus(
        error instanceof Error ? error.message : "Indexing failed — please try again",
      );
    } finally {
      setIsSubmittingTraining(false);
    }
  }

  async function handleMaterialChange(event: ChangeEvent<HTMLInputElement>) {
    const input = event.target;
    const files = Array.from(input.files ?? []);

    if (files.length === 0) {
      setSelectedFile("No PDF selected yet");
      return;
    }

    const selectedLabel =
      files.length === 1 ? files[0].name : `${files.length} files selected`;
    setSelectedFile(selectedLabel);

    const invalidFile = files.find(
      (file) =>
        file.type !== "application/pdf" &&
        !file.name.toLowerCase().endsWith(".pdf"),
    );

    if (invalidFile) {
      setTone("error");
      setStatus("Only PDF files are supported");
      input.value = "";
      return;
    }

    setIsUploading(true);
    setUploadProgress(0);
    setTone("working");
    setStatus(
      files.length === 1 ? "Uploading your PDF…" : "Uploading your PDFs…",
    );

    try {
      ensureNamespaceForNewLibrary();
      const data = await uploadMaterials(files, {
        replaceLibrary,
        onProgress: (progress) => setUploadProgress(progress),
      });

      const uploadedCount = data.uploaded_count;
      const failedCount = data.failed_count;

      if (uploadedCount === 1 && data.files_uploaded[0]?.filename) {
        setSelectedFile(data.files_uploaded[0].filename);
      } else {
        setSelectedFile(
          `${uploadedCount} uploaded${failedCount ? `, ${failedCount} failed` : ""}`,
        );
      }

      setTone(failedCount ? "error" : "success");
      setStatus(
        failedCount
          ? `Uploaded ${uploadedCount}, ${failedCount} failed`
          : `Uploaded ${uploadedCount} PDF${uploadedCount === 1 ? "" : "s"} — ready to index`,
      );

      if (uploadedCount > 0) {
        try {
          await syncChatWithMaterials(await fetchMaterialsFingerprint());
        } catch (error) {
          console.warn("Unable to reset chat after upload", error);
        }
      }
    } catch (error) {
      console.error(error);
      setTone("error");
      setStatus(error instanceof Error ? error.message : "Upload failed");
    } finally {
      setIsUploading(false);
      setUploadProgress(null);
      input.value = "";
    }
  }

  async function handleDeleteMaterials() {
    if (!hasEmbeddedData || isDeleting || isUploading || isTraining) {
      return;
    }

    const confirmed = window.confirm(
      "Clear your entire library? This removes all uploaded PDFs and indexed tutor data.",
    );

    if (!confirmed) {
      return;
    }

    setIsDeleting(true);
    setTone("working");
    setStatus("Clearing library…");

    try {
      const response = await fetch(`${API_BASE_URL}/api/v1/ingest/materials`, {
        method: "DELETE",
        headers: namespaceHeaders(),
      });

      if (!response.ok) {
        throw new Error(await parseApiError(response));
      }

      const data = (await response.json()) as {
        deleted_count?: number;
        failed_count?: number;
        vector_sources_deleted_count?: number;
      };

      const deletedCount = data.deleted_count ?? 0;
      const failedCount = data.failed_count ?? 0;

      setSelectedFile("No PDF selected yet");
      setTone(failedCount ? "error" : "success");
      setStatus(
        failedCount
          ? `Removed ${deletedCount}, ${failedCount} failed`
          : `Library cleared — ${deletedCount} PDF${deletedCount === 1 ? "" : "s"} removed`,
      );
      try {
        await syncChatWithMaterials(await fetchMaterialsFingerprint());
      } catch (error) {
        console.warn("Unable to reset chat after delete", error);
      }
      void refreshEmbeddedData(false);
    } catch (error) {
      console.error(error);
      setTone("error");
      setStatus(error instanceof Error ? error.message : "Delete failed");
    } finally {
      setIsDeleting(false);
    }
  }

  const statusClass = {
    idle: "bg-chalk text-ink",
    working: "bg-lemon text-ink",
    success: "bg-lemon text-ink",
    error: "bg-ink text-lemon",
  }[tone];

  const primaryTutorActionText = hasEmbeddedData
    ? "Start chatting"
    : "Build your tutor";
  const materialLabel = isTraining ? "Indexing your PDFs…" : selectedFile;

  return (
    <main
      ref={rootRef}
      className="min-h-screen overflow-hidden px-5 py-5 sm:px-8 lg:px-10"
    >
      <header
        data-animate="rise"
        className="flex items-center justify-between border-b-2 border-ink pb-4"
      >
        <p className="text-sm font-black uppercase tracking-normal">
          RAG Tutor AI
        </p>
        <p className="hidden text-sm font-bold uppercase tracking-normal sm:block">
          Your PDFs, your personal tutor
        </p>
      </header>

      <section className="grid min-h-[calc(100vh-82px)] grid-rows-[auto_1fr] gap-8 py-8 lg:grid-cols-[1.08fr_0.92fr] lg:grid-rows-1 lg:items-center lg:gap-10">
        <div className="flex flex-col justify-center">
          <p
            data-animate="rise"
            className="mb-4 w-fit border-2 border-ink bg-lemon px-3 py-1 text-xs font-black uppercase tracking-normal shadow-crisp"
          >
            Your personal study tutor
          </p>

          <h1
            data-animate="rise"
            className="max-w-5xl font-black uppercase tracking-normal"
          >
            <span className="block text-[clamp(4.5rem,14vw,12rem)] leading-[0.85]">
              RAG
            </span>
            <span className="mt-3 block w-fit bg-ink px-4 py-2 text-[clamp(4.5rem,14vw,12rem)] leading-[0.85] text-lemon shadow-crisp-sm">
              Tutor
            </span>
          </h1>

          <p
            data-animate="rise"
            className="mt-7 max-w-xl text-lg font-semibold leading-8 text-graphite sm:text-xl"
          >
            Upload your PDFs, build a tutor on your material, then ask questions
            and get answers with page citations.
          </p>
        </div>

        <div data-animate="rise" className="flex items-center">
          <section className="w-full border-2 border-ink bg-chalk p-4 shadow-crisp sm:p-6">
            <div className="mb-5 flex items-start justify-between gap-4">
              <div>
                <h2 className="text-3xl font-black uppercase leading-none sm:text-5xl">
                  Study Studio
                </h2>
                <div className="mt-3 flex flex-wrap items-center gap-2">
                  <p className="text-sm font-bold uppercase tracking-normal text-graphite">
                    <span
                      className={
                        isTraining
                          ? "inline-block text-ink motion-safe:animate-pulse"
                          : undefined
                      }
                    >
                      {materialLabel}
                    </span>
                  </p>
                  {status ? (
                    <span
                      className={`border-2 border-ink px-2 py-1 text-[0.65rem] font-black uppercase ${statusClass}`}
                    >
                      {status}
                    </span>
                  ) : null}
                </div>
              </div>
              <button
                ref={chatButtonRef}
                type="button"
                onClick={handlePrimaryTutorAction}
                disabled={isOpeningChat || isDeleting || isTraining}
                className="whitespace-nowrap border-2 border-ink bg-chalk px-3 py-2 text-xs font-black uppercase text-ink shadow-crisp-sm transition-transform hover:-translate-y-0.5 disabled:cursor-wait disabled:opacity-70 motion-safe:animate-bounce"
              >
                {isOpeningChat
                  ? "Opening chat…"
                  : isTraining
                    ? "Indexing…"
                    : primaryTutorActionText}
              </button>
            </div>

            <div className="grid gap-4 sm:grid-cols-2">
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                disabled={isUploading || isDeleting}
                className="min-h-40 border-2 border-ink bg-lemon p-5 text-left text-ink transition-transform hover:-translate-y-1 disabled:cursor-not-allowed disabled:opacity-70"
              >
                <span className="block text-sm font-black uppercase tracking-normal">
                  Step 1
                </span>
                <span className="mt-8 block text-3xl font-black uppercase leading-none">
                  {isUploading ? "Uploading…" : "Upload PDFs"}
                </span>
                {isUploading && uploadProgress !== null ? (
                  <div className="mt-4">
                    <div className="h-2 border-2 border-ink bg-paper">
                      <div
                        className="h-full bg-lemon transition-all"
                        style={{ width: `${uploadProgress}%` }}
                      />
                    </div>
                    <p className="mt-2 text-xs font-bold uppercase">
                      {uploadProgress}%
                    </p>
                  </div>
                ) : null}
              </button>

              <button
                type="button"
                onClick={handleTrainTutor}
                disabled={isTraining || isDeleting}
                className="min-h-40 border-2 border-ink bg-ink p-5 text-left text-lemon transition-transform hover:-translate-y-1 disabled:cursor-not-allowed disabled:opacity-70"
              >
                <span className="block text-sm font-black uppercase tracking-normal">
                  Step 2
                </span>
                <span className="mt-8 block text-3xl font-black uppercase leading-none">
                  {isTraining ? "Indexing…" : "Build Tutor"}
                </span>
              </button>

              <input
                ref={fileInputRef}
                type="file"
                accept=".pdf,application/pdf"
                multiple
                className="sr-only"
                onChange={handleMaterialChange}
                disabled={isUploading || isDeleting}
              />
            </div>

            <label className="mt-4 flex items-start gap-3 border-2 border-ink bg-paper px-4 py-3 text-sm font-semibold">
              <input
                type="checkbox"
                checked={replaceLibrary}
                onChange={(event) => setReplaceLibrary(event.target.checked)}
                disabled={isUploading || isDeleting || isTraining}
                className="mt-1 h-4 w-4 border-2 border-ink"
              />
              <span>
                Replace library when uploading
                <span className="mt-1 block text-xs font-bold uppercase text-graphite">
                  Remove existing PDFs before adding new ones
                </span>
              </span>
            </label>

            <div className="mt-5 grid gap-4 sm:grid-cols-3">
              {["Upload", "Index", "Ask"].map((item, index) => (
                <div
                  key={item}
                  data-animate="float"
                  className={`border-2 border-ink p-4 ${
                    index === 0
                      ? "bg-lemon"
                      : index === 1
                        ? "bg-chalk"
                        : "bg-ink text-lemon"
                  }`}
                >
                  <p className="text-xs font-black uppercase tracking-normal">
                    Step 0{index + 1}
                  </p>
                  <p className="mt-6 text-2xl font-black uppercase leading-none">
                    {item}
                  </p>
                </div>
              ))}
            </div>

            <button
              type="button"
              onClick={handleDeleteMaterials}
              disabled={
                !hasEmbeddedData || isDeleting || isUploading || isTraining
              }
              className="mt-4 min-h-14 w-full border-2 border-ink bg-ink px-5 py-3 text-left text-sm font-black uppercase tracking-normal text-lemon transition-transform hover:-translate-y-1 disabled:cursor-not-allowed disabled:opacity-70 sm:text-base"
            >
              {isDeleting ? "Clearing library…" : "Clear library"}
            </button>
          </section>
        </div>
      </section>
    </main>
  );
}
