import { parseApiError } from "@/lib/api/errors";
import { namespaceHeaders } from "@/lib/namespace";

export const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000";

export type CeleryTaskState =
  | "PENDING"
  | "STARTED"
  | "SUCCESS"
  | "FAILURE"
  | "RETRY"
  | "REVOKED"
  | string;

export type CeleryTaskStatus<TResult = unknown> = {
  task_id: string;
  state: CeleryTaskState;
  result?: TResult;
  error?: string;
  meta?: {
    message?: string;
    stage?: string;
    current_file?: string;
    processed_files?: number;
    total_files?: number;
    [key: string]: unknown;
  };
};

export type IngestionQueuedResponse = {
  status: string;
  task_id: string;
  message?: string;
};

export type IngestionTaskResult = {
  status?: string;
  files_processed?: string[];
  total_pages_extracted?: number;
};

export type VectorDbWarmupResponse = {
  has_embeddings?: boolean;
  total_vector_count?: number;
};

export type UploadedMaterial = {
  filename: string;
  s3_key: string;
};

export type UploadMaterialsOptions = {
  replaceLibrary?: boolean;
  onProgress?: (progress: number) => void;
};

export type UploadMaterialsResult = {
  uploaded_count: number;
  failed_count: number;
  files_uploaded: UploadedMaterial[];
  files_failed: { filename: string; error: string }[];
};

export async function fetchEmbeddingStatus() {
  const response = await fetch(`${API_BASE_URL}/api/v1/ingest/warmup`, {
    method: "POST",
    headers: namespaceHeaders(),
    cache: "no-store",
  });

  if (!response.ok) {
    throw new Error(await parseApiError(response));
  }

  const data = (await response.json()) as VectorDbWarmupResponse;
  return Boolean(data.has_embeddings);
}

export async function fetchUploadedMaterials() {
  const response = await fetch(`${API_BASE_URL}/api/v1/ingest/s3-pdfs`, {
    headers: namespaceHeaders(),
    cache: "no-store",
  });

  if (!response.ok) {
    throw new Error(await parseApiError(response));
  }

  const data = (await response.json()) as {
    files?: { filename?: string; s3_key?: string }[];
  };

  return (data.files ?? [])
    .map((file) => ({
      filename: file.filename ?? "material.pdf",
      s3_key: file.s3_key ?? file.filename ?? "",
    }))
    .filter((file) => file.s3_key);
}

export function uploadMaterials(
  files: File[],
  options: UploadMaterialsOptions = {},
): Promise<UploadMaterialsResult> {
  const { replaceLibrary = false, onProgress } = options;

  return new Promise((resolve, reject) => {
    const formData = new FormData();
    files.forEach((file) => {
      formData.append("files", file);
    });

    const xhr = new XMLHttpRequest();
    const url = `${API_BASE_URL}/api/v1/ingest/upload-multiple-pdf?replace_library=${replaceLibrary}`;

    xhr.open("POST", url);
    const headers = namespaceHeaders();
    Object.entries(headers).forEach(([key, value]) => {
      xhr.setRequestHeader(key, String(value));
    });

    xhr.upload.onprogress = (event) => {
      if (!event.lengthComputable || !onProgress) {
        return;
      }

      onProgress(Math.round((event.loaded / event.total) * 100));
    };

    xhr.onload = () => {
      let data: UploadMaterialsResult & {
        files_uploaded?: UploadedMaterial[];
        files_failed?: { filename?: string; error?: string }[];
      };

      try {
        data = JSON.parse(xhr.responseText) as typeof data;
      } catch {
        reject(new Error("Upload returned invalid JSON"));
        return;
      }

      if (xhr.status < 200 || xhr.status >= 300) {
        const detail =
          typeof (data as { detail?: unknown }).detail === "string"
            ? String((data as { detail?: string }).detail)
            : `Upload failed with status ${xhr.status}`;
        reject(new Error(detail));
        return;
      }

      resolve({
        uploaded_count: data.uploaded_count ?? data.files_uploaded?.length ?? 0,
        failed_count: data.failed_count ?? data.files_failed?.length ?? 0,
        files_uploaded: (data.files_uploaded ?? []).map((file) => ({
          filename: file.filename ?? "material.pdf",
          s3_key: file.s3_key ?? "",
        })),
        files_failed: (data.files_failed ?? []).map((file) => ({
          filename: file.filename ?? "unknown.pdf",
          error: file.error ?? "Upload failed",
        })),
      });
    };

    xhr.onerror = () => reject(new Error("Network error during upload"));
    xhr.send(formData);
  });
}

export async function startIngestion(resetDb = false) {
  const response = await fetch(
    `${API_BASE_URL}/api/v1/ingest/run-ingestion?reset_db=${resetDb}`,
    {
      method: "POST",
      headers: namespaceHeaders(),
    },
  );

  if (!response.ok) {
    throw new Error(await parseApiError(response));
  }

  const data = (await response.json()) as IngestionQueuedResponse;

  if (!data.task_id) {
    throw new Error("Training task was not created");
  }

  return data;
}

export async function fetchIngestionTaskStatus(taskId: string) {
  const response = await fetch(
    `${API_BASE_URL}/api/v1/ingest/ingestion-tasks/${taskId}`,
    {
      headers: namespaceHeaders(),
      cache: "no-store",
    },
  );

  if (!response.ok) {
    throw new Error(await parseApiError(response));
  }

  return (await response.json()) as CeleryTaskStatus<IngestionTaskResult>;
}

export async function fetchMaterialsFingerprint() {
  const headers = namespaceHeaders();
  const [pdfResponse, warmupResponse] = await Promise.all([
    fetch(`${API_BASE_URL}/api/v1/ingest/s3-pdfs`, { headers, cache: "no-store" }),
    fetch(`${API_BASE_URL}/api/v1/ingest/warmup`, {
      method: "POST",
      headers,
      cache: "no-store",
    }),
  ]);

  if (!pdfResponse.ok || !warmupResponse.ok) {
    throw new Error("Unable to build materials fingerprint");
  }

  const pdfData = (await pdfResponse.json()) as {
    files?: { filename?: string; s3_key?: string }[];
  };
  const warmupData = (await warmupResponse.json()) as VectorDbWarmupResponse;

  const fileKeys = (pdfData.files ?? [])
    .map((file) => file.s3_key || file.filename || "")
    .filter(Boolean)
    .sort();

  return `${fileKeys.join("|")}::${warmupData.total_vector_count ?? 0}`;
}
