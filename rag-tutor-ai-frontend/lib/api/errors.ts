export async function parseApiError(response: Response): Promise<string> {
  try {
    const data = (await response.json()) as {
      detail?: unknown;
      message?: string;
    };

    if (typeof data.message === "string" && data.message) {
      return data.message;
    }

    if (typeof data.detail === "string" && data.detail) {
      return data.detail;
    }

    if (
      data.detail &&
      typeof data.detail === "object" &&
      !Array.isArray(data.detail) &&
      "message" in data.detail &&
      typeof (data.detail as { message?: string }).message === "string"
    ) {
      return (data.detail as { message: string }).message;
    }

    if (Array.isArray(data.detail)) {
      return data.detail
        .map((item) => {
          if (typeof item === "string") {
            return item;
          }

          if (item && typeof item === "object" && "msg" in item) {
            return String((item as { msg?: string }).msg ?? item);
          }

          return JSON.stringify(item);
        })
        .join("; ");
    }

    if (data.detail) {
      return JSON.stringify(data.detail);
    }
  } catch {
    // Fall through to status-based message.
  }

  return `Request failed with status ${response.status}`;
}
