"use client";

import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

type TutorMessageContentProps = {
  content: string;
  variant?: "assistant" | "user";
};

export default function TutorMessageContent({
  content,
  variant = "assistant",
}: TutorMessageContentProps) {
  const isUser = variant === "user";

  if (isUser) {
    return (
      <p className="whitespace-pre-wrap text-base font-semibold leading-7">
        {content}
      </p>
    );
  }

  return (
    <div className="tutor-markdown text-base font-semibold leading-7 text-ink">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={{
          h1: ({ children }) => (
            <h3 className="mb-3 mt-1 text-xl font-black uppercase leading-tight">
              {children}
            </h3>
          ),
          h2: ({ children }) => (
            <h3 className="mb-3 mt-4 text-lg font-black uppercase leading-tight">
              {children}
            </h3>
          ),
          h3: ({ children }) => (
            <h4 className="mb-2 mt-4 text-base font-black uppercase tracking-wide">
              {children}
            </h4>
          ),
          p: ({ children }) => (
            <p className="mb-3 last:mb-0">{children}</p>
          ),
          strong: ({ children }) => (
            <strong className="font-black">{children}</strong>
          ),
          em: ({ children }) => <em className="italic">{children}</em>,
          ul: ({ children }) => (
            <ul className="mb-3 list-disc space-y-2 pl-5">{children}</ul>
          ),
          ol: ({ children }) => (
            <ol className="mb-3 list-decimal space-y-2 pl-5">{children}</ol>
          ),
          li: ({ children }) => <li>{children}</li>,
          hr: () => <div className="my-4 border-t-2 border-ink/20" />,
          blockquote: ({ children }) => (
            <blockquote className="my-3 border-l-4 border-lemon pl-4 italic">
              {children}
            </blockquote>
          ),
          code: ({ children }) => (
            <code className="rounded bg-aqua px-1.5 py-0.5 font-mono text-sm">
              {children}
            </code>
          ),
        }}
      >
        {content}
      </ReactMarkdown>
    </div>
  );
}
