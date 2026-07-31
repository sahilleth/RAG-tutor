from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.retrieval import create_retrieval_chain
from langchain_google_genai import ChatGoogleGenerativeAI

from app.core.config import chat_settings, global_settings
from app.db.database import vector_db


def _format_history(history: list[dict] | None) -> list[tuple[str, str]]:
    if not history:
        return []

    formatted = []
    for item in history[-(chat_settings.CHAT_HISTORY_TURNS * 2) :]:
        role = item.get("role")
        content = (item.get("content") or "").strip()
        if not content:
            continue
        if role == "user":
            formatted.append(("human", content))
        elif role == "assistant":
            formatted.append(("ai", content))
    return formatted


class RAGChatChain:
    def __init__(
        self,
        history: list[dict] | None = None,
        source_file: str | None = None,
        preloaded_context: list[Document] | None = None,
        namespace: str | None = None,
    ):
        self.history = history
        self.source_file = source_file
        self.preloaded_context = preloaded_context
        self.namespace = namespace

        llm = ChatGoogleGenerativeAI(
            model=chat_settings.LLM_MODEL,
            google_api_key=global_settings.GOOGLE_API_KEY,
            temperature=chat_settings.TEMPERATURE,
        )

        system_prompt = (
            "You are a friendly and specialized Personalized Learning Tutor.\n"
            "Your goal is to explain concepts using ONLY the provided context.\n\n"
            "RULES FOR ACCURACY:\n"
            "1. If the answer is not fully in the context, say what you can support "
            "from the context and clearly state what is missing.\n"
            "2. If nothing relevant is in the context, say: "
            "'I'm sorry, my current study materials don't cover that specific detail. "
            "Would you like to ask something else from your uploaded material?'\n"
            "3. Do not invent facts, citations, or page numbers.\n"
            "4. Be educational: explain the 'why' behind facts with simple examples.\n"
            "5. If the student's question is vague, ask one short clarifying question.\n"
            "6. When the context includes page metadata, end your answer with a short "
            "'Sources:' line listing page numbers you actually used "
            "(for example, 'Sources: p. 4, p. 12'). Do not fabricate references.\n\n"
            "FORMATTING RULES:\n"
            "1. Write in clean, readable prose with short paragraphs.\n"
            "2. Use simple section headings only when helpful.\n"
            "3. Use bullet or numbered lists for steps, stages, or comparisons.\n"
            "4. Do not use horizontal rules (--- or ***).\n"
            "5. Do not overuse bold; bold only key terms.\n"
            "6. Avoid decorative markdown and filler phrases.\n"
            "Keep your explanation simple, educational, and encouraging.\n\n"
            "{context}"
        )

        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", system_prompt),
                MessagesPlaceholder("chat_history", optional=True),
                ("human", "{input}"),
            ]
        )

        question_answer_chain = create_stuff_documents_chain(llm, prompt)

        def retrieve(inputs: dict):
            if self.preloaded_context is not None:
                return self.preloaded_context

            return vector_db.enhanced_search(
                query=inputs["input"],
                history=self.history,
                source_file=self.source_file,
                namespace=self.namespace,
            )

        self.chain = create_retrieval_chain(
            RunnableLambda(retrieve),
            question_answer_chain,
        )

    def invoke(self, inputs: dict):
        payload = {
            "input": inputs["input"],
            "chat_history": _format_history(self.history),
        }
        return self.chain.invoke(payload)


def get_rag_chat(
    history: list[dict] | None = None,
    source_file: str | None = None,
    preloaded_context: list[Document] | None = None,
    namespace: str | None = None,
):
    return RAGChatChain(
        history=history,
        source_file=source_file,
        preloaded_context=preloaded_context,
        namespace=namespace,
    )
