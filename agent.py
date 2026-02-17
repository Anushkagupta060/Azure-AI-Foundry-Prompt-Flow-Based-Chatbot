import asyncio
import json
import os
from dotenv import load_dotenv

from agent_framework.azure import AzureOpenAIChatClient
from azure.identity import DefaultAzureCredential


# Load Environment Variables
load_dotenv()

endpoint = os.getenv("AZURE_AI_PROJECT_ENDPOINT")
model = os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT_NAME")

if not endpoint or not model:
    raise ValueError("Missing required environment variables.")


# Create Generic Assistant Agent
assistant_agent = AzureOpenAIChatClient(
    credential=DefaultAzureCredential(),
    endpoint=endpoint,
    deployment_name=model
).as_agent(
    name="Assistant",
    instructions=(
        "You are a helpful, intelligent, and professional AI assistant.\n"
        "Answer user questions clearly and accurately.\n"
        "If the question is unclear, ask for clarification.\n"
        "If you do not know the answer, say so honestly.\n"
        "Keep responses structured and easy to understand.\n"
        "Avoid hallucinating unknown facts."
    )
)


# Create Evaluator Agent
evaluator_agent = AzureOpenAIChatClient(
    credential=DefaultAzureCredential(),
    endpoint=endpoint,
    deployment_name=model
).as_agent(
    name="Evaluator",
    instructions=(
        "You are an impartial evaluator.\n\n"
        "Given a user prompt and an assistant response, assess:\n"
        "1) Relevance: How well the response addresses the user's prompt, "
        "stays on-topic, and covers key requirements. "
        "0 = unrelated; 1 = perfectly on-topic.\n"
        "2) Groundedness: Are claims accurate and logically sound based on general knowledge? "
        "0 = incorrect/hallucinated; 1 = fully correct.\n\n"
        "Return ONLY a minified JSON object like this:\n"
        "{"
        "\"relevance_score\": <float between 0 and 1>, "
        "\"groundedness_score\": <float between 0 and 1>, "
        "\"rationale\": \"<brief justification, max 80 words>\""
        "}\n\n"
        "Rules:\n"
        "- Output must be valid JSON.\n"
        "- No markdown.\n"
        "- No extra explanation.\n"
        "- Be strict and conservative in scoring."
    )
)

# Utility Functions
def _parse_eval_json(text: str) -> dict:
    """
    Safely extract JSON from model output.
    """
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            snippet = text[start:end + 1]
            return json.loads(snippet)
        raise


def _clamp_01(value):
    """
    Ensure score stays between 0 and 1.
    """
    try:
        value = float(value)
        return max(0.0, min(1.0, value))
    except Exception:
        return 0.0

# Evaluation Function
async def evaluate_relevance_and_groundedness(
    user_prompt: str,
    assistant_response: str
) -> dict:

    eval_prompt = (
        "Evaluate the following assistant response.\n\n"
        "USER PROMPT:\n<<<\n"
        f"{user_prompt}\n"
        ">>>\n\n"
        "ASSISTANT RESPONSE:\n<<<\n"
        f"{assistant_response}\n"
        ">>>\n\n"
        "Respond with JSON only."
    )

    evaluation = await evaluator_agent.run(eval_prompt)
    report_raw = evaluation.text

    data = _parse_eval_json(report_raw)

    return {
        "relevance_score": _clamp_01(data.get("relevance_score", 0.0)),
        "groundedness_score": _clamp_01(data.get("groundedness_score", 0.0)),
        "rationale": str(data.get("rationale", "")).strip()
    }

# Public Function (For Streamlit)
async def get_assistant_response(user_query: str):
    """
    Used by frontend (Streamlit).
    Returns assistant response + evaluation report.
    """

    result = await assistant_agent.run(user_query)
    assistant_answer = result.text

    eval_report = await evaluate_relevance_and_groundedness(
        user_query,
        assistant_answer
    )

    return assistant_answer, eval_report

# Standalone Testing Mode
async def main():
    user_query = "Explain what machine learning is in simple terms."

    assistant_answer, eval_report = await get_assistant_response(user_query)

    print("\n=== Assistant Response ===\n")
    print(assistant_answer)

    print("\n=== Evaluation Report ===\n")
    print(json.dumps(eval_report, indent=2))

    print("\nRelevance Score:", eval_report["relevance_score"])
    print("Groundedness Score:", eval_report["groundedness_score"])


if __name__ == "__main__":
    asyncio.run(main())
