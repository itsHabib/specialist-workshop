"""Shared Apple Silicon snapshot for the classifier and task packages."""

MODEL_ID = "lmstudio-community/granite-4.2-3b-MLX-4bit"
MODEL_REVISION = "4fe06f1699e99e288bf765ebc57f629cbca3bbfe"


def json_prompt(tokenizer, messages):
    """Request a direct answer within the structured-output token budget."""
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
