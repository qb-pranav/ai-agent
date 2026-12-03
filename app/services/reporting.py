from app.api.schemas import TokenUsage


def merge_token_usage(first: TokenUsage, second: TokenUsage) -> TokenUsage:
    """Aggregate token usage across multiple Codex invocations."""
    input_tokens = first.input_tokens + second.input_tokens
    cached_input_tokens = first.cached_input_tokens + second.cached_input_tokens
    output_tokens = first.output_tokens + second.output_tokens
    return TokenUsage(
        input_tokens=input_tokens,
        cached_input_tokens=cached_input_tokens,
        output_tokens=output_tokens,
        total_tokens=input_tokens + output_tokens,
    )

