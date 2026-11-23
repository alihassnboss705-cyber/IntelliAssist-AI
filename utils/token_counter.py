
def count_conversation_tokens(client, model, chat):
    """
    Count tokens in the current Gemini conversation.
    """

    try:
        # Get complete conversation history from Gemini
        history = chat.get_history()

        # Ask Gemini to count tokens
        result = client.models.count_tokens(
            model=model,
            contents=history
        )

        return result.total_tokens

    except Exception as e:
        print(f"Token counting error: {e}")
        return None
