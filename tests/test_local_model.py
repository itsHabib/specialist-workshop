"""The optional local backend must pin one real snapshot for all task types."""

from workshop import analytics, experiment, local_model, runtime, store, worker


def test_mlx_snapshot_is_consistent():
    for module in (analytics, experiment, local_model, runtime, store, worker):
        assert (module.MODEL_ID, module.MODEL_REVISION) == (
            "lmstudio-community/granite-4.2-3b-MLX-4bit",
            "4fe06f1699e99e288bf765ebc57f629cbca3bbfe",
        )


def test_json_prompt_requests_direct_generation():
    # Check what reaches the tokenizer. This test never loads model weights.
    messages = [{"role": "user", "content": "Choose one label."}]

    class Recorder:
        def apply_chat_template(self, incoming, **kwargs):
            assert incoming == messages
            assert kwargs == {
                "add_generation_prompt": True,
                "enable_thinking": False,
                "tokenize": False,
            }
            return "rendered"

    assert local_model.json_prompt(Recorder(), messages) == "rendered"
