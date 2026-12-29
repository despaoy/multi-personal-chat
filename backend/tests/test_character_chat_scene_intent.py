import pytest

from services.character_chat_scene import asks_current_scene, asks_only_current_scene


@pytest.mark.parametrize("message", [
    "夜子，咱俩此刻到底走到哪一站了呀？",
    "我睁开眼。我们现在在哪儿？夜子？",
    "听见有人喊“红布定了多少米？”，我们现在在哪儿？",
    "我们现在在哪儿？现在到底在哪里？",
])
def test_scene_question_keeps_the_location_shortcut(message):
    assert asks_current_scene(message)
    assert asks_only_current_scene(message, "夜子")


@pytest.mark.parametrize("message", [
    "夜子，红布定了多少米，我们现在在哪儿？",
    "夜子，我们现在在哪儿，红布定了多少米",
    "旧约定还算数？我们现在在哪儿？",
    "现在在哪里？消息是谁告诉你的",
])
def test_scene_question_cannot_hide_another_question(message):
    assert asks_current_scene(message)
    assert not asks_only_current_scene(message, "夜子")
