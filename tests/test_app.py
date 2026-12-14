from pathlib import Path
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def ask(at, question):
    at.text_input(key="question").set_value(question).run()
    at.button(key="ask").click().run()


def test_app_flow():
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception                      # check (a)
    ask(at, "What is the early closure fee on a two year contract?")
    assert len(at.success) == 1 and "1,500" in at.success[0].value
    # at.error and at.warning are read the same way: at.error[0].value, at.warning[0].value
    # after three questions: len(at.session_state["history"]) == 3
