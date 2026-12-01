"""When no role is current, the fixed answers must say so and give the most recent role."""

import copy

import pytest

from askaditya.profile import MAX_WORDS, Profile
from tests.test_ask_profile import EMAIL, SECTIONS


def _ended_sections() -> list[dict]:
    sections = copy.deepcopy(SECTIONS)
    for s in sections:
        if s["section"] == "About":
            s["text"] = s["text"].replace(
                "- Now: LLM Post-Training Intern at Ethara AI (Gurugram), Feb 2026 to present: SFT.",
                "- Most recently: LLM Post-Training Intern at Ethara AI (Gurugram), Feb 2026 to Nov 2026: SFT.",
            )
        if s["section"].startswith("Experience > Ethara AI"):
            s["section"] = (
                "Experience > Ethara AI · LLM Post-Training Intern · Feb 2026 to Nov 2026 · Gurugram"
            )
            s["text"] = (
                "- Worked on post-training pipelines including SFT and RLHF.\n- Designed prompt strategies."
            )
    return sections


past = Profile(_ended_sections(), [], EMAIL)


def ask(q: str) -> str | None:
    r = past.answer(q, False)
    return r[0] if r else None


@pytest.mark.parametrize(
    "q",
    [
        "Where does Aditya work right now?",
        "Which company is he at?",
        "What is his current role?",
        "Who is his employer?",
        "Where is he working currently?",
    ],
)
def test_current_work_questions_say_no_role_now_and_name_the_last_one(q):
    a = ask(q)
    assert a and "not in a role right now" in a
    assert "Ethara AI" in a and "Nov 2026" in a and "present" not in a.lower()
    assert "open to AI / ML roles" in a
    assert len(a.split()) <= MAX_WORDS


@pytest.mark.parametrize(
    "q",
    [
        "Is he still at Ethara?",
        "Does he still work at Ethara AI?",
        "Is Aditya working at Ethara now?",
    ],
)
def test_still_at_the_last_company_is_answered_no_with_the_end_date(q):
    a = ask(q)
    assert a and a.startswith("No, that role ended in Nov 2026.")
    assert "Feb 2026 to Nov 2026" in a


def test_a_plain_question_about_the_last_role_is_not_prefixed_with_no():
    a = ask("What did he do at Ethara AI?")
    assert a and not a.startswith("No") and "Worked on post-training" in a


def test_student_answer_names_the_most_recent_role_not_a_current_one():
    a = ask("Is he a student?")
    assert a and "Yes, he is studying" in a
    assert "His most recent role was LLM Post-Training Intern at Ethara AI" in a
    assert "Alongside" not in a


def test_past_roles_list_includes_the_last_role():
    a = ask("What were his previous roles?")
    assert a and a.startswith("His past roles:")
    assert "Ethara AI" in a and "Genesis" in a


def test_before_the_last_company_lists_the_earlier_roles_only():
    a = ask("What did he do before Ethara?")
    assert a and "Genesis" in a and "15FORTEEN" in a
    assert "Ethara" not in a


def test_how_long_at_the_last_company_uses_the_end_date():
    a = ask("How long did he work at Ethara?")
    assert a and "about 9 months" in a


def test_a_role_running_to_the_present_still_counts_as_current():
    from tests.test_ask_profile import profile

    a = profile.answer("Where does Aditya work right now?", False)
    assert a and "Ethara AI" in a[0] and "not in a role" not in a[0]
