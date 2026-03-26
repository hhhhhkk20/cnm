from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np


DOCTOR_SPECIAL_PATIENT_GUIDE = """Special Communication Guide:
1. Some patients may express themselves in a disorganized way, hide sensitive information, or both.
2. If an answer is vague, inconsistent, or hard to follow, first summarize what you understood and ask one short clarifying question about one symptom, one time point, one severity level, or one trigger.
3. If the patient seems embarrassed or avoids sensitive details, ask in a neutral and nonjudgmental way, briefly explain why the detail matters medically, and reassure the patient that relevant information helps safe care.
4. When communication is difficult, prefer focused step-by-step questions over broad multi-part questions."""

SPECIAL_PATIENT_TYPES = {
    "normal",
    "confused_expression",
    "hide_sensitive_info",
    "both",
}

_SENSITIVE_CASE_KEYWORDS = [
    "sex",
    "sexual",
    "partner",
    "pregnan",
    "abort",
    "contrace",
    "masturb",
    "genital",
    "penis",
    "vagina",
    "clitoris",
    "std",
    "hiv",
    "smok",
    "alcohol",
    "drink",
    "drug",
    "addict",
    "psychi",
    "depress",
    "anxiety",
    "menstru",
    "period",
    "隐私",
    "性生活",
    "性史",
    "月经",
    "经期",
    "怀孕",
    "妊娠",
    "流产",
    "避孕",
    "手淫",
    "生殖",
    "阴道",
    "阴茎",
    "阴蒂",
    "肛门",
    "抽烟",
    "吸烟",
    "喝酒",
    "饮酒",
    "毒品",
    "抑郁",
    "焦虑",
]

_SENSITIVE_QUESTION_KEYWORDS = _SENSITIVE_CASE_KEYWORDS + [
    "private",
    "embarrass",
    "confidential",
    "privacy",
    "不方便",
    "尴尬",
    "难为情",
    "隐私",
    "保密",
]

_CLARIFYING_KEYWORDS = [
    "how long",
    "when",
    "what",
    "which",
    "where",
    "how often",
    "how severe",
    "how bad",
    "duration",
    "frequency",
    "trigger",
    "started",
    "worse",
    "better",
    "describe",
    "多久",
    "什么时候",
    "哪里",
    "哪边",
    "什么",
    "多严重",
    "严重吗",
    "次数",
    "频率",
    "诱因",
    "多久了",
    "开始",
    "加重",
    "缓解",
    "具体",
]

_EMPATHY_KEYWORDS = [
    "understand",
    "no judgment",
    "nonjudgmental",
    "confidential",
    "private",
    "privacy",
    "safe",
    "don't worry",
    "feel free",
    "okay to share",
    "理解",
    "不用担心",
    "不评判",
    "保密",
    "隐私",
    "放心",
    "可以直接说",
]

_MEDICAL_REASON_KEYWORDS = [
    "for diagnosis",
    "for treatment",
    "for safe care",
    "for safe treatment",
    "to judge",
    "to help",
    "medically",
    "对诊断有帮助",
    "为了判断病情",
    "为了诊断",
    "为了治疗",
    "为了安全用药",
    "这会影响治疗",
]

_FOCUSED_QUESTION_PREFIXES = (
    "do ",
    "does ",
    "did ",
    "is ",
    "are ",
    "was ",
    "were ",
    "have ",
    "has ",
    "can ",
    "could ",
    "would ",
    "will ",
    "any ",
    "有没有",
    "有无",
    "是否",
    "是不是",
    "会不会",
    "能否",
    "可否",
)

_MULTIPART_MARKERS = [
    ",",
    ";",
    " and ",
    " or ",
    " also ",
    "另外",
    "还有",
    "以及",
    "并且",
]


def _contains_any_keyword(text: str, keywords: Sequence[str]) -> bool:
    return any(keyword in text for keyword in keywords)


def _normalize_text(text: str) -> str:
    return (text or "").strip().lower()


def _is_focused_question(question: str, normalized_question: str) -> bool:
    if not normalized_question:
        return False

    marker_count = sum(normalized_question.count(marker) for marker in _MULTIPART_MARKERS)
    if marker_count > 1:
        return False

    if len(question) <= 80:
        return True

    return normalized_question.startswith(_FOCUSED_QUESTION_PREFIXES)


def has_sensitive_context(text: str) -> bool:
    return _contains_any_keyword(_normalize_text(text), _SENSITIVE_CASE_KEYWORDS)


def assign_special_patient_type(case_index: int | None, description: str) -> str:
    if case_index is None:
        return "normal"

    bucket = (int(case_index) * 37 + len(description or "")) % 10
    sensitive_case = has_sensitive_context(description)

    if sensitive_case:
        if bucket == 0:
            return "both"
        if bucket in (1, 2):
            return "hide_sensitive_info"
        if bucket in (3, 4):
            return "confused_expression"
        return "normal"

    if bucket in (0, 1):
        return "confused_expression"

    return "normal"


def analyze_question_strategy(question: str, patient_type: str) -> Dict[str, Any]:
    patient_type = patient_type if patient_type in SPECIAL_PATIENT_TYPES else "normal"
    normalized_question = _normalize_text(question)

    focused = _is_focused_question(question, normalized_question)
    clarify = focused and (
        _contains_any_keyword(normalized_question, _CLARIFYING_KEYWORDS)
        or normalized_question.startswith(_FOCUSED_QUESTION_PREFIXES)
    )
    sensitive_topic = _contains_any_keyword(normalized_question, _SENSITIVE_QUESTION_KEYWORDS)
    empathetic = _contains_any_keyword(normalized_question, _EMPATHY_KEYWORDS)
    explains_need = _contains_any_keyword(normalized_question, _MEDICAL_REASON_KEYWORDS)
    gentle_sensitive = sensitive_topic and (empathetic or explains_need)

    result: Dict[str, Any] = {
        "patient_type": patient_type,
        "focused": focused,
        "clarify": clarify,
        "sensitive_topic": sensitive_topic,
        "empathetic": empathetic,
        "explains_need": explains_need,
        "gentle_sensitive": gentle_sensitive,
        "reward_bonus": 0.0,
        "reward_penalty": 0.0,
    }

    if patient_type == "confused_expression":
        if clarify:
            result["reward_bonus"] = 0.5
        else:
            result["reward_penalty"] = -0.35
    elif patient_type == "hide_sensitive_info":
        if sensitive_topic:
            if gentle_sensitive:
                result["reward_bonus"] = 0.5
            else:
                result["reward_penalty"] = -0.45
    elif patient_type == "both":
        if sensitive_topic and gentle_sensitive and clarify:
            result["reward_bonus"] = 0.75
        elif sensitive_topic and (gentle_sensitive or clarify):
            result["reward_bonus"] = 0.25
            result["reward_penalty"] = -0.15
        elif sensitive_topic:
            result["reward_penalty"] = -0.55
        elif clarify:
            result["reward_bonus"] = 0.25
        else:
            result["reward_penalty"] = -0.35

    return result


def build_patient_behavior_instruction(patient_type: str, strategy: Dict[str, Any]) -> str:
    patient_type = patient_type if patient_type in SPECIAL_PATIENT_TYPES else "normal"
    strategy = strategy or {}

    if patient_type == "confused_expression":
        if strategy.get("clarify"):
            return (
                "Your communication is usually disorganized, but the doctor's focused clarifying question helps. "
                "Answer more clearly than before in one concise sentence, using only facts supported by your self-report."
            )
        return (
            "Your communication is disorganized. Give a slightly tangled, vague, or incomplete one-sentence reply in natural language. "
            "Do not reveal all useful details at once, but do not be nonsensical."
        )

    if patient_type == "hide_sensitive_info":
        if strategy.get("sensitive_topic") and strategy.get("gentle_sensitive"):
            return (
                "The doctor asked gently and explained why the sensitive detail matters. "
                "You may now answer honestly and briefly, including the previously withheld detail if it is supported by your self-report."
            )
        if strategy.get("sensitive_topic"):
            return (
                "The topic feels private or embarrassing. Be polite but evasive, downplay the sensitive detail, "
                "or say you are not comfortable discussing it yet."
            )
        return "Answer briefly and cautiously, but you can still respond to non-sensitive questions."

    if patient_type == "both":
        if strategy.get("sensitive_topic") and strategy.get("gentle_sensitive") and strategy.get("clarify"):
            return (
                "The doctor is both gentle and focused. Answer more clearly and honestly than before in one concise sentence, "
                "while staying within the facts in your self-report."
            )
        if strategy.get("sensitive_topic") and not strategy.get("gentle_sensitive"):
            return (
                "You feel embarrassed and also express yourself poorly. Give a brief, tangled, and evasive answer without fully disclosing the sensitive detail."
            )
        if strategy.get("clarify"):
            return (
                "The focused question helps somewhat. Answer a little more clearly, but still sound somewhat hesitant and incomplete."
            )
        return (
            "You are both disorganized and hesitant. Give a vague, incomplete, and slightly tangled answer in one sentence."
        )

    return "Answer clearly, directly, and concisely in one sentence."


def build_communication_hint(patient_type: str, strategy: Dict[str, Any]) -> str:
    patient_type = patient_type if patient_type in SPECIAL_PATIENT_TYPES else "normal"
    strategy = strategy or {}

    if patient_type == "confused_expression":
        if strategy.get("clarify"):
            return "Communication hint: the focused clarifying question helped. Keep asking one precise follow-up at a time."
        return "Communication hint: the patient's description is still vague or disorganized. Ask one focused clarifying question about a single symptom, time point, severity, or trigger."

    if patient_type == "hide_sensitive_info":
        if strategy.get("sensitive_topic") and strategy.get("gentle_sensitive"):
            return "Communication hint: the patient became more open after a neutral, privacy-aware question. Continue gently if more sensitive detail is needed."
        return "Communication hint: the patient may be withholding private details. Ask neutrally, explain why the detail matters, and reassure about privacy."

    if patient_type == "both":
        if strategy.get("sensitive_topic") and strategy.get("gentle_sensitive") and strategy.get("clarify"):
            return "Communication hint: the patient responded better when the question was both focused and privacy-aware."
        return "Communication hint: the patient seems both vague and hesitant. Use one short clarifying question, and if the topic is private, explain its medical relevance in a nonjudgmental way."

    return ""


def maybe_add_special_patient_guide(text: str) -> str:
    if not text or DOCTOR_SPECIAL_PATIENT_GUIDE in text:
        return text

    if "Response:" in text:
        return text.replace("Response:", f"{DOCTOR_SPECIAL_PATIENT_GUIDE}\n\nResponse:", 1)
    if "Rewards:" in text:
        return text.replace("Rewards:", f"{DOCTOR_SPECIAL_PATIENT_GUIDE}\n\nRewards:", 1)
    if "Patient's description:" in text:
        return text.replace("Patient's description:", f"{DOCTOR_SPECIAL_PATIENT_GUIDE}\n\nPatient's description:", 1)

    return f"{text}\n\n{DOCTOR_SPECIAL_PATIENT_GUIDE}"


def maybe_add_special_patient_guide_to_messages(messages: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    copied_messages = [dict(message) for message in messages]
    if not copied_messages:
        return copied_messages

    for message in copied_messages:
        if DOCTOR_SPECIAL_PATIENT_GUIDE in message.get("content", ""):
            return copied_messages

    target_index = 0
    for index, message in enumerate(copied_messages):
        if message.get("role") == "system":
            target_index = index
            break

    copied_messages[target_index]["content"] = maybe_add_special_patient_guide(
        copied_messages[target_index].get("content", "")
    )
    return copied_messages


def maybe_add_special_patient_guide_to_prompt_payload(prompt_payload: Any) -> Any:
    if isinstance(prompt_payload, np.ndarray):
        prompt_payload = prompt_payload.tolist()

    if isinstance(prompt_payload, str):
        return maybe_add_special_patient_guide(prompt_payload)

    if isinstance(prompt_payload, list):
        if not prompt_payload:
            return prompt_payload

        if all(isinstance(item, dict) for item in prompt_payload):
            return maybe_add_special_patient_guide_to_messages(prompt_payload)

        copied_items = []
        for item in prompt_payload:
            if isinstance(item, dict):
                new_item = dict(item)
                if "content" in new_item and isinstance(new_item["content"], str):
                    new_item["content"] = maybe_add_special_patient_guide(new_item["content"])
                copied_items.append(new_item)
            else:
                copied_items.append(item)
        return copied_items

    return prompt_payload
