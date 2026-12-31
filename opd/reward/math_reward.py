"""Binary correctness of the final answer in a student-only DAPO response."""
import re

from math_verify import parse, verify


_BOX = re.compile(r"\\(?:boxed|fbox)\s*\{")
_FINAL = re.compile(r"(?im)^[ \t]*(?:the\s+)?(?:final\s+)?answer\s*(?:is\b|:|=)\s*:?\s*(.+?)\s*$")
_INTEGER = re.compile(r"[+-]?(?:\d+|\d{1,3}(?:,\d{3})+)")


def final_answer(response):
    """Extract only the final claim, never match numbers from the working."""
    response = response.strip()
    boxes = list(_BOX.finditer(response))
    explicit = list(_FINAL.finditer(response))
    if explicit and (not boxes or explicit[-1].start() > boxes[-1].start()):
        return explicit[-1].group(1).rstrip(".").strip().strip("$").strip()
    if boxes:
        begin = boxes[-1].end()
        depth = 1
        for pos in range(begin, len(response)):
            if response[pos] == "{":
                depth += 1
            elif response[pos] == "}":
                depth -= 1
                if depth == 0:
                    return response[begin:pos].strip()
        return ""  # Incomplete final box.
    plain = response.rstrip(".").strip().strip("$").strip()
    return plain if _INTEGER.fullmatch(plain) else ""


def compute_score(solution_str, ground_truth):
    answer = final_answer(solution_str).replace("−", "-")
    if not answer:
        return 0
    target = int(ground_truth)
    if _INTEGER.fullmatch(answer):
        digits = answer.replace(",", "").lstrip("+")
        negative = digits.startswith("-")
        magnitude = digits.lstrip("-0") or "0"
        return int(("-" if negative and magnitude != "0" else "") + magnitude == str(target))
    gold = parse(r"\boxed{" + str(target) + "}", fallback_mode="no_fallback")
    prediction = parse(r"\boxed{" + answer + "}", fallback_mode="no_fallback")
    return int(bool(prediction) and verify(gold, prediction))
