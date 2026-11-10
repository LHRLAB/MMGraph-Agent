import re
import string
import copy
from collections import Counter

import numpy as np


# ============================================================
# Text Normalization & Metrics (from eval.py)
# ============================================================

def normalize_answer(answer: str) -> str:
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(answer))))


def calculate_metric_scores_f1(gold_answers, predicted_answers, aggregation_fn):
    assert len(gold_answers) == len(predicted_answers)

    def compute_f1(gold: str, predicted: str) -> float:
        gold_tokens = normalize_answer(gold).split()
        predicted_tokens = normalize_answer(predicted).split()
        common = Counter(predicted_tokens) & Counter(gold_tokens)
        num_same = sum(common.values())
        if num_same == 0:
            return 0.0
        precision = 1.0 * num_same / len(predicted_tokens)
        recall = 1.0 * num_same / len(gold_tokens)
        return 2 * (precision * recall) / (precision + recall)

    example_eval_results = []
    total_f1 = 0.0
    for gold_list, predicted in zip(gold_answers, predicted_answers):
        f1_scores = [compute_f1(gold, predicted) for gold in gold_list]
        aggregated_f1 = aggregation_fn(f1_scores)
        example_eval_results.append({"F1": aggregated_f1})
        total_f1 += aggregated_f1
    avg_f1 = total_f1 / len(gold_answers) if gold_answers else 0.0
    return {"F1": avg_f1}, example_eval_results


def cal_f1(gold_answers, predicted_answers):
    result, _ = calculate_metric_scores_f1(gold_answers, predicted_answers, aggregation_fn=np.max)
    return result["F1"]


# ============================================================
# Format Validation & Reward Computation
# ============================================================

def extract_solution(prediction):
    answer_pattern = r'<answer>(.*?)</answer>'
    matches = list(re.finditer(answer_pattern, prediction, re.DOTALL))
    if not matches:
        return None
    return matches[-1].group(1).strip()


def is_valid_direct_answer(response, direct_answer_format) -> bool:
    if not re.match(direct_answer_format, response, re.DOTALL):
        return False
    if response.count('<reason>') != 1 or response.count('</reason>') != 1:
        return False
    if response.count('<answer>') != 1 or response.count('</answer>') != 1:
        return False
    if '<search><img></search>' in response:
        return False
    if '<text_search>' in response or '</text_search>' in response:
        return False
    return True


def is_valid_image_search(response, call_image_search_format) -> bool:
    if not re.match(call_image_search_format, response, re.DOTALL):
        return False
    if response.count('<reason>') != 1 or response.count('</reason>') != 1:
        return False
    if response.count('<search><img></search>') != 1:
        return False
    if '<answer>' in response or '</answer>' in response:
        return False
    if '<text_search>' in response or '</text_search>' in response:
        return False
    return True


def is_valid_text_search(response, call_text_search_format) -> bool:
    if not re.match(call_text_search_format, response, re.DOTALL):
        return False
    if response.count('<reason>') != 1 or response.count('</reason>') != 1:
        return False
    if response.count('<text_search>') != 1 or response.count('</text_search>') != 1:
        return False
    if '<answer>' in response or '</answer>' in response:
        return False
    if '<search><img></search>' in response:
        return False
    return True


def format_reward(input_string: list):
    conv_rounds = len(input_string)
    format_score, search_count = 0, 0

    direct_answer_format = r'^<reason>.*</reason>.*<answer>.*</answer>$'
    call_image_search_format = r'^<reason>.*</reason>.*<search><img></search>$'
    call_text_search_format = r'^<reason>.*</reason>.*<text_search>.*</text_search>$'

    responses = [resp.strip() for resp in input_string]
    if conv_rounds > 1:
        for i in range(conv_rounds - 1):
            if is_valid_image_search(responses[i], call_image_search_format) or is_valid_text_search(responses[i], call_text_search_format):
                search_count += 1
        if search_count == conv_rounds - 1 and is_valid_direct_answer(responses[-1], direct_answer_format):
            format_score = 1
    elif conv_rounds == 1:
        if is_valid_direct_answer(responses[0], direct_answer_format):
            format_score = 1
    else:
        raise ValueError(f"Number of responses is {conv_rounds}, which is not supported!")

    return format_score, search_count


def compute_score(prediction: list, ground_truth: list, raw_response_str: str):
    assert len(prediction) > 0, "Model responses are empty!"
    answer = extract_solution(prediction=prediction[-1])

    score = 0
    if answer is not None:
        score = cal_f1([ground_truth], [answer])

    format_score, search_count = format_reward(prediction)

    if format_score == 1 and search_count >= 1:
        overall_score = copy.deepcopy(score) * (1 - 2 / (search_count + 2))
    elif format_score == 0 and search_count >= 1:
        overall_score = -0.5 + copy.deepcopy(score) * (1 - 2 / (search_count + 2))
    else:
        overall_score = -0.5

    search_cnt = search_count if format_score == 1 else 0

    return overall_score, score, search_cnt


# ============================================================
# Default compute_score wrapper (from reward_score_mm/__init__.py)
# ============================================================

def _default_compute_score(data_source, solution_str, ground_truth, raw_response_str):
    res, score, search_count = compute_score(solution_str, ground_truth, raw_response_str)
    return float(res), float(score), float(search_count)
