"""
The vllm_rollout that can be applied in different backend
When working with FSDP:
- Use DTensor weight loader (recommended) or HF weight loader
- Utilize state_dict from the FSDP to synchronize the weights among tp ranks in vLLM
When working with Megatron:
- Use Megatron weight loader
- During training, only the current pp stage holds the parameters
- Before inference, broadcast the parameters of the current pp rank to all other pp ranks (all pp ranks holds all the parameters)
- Bind the parameters to the inference engine
- Do inference in tp. pp is treated as additional dp
- After inference, all the parameters that doesn't belong to this pp rank is freed.
"""
import ast
import json
import math
import re
import threading
from copy import deepcopy
from io import BytesIO
from typing import List

import numpy as np
import requests
import torch
from omegaconf import DictConfig
from PIL import Image
from tensordict import TensorDict
from tqdm import tqdm
from verl import DataProto
from verl.utils import hf_processor
from verl.utils.torch_functional import pad_sequence_to_length
from verl.workers.rollout.vllm_rollout.vllm_rollout_spmd import (
    _repeat_interleave,
    vLLMRollout,
)

from configs.datasets_info import DATASETS_INFO
from mmgraph_agent.torch_functional import get_final_eos_mask


def process_image(image: str, max_pixels: int = 672 * 672 * 2, min_pixels: int = 512 * 512):
    if isinstance(image, str):
        image = Image.open(BytesIO(ast.literal_eval(image)))

    if (image.width * image.height) > max_pixels:
        resize_factor = math.sqrt(max_pixels / (image.width * image.height))
        width, height = int(image.width * resize_factor), int(image.height * resize_factor)
        image = image.resize((width, height), resample=Image.Resampling.NEAREST)

    if (image.width * image.height) < min_pixels:
        resize_factor = math.sqrt(min_pixels / (image.width * image.height))
        width, height = int(image.width * resize_factor), int(image.height * resize_factor)
        image = image.resize((width, height), resample=Image.Resampling.NEAREST)

    if image.mode != 'RGB':
        image = image.convert('RGB')

    image_np = np.asarray(image, dtype=np.uint8)
    image = Image.fromarray(image_np, mode="RGB")

    return image


# TODO
# 1. support pp in vllm
# 2. passing tokenizer is not necessary? no encoding/decoding is happending here
# 3. simplify init logics

def pad_to_max_stack(tensor_list: List[torch.Tensor], pad_token_id: int, dim: int) -> torch.Tensor:
    assert all([t.ndim == 1 for t in tensor_list])
    max_len = max([t.size(0) for t in tensor_list])
    padded_tensor_list = []
    for t in tensor_list:
        padded_tensor_list.append(
            torch.cat([t, torch.tensor([pad_token_id] * (max_len - t.size(0)), device=t.device, dtype=t.dtype)], dim=0)
        )
    return torch.stack(padded_tensor_list, dim=dim)


class vLLMRollout_MultiTurn_MMGraph_Agent(vLLMRollout):

    PROMPT_AFTER_IMAGE_SEARCH = (
        "Based on information above, you need to determine whether one more Google image or text search is needed "
        "to retrieve additional information to answer the question or to answer the question directly. You must first "
        "conduct reasoning inside <reason>...</reason>. You have three choices: image search, text search, or answer. "
        "If you need to use image search, you can append the string <search><img></search> behind reasoning. "
        "Format: <reason>...generate your reasoning here...</reason> <search><img></search>. "
        "If you need to use text search, you can set a concise and specific query, and output it in the format "
        "<text_search>your query here</text_search> behind reasoning. "
        "Format: <reason>...generate your reasoning here...</reason> <text_search>...generate your query here...</text_search>. "
        "If you have the final answer, you can output the answer inside <answer>...</answer> behind reasoning. "
        "Format: <reason>...generate your reasoning here...</reason> <answer>...generate your answer here...</answer>. "
        "Please generate in English."
    )

    PROMPT_AFTER_TEXT_SEARCH_ONLY = (
        "Based on information above, you need to determine whether one more Google text search is needed "
        "to retrieve additional information to answer the question or to answer the question directly. You must first "
        "conduct reasoning inside <reason>...</reason>. You have two choices: text search, or answer. "
        "If you need to use text search, you can set a concise and specific query, and output it in the format "
        "<text_search>your query here</text_search> behind reasoning. "
        "Format: <reason>...generate your reasoning here...</reason> <text_search>...generate your query here...</text_search>. "
        "If you have the final answer, you can output the answer inside <answer>...</answer> behind reasoning. "
        "Format: <reason>...generate your reasoning here...</reason> <answer>...generate your answer here...</answer>. "
        "Please generate in English."
    )

    def __init__(self, model_path: str, config: DictConfig, tokenizer, model_hf_config, **kwargs):

        super().__init__(model_path, config, tokenizer, model_hf_config, **kwargs)

        # add tokenizer
        self.tokenizer = tokenizer
        # add processor
        self.processor = hf_processor(model_path)

        self.user_prompt_after_image_search = self.PROMPT_AFTER_IMAGE_SEARCH
        print(f"[Prompt Set] user_prompt_after_image_search: {self.user_prompt_after_image_search}")

    def _parse_vllm_outputs(self, outputs):
        """Parse vLLM generation outputs: filter invalid token_ids and ensure <|im_end|> at end."""
        response = []
        for output in outputs:
            for sample_id in range(len(output.outputs)):
                # NOTE: filter > (voc_size+special_token_num) token_ids, 151664 for qwen model
                _token_ids = output.outputs[sample_id].token_ids
                filtered_token_ids = [token_id for token_id in _token_ids if token_id <= 151664]
                if 151645 not in filtered_token_ids:
                    # replace the last token with <|im_end|> if no <|im_end|> in response,
                    # this is to ensure successful execution of get_final_eos_mask in multi-turn scenario
                    filtered_token_ids[-1] = 151645
                response.append(filtered_token_ids)
        return response

    @torch.no_grad()
    def generate_sequences(self, prompts: DataProto, **kwargs) -> DataProto:

        print(f">>> vllm_rollout_spmd Rollout Starts ...")

        # All for 1st USER prompt
        idx = prompts.batch['input_ids']  # (B'*R, max_prompt_length), left padding with |end_of_text|
        batch_size = idx.size(0)  # B'
        # for logit_log_prob & loss computation
        attention_mask = prompts.batch['attention_mask']  # (B'*R, max_prompt_length), left padding 0
        position_ids = prompts.batch['position_ids']  # (B'*R, max_prompt_length), left padding 0
        # used to construct attention_mask
        eos_token_id = prompts.meta_info['eos_token_id']  # [151645, 151643] -> |im_end|, |end_of_text|
        input_prompt_generation_mask = torch.zeros_like(
            idx, dtype=attention_mask.dtype, device=attention_mask.device
        )  # (B'*R, max_prompt_length), all 0

        non_tensor_batch = prompts.non_tensor_batch

        if batch_size != len(non_tensor_batch['raw_prompt_ids']):
            raise RuntimeError('vllm sharding manager is not work properly.')

        do_sample = prompts.meta_info.get('do_sample', True)

        n = 1 if prompts.meta_info.get('validate', False) else self.config.n  # TODO: for validate, do_sample=False

        # All for 1st USER prompt
        if self.config.n > 1 and do_sample:
            if 'multi_modal_data' in non_tensor_batch.keys():
                repeated = []
                for item in non_tensor_batch["images"]:
                    for _ in range(self.config.n):
                        new_item = deepcopy(item)
                        repeated.append(new_item)
                non_tensor_batch["images"] = np.array(repeated, dtype=object)
                repeated = []
                for item in non_tensor_batch["data_source"]:
                    for _ in range(self.config.n):
                        new_item = deepcopy(item)
                        repeated.append(new_item)
                non_tensor_batch["data_source"] = np.array(repeated, dtype=object)

        non_tensor_batch_images = list(deepcopy(non_tensor_batch["images"]))
        non_tensor_batch_data_source = list(deepcopy(non_tensor_batch["data_source"]))
        ##### Initialization #####
        vllm_inputs = (
            []
        )  # B*R, list of dict, into -> vllm.engine, each dict with keys: 'prompt_token_ids', 'multi_modal_data', the values are 'raw_prompt_ids' and [PIL.Image]
        multi_turn_response_mask = []  # B*R, list of list of Tensor, for distinguish 'USER tokens' & 'ASSISTANT tokens'
        prefix_prompt_lengths = []  # B*R, list of int, record first round prompt of all trajs

        # We manually repeart trajs for rollout, since some trajs need multi-round self.inference_engine.generate() with `sampling_n=1`
        if 'multi_modal_data' in non_tensor_batch:
            _multi_modal_data_list = non_tensor_batch['multi_modal_data']
            for raw_prompt_ids, multi_modal_data in zip(non_tensor_batch.pop('raw_prompt_ids'), _multi_modal_data_list):
                prefix_length = len(raw_prompt_ids)
                for _ in range(n):
                    # NOTE: use deepcopy to seperate variables
                    vllm_inputs.append(
                        {
                            'prompt_token_ids': deepcopy(raw_prompt_ids),
                            'multi_modal_data': deepcopy(multi_modal_data),
                        }  # raw_prompt_ids: list
                    )
                    multi_turn_response_mask.append(
                        [
                            torch.zeros(prefix_length, dtype=attention_mask.dtype, device=attention_mask.device)
                        ]  # USER, Mark as 0
                    )  # [torch.Tensor(prefix_length,)]
                    prefix_prompt_lengths.append(prefix_length)
        hash_list = [f"traj-{hash(str(item['prompt_token_ids']) + str(cnt))}" for cnt, item in enumerate(vllm_inputs)]

        ##### Loop Setting #####
        to_generate = list(range(batch_size * n))  # B*R, all trajs' index
        worker_trajs_count = len(to_generate)
        id_image_gen_cnt = [0] * (batch_size * n)
        max_image_gen_round = self.config.search.image_search_limit # Image Search Constraint
        id_text_gen_cnt = [0] * (batch_size * n)
        text_search = [[] for _ in range(batch_size * n)]
        text_search_flag = [True] * (batch_size * n)
        max_text_gen_round = self.config.search.text_search_limit # Text Search Constraint
        # Add pbar for better monitoring
        with tqdm(total=worker_trajs_count, desc="Worker Rollout Progress", unit="task") as pbar:
            current_iteration = 0
            max_iterations = self.config.max_gen_round
            while current_iteration < max_iterations and len(to_generate) > 0:
                # Prepare prompts to generation
                idx_to_gen = []  # list of vllm_inputs, at first the length is B'*R
                for i in to_generate:
                    idx_to_gen.append(vllm_inputs[i])

                print(
                    f"[Round #{current_iteration} Rollout START] For THIS round, We hava {len(idx_to_gen)} trajs to complete ..."
                )

                # users can customize different sampling_params at different run
                with self.update_sampling_params(n=1):  # TODO: for validate, do_sample=False
                    outputs = self.inference_engine.generate(
                        prompts=idx_to_gen, sampling_params=self.sampling_params, use_tqdm=False  # list of dict
                    )

                response = self._parse_vllm_outputs(outputs)

                # attach model responses to vllm_inputs
                assert len(to_generate) == len(response)

                idx_to_remove = []
                id_search_query_mapping = {}
                for i_gen, response_ in zip(to_generate, response):
                    # update conversation
                    response_ = list(response_)
                    vllm_inputs[i_gen]['prompt_token_ids'] += response_
                    multi_turn_response_mask[i_gen].append(
                        torch.ones(len(response_), dtype=attention_mask.dtype, device=attention_mask.device)
                    )  # ASSISTANT, Mark as 1

                    # [SEARCH TRIGGER] We check model's last turn response, if not any <xxx_search>, then remove this traj from to_generate
                    decoded_resp_ = self.tokenizer.decode(response_, skip_special_tokens=True)
                    if len(vllm_inputs[i_gen]['prompt_token_ids']) >= 5000:
                        # remove this traj from to_generate
                        idx_to_remove.append(i_gen)
                        print(
                            f"[Round #{current_iteration} Rollout WARNING] Traj {i_gen} reaches max length 5000, stop generating further!"
                        )
                        continue
                    # Need to call image search
                    if re.search(r'<search><img></search>$', decoded_resp_):
                        assert str(i_gen) not in id_search_query_mapping.keys()
                        if (
                            id_image_gen_cnt[i_gen] >= 2
                        ):  # Text Search Constraint
                            idx_to_remove.append(i_gen)
                            print(f"{i_gen} has reached max_image_gen_round {max_image_gen_round}")
                            continue
                        img_to_search = "" #non_tensor_batch["image_urls"][i_gen]
                        id_search_query_mapping[str(i_gen)] = {"type": "image", "content": img_to_search}
                        id_image_gen_cnt[i_gen] += 1  # Text Gen Constraint
                    # Need to call text search
                    elif re.search(r'<text_search>.*</text_search>$', decoded_resp_):
                        assert str(i_gen) not in id_search_query_mapping.keys()
                        # find last
                        text_to_search = None
                        for match in re.finditer(r'<text_search>(.*?)</text_search>', decoded_resp_):
                            text_to_search = match.group(1)
                        if (
                            f'<text_search>{text_to_search}</text_search>' in text_search[i_gen]
                        ):  # Text Search Constraint
                            text_search_flag[i_gen] = False
                            print(f"{i_gen} has repeated text search query {text_to_search}, stop further text search!")
                            if text_search[i_gen].count(f'<text_search>{text_to_search}</text_search>') >= 2:
                                idx_to_remove.append(i_gen)
                                print(f"{i_gen} has reached repeated text search twice for query {text_to_search}")
                                continue
                        if text_to_search:
                            id_search_query_mapping[str(i_gen)] = {"type": "text", "content": text_to_search}
                            id_text_gen_cnt[i_gen] += 1  # Text Gen Constraint
                            text_search[i_gen].append(text_to_search)
                        else:
                            print(
                                "[Round #{current_iteration} Rollout ERROR] No text search query found!!! traj {i_gen} will be removed!!!"
                            )
                            idx_to_remove.append(i_gen)
                    # Direct Answer
                    else:
                        # remove this traj from to_generate
                        idx_to_remove.append(i_gen)
                        # NOTE: to_generate.remove(i_gen) # DO NOT .remove() in for loop

                print(
                    f"[Round #{current_iteration} Rollout Search Trigger] For THIS round, we need to conduct search for: {id_search_query_mapping} ..."
                )

                # update 'to_generate'
                for x in idx_to_remove:
                    to_generate.remove(x)

                print(
                    f"[Round #{current_iteration} Rollout END] For THIS round, We hava completed {len(idx_to_remove)} trajs ..."
                )
                print(
                    f"[Round #{current_iteration} Rollout END] For NEXT round, We hava {len(to_generate)} trajs to complete ..."
                )

                # [Call Search Tool] Conduct Search as-needed
                search_result = []

                #### New Start ####
                search_item = []
                error_list = []
                error_text_list = []
                error_websearch_list = []
                for i_todo in to_generate:
                    assert str(i_todo) in id_search_query_mapping.keys()
                    _type = id_search_query_mapping[str(i_todo)]["type"]
                    _content = id_search_query_mapping[str(i_todo)]["content"]
                    thread_id = threading.current_thread().ident
                    print(
                        f"[Round #{current_iteration} Search START][Thread{thread_id}] Call search tool | Type: {_type} | Content: {_content} ..."
                    )
                    if _type == "text":
                        if text_search_flag[i_todo]:
                            search_item.append({
                                "query": _content,
                                "query_type": "text",
                                "source": non_tensor_batch_data_source[i_todo],
                                "mode": DATASETS_INFO[non_tensor_batch_data_source[i_todo]],
                                "traj_hash": hash_list[i_todo],
                                "img_url": "None",
                                "websearch":"on" if self.config.search.websearch else "off"
                            })
                        else:
                            error_text_list.append(i_todo)
                            text_search_flag[i_todo] = True
                    elif _type == "image":
                        if len(non_tensor_batch_images[i_todo])>0:
                            byte_str = str(non_tensor_batch_images[i_todo][0]['bytes'])
                            if self.config.search.websearch:
                                # image_base_url must be configured (e.g. via eval.sh / train.sh).
                                # SerpAPI image_search needs a publicly reachable URL for each test image.
                                base_url = self.config.search.get("image_base_url", "")
                                if not base_url:
                                    raise ValueError(
                                        "actor_rollout_ref.rollout.search.image_base_url is required "
                                        "when websearch=True. Provide a public URL prefix (e.g. an HTTP "
                                        "host serving the test images, or an HF dataset URL)."
                                    )
                                img_url = base_url + non_tensor_batch_images[i_todo][0]['path']
                            else:
                                img_url = "None"
                            search_item.append({
                                "query": byte_str,
                                "query_type": "image",
                                "source": non_tensor_batch_data_source[i_todo],
                                "mode": DATASETS_INFO[non_tensor_batch_data_source[i_todo]],
                                "traj_hash": hash_list[i_todo],
                                "img_url": img_url,
                                "websearch":"on" if self.config.search.websearch else "off"
                            })
                            non_tensor_batch_images[i_todo] = non_tensor_batch_images[i_todo][1:]
                        else:
                            error_list.append(i_todo)
                    else:
                        raise ValueError(
                            f"[Round #{current_iteration} Search ERROR][Thread{thread_id}] Unknown Search Type: {_type}"
                        )

                query_str = [json.dumps(item) for item in search_item]
                if len(query_str) == 0:
                    res = []
                else:
                    try:
                        mem_port = self.config.search.get("mem_port", 8102)
                        resp = requests.post(
                            f"http://localhost:{mem_port}/search",
                            json={"queries": query_str},
                        )
                        res = resp.json()
                    except Exception as e:
                        for i_todo in to_generate:
                            error_websearch_list.append(i_todo)
                index = 0
                for i_todo in to_generate:
                    tool_returned_images = []

                    if i_todo in error_list:
                        tool_returned_str = "[Search ERROR] There is no image remain to search."
                        tool_stat = {
                            "success": False,
                            "num_images": 0,
                        }
                        search_result.append((tool_returned_str, tool_returned_images, tool_stat))
                    elif i_todo in error_text_list:
                        tool_returned_str = "[Search ERROR] The text search generates a query identical to the one used in the previous text search."
                        tool_stat = {
                            "success": False,
                            "num_images": 0,
                        }
                        search_result.append((tool_returned_str, tool_returned_images, tool_stat))
                    elif i_todo in error_websearch_list:
                        tool_returned_str = "[Search ERROR] An error occurred during the web search process."
                        tool_stat = {
                            "success": False,
                            "num_images": 0,
                        }
                        search_result.append((tool_returned_str, tool_returned_images, tool_stat))
                    else:
                        retrieved_data = [item['<knowledge>'] for item in json.loads(res[index])['results'][:1]]
                        tool_returned_str = "[Search Results] The result of the search consists of information related to the images and the user's original question, ranked in descending order of search relevance, as demonstrated below:\n"
                        # Simulated topk searched results
                        for i, d in enumerate(retrieved_data):
                            corpus_text = d['corpus_text']
                            # max 1200 words
                            if len(corpus_text.split()) > 1200:
                                corpus_text = ' '.join(corpus_text.split()[:1200]) + '...'
                            corpus_images = d['corpus_images']

                            img_num = len(corpus_images)
                            if img_num == 0:
                                tool_returned_str += f"{i+1}. Text: {corpus_text}\n"
                            elif img_num >= 1:
                                corpus_images = corpus_images[:1]
                                img_num = len(corpus_images)
                                for img_i, img in enumerate(corpus_images):
                                    dummy_img = process_image(img)
                                    tool_returned_images.append(dummy_img)
                                tool_returned_str += f"{i+1}. Image: "+"<|vision_start|><|image_pad|><|vision_end|>"*img_num + f"\nText: {corpus_text}\n"
                        tool_stat = {
                            "success": True,
                            "num_images": len(tool_returned_images),
                        }
                        search_result.append( (tool_returned_str, tool_returned_images, tool_stat) )
                        index += 1
                #### New End ####
                # [Process Search Results]
                to_generate_ = to_generate.copy()  # make a copy since we will be modifying to_generate
                search_result_copy = deepcopy(search_result)
                assert len(to_generate_) == len(
                    search_result
                ), f"Current Itr: {current_iteration} | len(to_generate_): {len(to_generate_)} | len(search_result): {len(search_result)}"

                if len(to_generate_) != 0:

                    for i_gen_, search_result_ in zip(to_generate_, search_result):
                        search_result_txt, search_result_img, tool_stat = search_result_
                        search_result_message = search_result_txt

                        # Image Search Performed and No error encountered
                        all_context = self.tokenizer.decode(
                            vllm_inputs[i_gen_]['prompt_token_ids'], skip_special_tokens=True
                        )
                        org_query = (
                            all_context.split("Here is the image and the question:\n ")[1]
                            .split("assistant")[0]
                            .strip()
                        )
                        search_result_message = (
                            "Searched results: <information>"
                            + search_result_txt
                            + "</information>\n"
                            + f"Original user's question: {org_query}\n"
                            + "Please provide an approximately at least 300-word summary of the current information related to current query in English."
                        )

                        search_result_message = (
                            "<|im_start|>user\n" + search_result_message + "<|im_end|>\n<|im_start|>assistant\n"
                        )
                        next_turn_prompt_ids = self.tokenizer.encode(search_result_message)

                        vllm_inputs_copy = deepcopy(vllm_inputs)

                        # update conversation
                        vllm_inputs_copy[i_gen_][
                            'prompt_token_ids'
                        ] = next_turn_prompt_ids  # this might go over response length, but we will cut it later by 'max_response_length_total'
                        if search_result_img:
                            vllm_inputs_copy[i_gen_]['multi_modal_data']['image'] = search_result_img
                        else:
                            vllm_inputs_copy[i_gen_]['multi_modal_data']['image'] = []

                    # Prepare prompts to generation
                    idx_to_gen = []  # list of vllm_inputs_copy, at first the length is B'*R
                    for i in to_generate_:
                        idx_to_gen.append(vllm_inputs_copy[i])

                    # users can customize different sampling_params at different run
                    with self.update_sampling_params(n=1):  # TODO: for validate, do_sample=False
                        outputs = self.inference_engine.generate(
                            prompts=idx_to_gen, sampling_params=self.sampling_params, use_tqdm=False  # list of dict
                        )

                    response = self._parse_vllm_outputs(outputs)

                    # attach model responses to vllm_inputs_copy
                    assert len(to_generate_) == len(response)

                    search_result = []
                    for i_gen, response_, search_result_ in zip(to_generate_, response, search_result_copy):
                        # update conversation
                        response_ = list(response_)
                        decoded_resp_ = self.tokenizer.decode(response_, skip_special_tokens=True)
                        if search_result_[2]['success'] == False:
                            search_result.append( search_result_ )
                        elif len(decoded_resp_.split()) < 100:
                            search_result.append( (' '.join(search_result_[0].split()[:300]).replace("<|vision_start|><|image_pad|><|vision_end|>", ""), [], {"success": True,"num_images": 0}) )
                        else:
                            search_result.append( (("[Search Results] "+ decoded_resp_), [], {"success": True,"num_images": 0}) )

                for i_gen_, search_result_ in zip(to_generate_, search_result):

                    search_result_txt, search_result_img, tool_stat = search_result_

                    # init search_result_message
                    search_result_message = search_result_txt

                    all_context = self.tokenizer.decode(
                        vllm_inputs[i_gen_]['prompt_token_ids'], skip_special_tokens=True
                    )
                    org_query = (
                        all_context.split("Here is the image and the question:\n ")[1]
                        .split("assistant")[0]
                        .strip()
                    )
                    search_result_message = (
                        "Searched results: <information>"
                        + search_result_txt.replace("<reason>", "").replace("</reason>", "").replace("<answer>", "").replace("</answer>", "").replace("<text_search>", "").replace("</text_search>", "").replace("<search><img></search>", "")
                        + "</information>\n"
                        + f"Original user's question: {org_query}\n"
                        + (self.user_prompt_after_image_search if len(non_tensor_batch_images[i_gen_])>0 else self.PROMPT_AFTER_TEXT_SEARCH_ONLY)
                    )

                    search_result_message = (
                        "<|im_start|>user\n" + search_result_message + "<|im_end|>\n<|im_start|>assistant\n"
                    )
                    next_turn_prompt_ids = self.tokenizer.encode(search_result_message)

                    # update conversation
                    vllm_inputs[i_gen_][
                        'prompt_token_ids'
                    ] += next_turn_prompt_ids  # this might go over response length, but we will cut it later by 'max_response_length_total'
                    multi_turn_response_mask[i_gen_].append(
                        torch.zeros(len(next_turn_prompt_ids), dtype=attention_mask.dtype, device=attention_mask.device)
                    )  # USER, Mark as 0

                # update pbar
                pbar.update(worker_trajs_count - len(to_generate))

                # update iteration count
                current_iteration += 1

        # re-build response
        response = []  # B'*R, torch.Tensors with unequal lengths
        response_generation_mask = []  # B'*R, torch.Tensors with unequal lengths but align with 'response'
        for i_ in range(batch_size * n):  # 0~15, 4*4
            # for each traj, we skip first-round prompt_ids/attention_mask
            all_response_masks = torch.cat(multi_turn_response_mask[i_][1:], dim=0)

            first_round_prompt_length = prefix_prompt_lengths[i_]
            response_after_prompt = vllm_inputs[i_]['prompt_token_ids'][first_round_prompt_length:]

            response_generation_mask.append(all_response_masks)  # at least we have single-turn conversation
            all_response = torch.tensor(response_after_prompt, device=idx.device, dtype=idx.dtype)
            response.append(all_response)
            assert (
                response[i_].shape[0] == response_generation_mask[i_].shape[0]
            ), f"shape mismatched | response[i_]: {response[i_].shape[0]} | response_generation_mask[i_]: {response_generation_mask[i_].shape[0]}"
        assert len(response) == len(
            response_generation_mask
        ), "length mismatched between response and response_generation_mask!"

        # attention_mask:       prompt           response
        #                 [0,0,0,0,1,1,1,1, | 1,1,1,0,0,0,0,0]
        response = pad_to_max_stack(
            response, self.pad_token_id, dim=0
        )  # Tensor, (B'*R, padded_length), padded_length is the max length of samples in list
        response_generation_mask = pad_to_max_stack(response_generation_mask, 0, dim=0)  # Tensor, (B'*R, padded_length)
        assert all([response.size(dim) == response_generation_mask.size(dim) for dim in range(response.ndim)])

        # cut or pad to max length
        # all should be (B*R, self.config.response_length)
        if response.shape[1] > self.config.response_length_total:
            response = response[:, : self.config.response_length_total]
            response_generation_mask = response_generation_mask[:, : self.config.response_length_total]
        elif response.shape[1] < self.config.response_length_total:
            response = pad_sequence_to_length(response, self.config.response_length_total, self.pad_token_id)
            response_generation_mask = pad_sequence_to_length(
                response_generation_mask, self.config.response_length_total, 0
            )

        # All for 1st USER prompt
        if self.config.n > 1 and do_sample:
            idx = _repeat_interleave(idx, self.config.n)  # (B, max_prompt_length) -> (B*R, max_prompt_length)
            attention_mask = _repeat_interleave(attention_mask, self.config.n)
            position_ids = _repeat_interleave(position_ids, self.config.n)
            batch_size = batch_size * self.config.n
            # NOTE: We repeat 'multi_modal_data'
            if 'multi_modal_data' in non_tensor_batch.keys():
                repeated = []
                for item in non_tensor_batch['multi_modal_data']:
                    for _ in range(self.config.n):
                        new_item = deepcopy(item)
                        repeated.append(new_item)
                non_tensor_batch['multi_modal_data'] = np.array(repeated)
            # we also need to repeat 'input_prompt_generation_mask'
            input_prompt_generation_mask = _repeat_interleave(
                input_prompt_generation_mask, self.config.n
            )  # (B, max_prompt_length) -> (B*R, max_prompt_length), all 0

        seq = torch.cat([idx, response], dim=-1)  # (B*R, max_prompt_length+max_response_length_total)

        response_length = response.size(1)
        delta_position_id = torch.arange(1, response_length + 1, device=position_ids.device)
        delta_position_id = delta_position_id.unsqueeze(0).expand(batch_size, -1)
        if position_ids.dim() == 3:  # qwen2vl mrope
            delta_position_id = delta_position_id.view(batch_size, 1, -1).expand(batch_size, 3, -1)

        # TODO(sgm): fix position_ids on right_pad
        # prompt: left pad + response: right pad
        # attention_mask: [0,0,0,0,1,1,1,1, | 1,1,1,0,0,0,0,0]
        # position_ids:   [0,0,0,0,0,1,2,3, | 4,5,6,7,8,9,10,11]
        response_position_ids = position_ids[:, -1:] + delta_position_id
        position_ids = torch.cat([position_ids, response_position_ids], dim=-1)

        response_attention_mask = get_final_eos_mask(
            response_id=response, eos_token=[151645], dtype=attention_mask.dtype
        )  # HACK: for qwen, |im_end| is 151645
        # attention_mask: (...,0,0,0,1,1,1), response_attention_mask: (1,1,1,0,0,0,...)
        attention_mask = torch.cat((attention_mask, response_attention_mask), dim=-1)
        multi_turn_response_mask = torch.cat([input_prompt_generation_mask, response_generation_mask], dim=-1)

        # all the tp ranks should contain the same data here. data in all ranks are valid
        # NOTE: .contiguous() for broadcast
        batch = TensorDict(
            {
                'prompts': idx.contiguous(),
                'responses': response.contiguous(),
                'input_ids': seq.contiguous(),  # here input_ids become the whole sentences
                # 'old_log_probs': log_probs, # we will recompute old log prob with actor
                'attention_mask': attention_mask.contiguous(),
                'position_ids': position_ids.contiguous(),
                'multi_turn_response_mask': multi_turn_response_mask.contiguous(),
            },
            batch_size=batch_size,
        )

        non_tensor_batch.pop("images")
        print(f">>> vllm_rollout_spmd Rollout Ends ...")
        return DataProto(batch=batch, non_tensor_batch=non_tensor_batch)
