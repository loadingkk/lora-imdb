"""Train and evaluate one rank of Qwen LoRA on a fixed IMDb subset."""

import argparse
import csv
import json
import math
from pathlib import Path
from random import Random
import re
from time import perf_counter

import pyarrow.parquet as parquet
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed


SEED = 42
UPDATE_BATCH = 20
MODEL_ID = 'Qwen/Qwen2.5-1.5B-Instruct'
DATASET_ID = 'stanfordnlp/imdb'
LABELS = ('negative', 'positive')
TARGET_MODULES = ('q_proj', 'k_proj', 'v_proj', 'o_proj')
REVIEW_MARKER = '<IMDB_REVIEW_PLACEHOLDER>'
INSTRUCTION = (
    'Classify the sentiment of the following movie review as positive or negative. '
    'Reply with one label.\n\nMovie review:\n'
)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-dir', type=Path, default=Path('.cache'))
    parser.add_argument('--output-dir', type=Path, default=Path('runs/a'))
    parser.add_argument('--train-size', type=int, choices=(500, 2000), default=500)
    parser.add_argument('--rank', type=int, choices=(4, 16), default=4)
    parser.add_argument('--updates', type=int, default=100)
    parser.add_argument('--max-tokens', type=int, default=512)
    parser.add_argument('--eval-batch', type=int, default=8)
    parser.add_argument('--gradient-checkpointing', action='store_true')
    return parser.parse_args()


def read_reviews(path):
    raw = parquet.read_table(path, columns=['text', 'label']).to_pylist()
    for row_id, review in enumerate(raw):
        text = re.sub(r'<br\s*/?>', ' ', review['text'], flags=re.IGNORECASE)
        text = ' '.join(text.split())
        yield row_id, text, review['label']


def make_splits(data_dir):
    if not (data_dir / 'train-00000-of-00001.parquet').is_file():
        data_dir = data_dir / 'plain_text'
    # Keep the original benchmark boundary and exclude exact normalized duplicates.
    datasets = {}
    seen = set()
    for split in ('test', 'train'):
        by_label = [[], []]
        for row_id, text, label in read_reviews(data_dir / f'{split}-00000-of-00001.parquet'):
            key = text.casefold()
            if text and key not in seen:
                seen.add(key)
                by_label[label].append((row_id, text, label))
        rng = Random(SEED)
        for group in by_label:
            rng.shuffle(group)
        datasets[split] = by_label

    train = datasets['train']
    return {
        'train_500': train[0][200:450] + train[1][200:450],
        'train_2000': train[0][200:1200] + train[1][200:1200],
        'dev': train[0][:200] + train[1][:200],
        'test': datasets['test'][0][:1000] + datasets['test'][1][:1000],
    }


def tokenize_split(rows, tokenizer, prefix, suffix, max_tokens):
    mark = tokenizer.encode('\n[...]\n', add_special_tokens=False)
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
    suffix_ids = tokenizer.encode(suffix, add_special_tokens=False)
    body_budget = max_tokens - len(prefix_ids) - len(suffix_ids) - 1
    if body_budget <= len(mark):
        raise ValueError('Sequence limit leaves insufficient room for review text.')
    head = (body_budget - len(mark) + 1) // 2
    tail = body_budget - len(mark) - head
    display_prompts = [prefix + text + suffix for _, text, _ in rows]
    prompts = tokenizer(display_prompts, add_special_tokens=False, verbose=False)['input_ids']
    examples = []
    cut = 0
    for (row_id, text, label), ids in zip(rows, prompts, strict=True):
        if len(ids) >= max_tokens:
            body = tokenizer.encode(text, add_special_tokens=False)
            if len(body) > body_budget:
                body = body[:head] + mark + body[len(body) - tail:]
                cut += 1
            ids = prefix_ids + body + suffix_ids
        examples.append((row_id, ids, label))
    return examples, cut


def response_tokens(tokenizer, sample_prompt):
    token_ids = [tokenizer.encode(label, add_special_tokens=False) for label in LABELS]
    prefix_ids = tokenizer.encode(sample_prompt, add_special_tokens=False)
    for label, ids in zip(LABELS, token_ids, strict=True):
        combined = tokenizer.encode(sample_prompt + label, add_special_tokens=False)
        if len(ids) != 1 or combined != prefix_ids + ids:
            raise ValueError(f'The chat template must allow a single-token response for {label}.')
    return [ids[0] for ids in token_ids]


def metric_summary(predictions):
    n = len(predictions)
    correct = sum(expected == predicted for _, expected, predicted, _ in predictions)
    per_class = {}
    for label, name in enumerate(LABELS):
        tp = sum(expected == predicted == label for _, expected, predicted, _ in predictions)
        support = sum(expected == label for _, expected, _, _ in predictions)
        predicted_count = sum(predicted == label for _, _, predicted, _ in predictions)
        per_class[name] = 2 * tp / (support + predicted_count)
    return {
        'n': n,
        'correct': correct,
        'accuracy': correct / n,
        'macro_f1': sum(per_class.values()) / len(LABELS),
        'f1_by_label': per_class,
    }


@torch.inference_mode()
def evaluate(model, examples, candidate_ids, pad_id, batch_size):
    model.eval()
    predictions = []
    ordered = sorted(examples, key=lambda example: len(example[1]))
    for start in range(0, len(ordered), batch_size):
        batch = ordered[start:start + batch_size]
        width = max(len(ids) for _, ids, _ in batch)
        pad = [width - len(ids) for _, ids, _ in batch]
        input_ids = torch.tensor(
            [[pad_id] * count + ids for count, (_, ids, _) in zip(pad, batch, strict=True)],
            device='cuda',
        )
        mask = torch.arange(width, device='cuda').unsqueeze(0) >= torch.tensor(
            pad, device='cuda',
        ).unsqueeze(1)
        positions = (mask.long().cumsum(dim=1) - 1).clamp_min(0)
        logits = model(
            input_ids=input_ids, attention_mask=mask, position_ids=positions, logits_to_keep=1,
        ).logits[:, -1, candidate_ids].float()
        for (row_id, _, label), scores in zip(batch, logits.cpu().tolist(), strict=True):
            predictions.append((row_id, label, int(scores[1] > scores[0]), scores[1] - scores[0]))
    return predictions


def write_json(path, content):
    partial = path.with_suffix('.tmp')
    partial.write_text(json.dumps(content, indent=2) + '\n', encoding='utf-8')
    partial.replace(path)


def train(model, train_examples, candidate_ids, args):
    model.train()
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=2e-4, fused=True)
    ordered = list(train_examples)
    rng = Random(SEED)
    warmup = min(5, args.updates)
    examples_seen = 0
    history = []

    # Finish one pass before reshuffling, so each 500-example pass is exact.
    rng.shuffle(ordered)
    encoded = {row_id: torch.tensor([ids], device='cuda') for row_id, ids, _ in ordered}
    targets = torch.tensor(candidate_ids, device='cuda').unsqueeze(1)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()

    for update in range(1, args.updates + 1):
        loss_total = torch.zeros((), device='cuda')
        optimizer.zero_grad(set_to_none=True)
        optimizer.param_groups[0]['lr'] = 2e-4 * min(1.0, update / warmup)
        for _ in range(UPDATE_BATCH):
            offset = examples_seen % len(ordered)
            if examples_seen and offset == 0:
                rng.shuffle(ordered)
            row_id, _, target = ordered[offset]
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                logits = model(input_ids=encoded[row_id], logits_to_keep=1).logits[:, -1, :]
                loss = torch.nn.functional.cross_entropy(logits, targets[target])
            (loss / UPDATE_BATCH).backward()
            loss_total += loss.detach()
            examples_seen += 1
        torch.nn.utils.clip_grad_norm_(parameters, max_norm=1.0, error_if_nonfinite=True)
        optimizer.step()
        if update == 1 or update % 10 == 0 or update == args.updates:
            record = {
                'update': update,
                'loss': loss_total.item() / UPDATE_BATCH,
                'elapsed_seconds': perf_counter() - started,
                'peak_allocated_mib': torch.cuda.max_memory_allocated() / 1024**2,
            }
            if not math.isfinite(record['loss']):
                raise RuntimeError(f'Non-finite training loss at update {update}.')
            history.append(record)
            print('TRAIN', json.dumps(record), flush=True)

    torch.cuda.synchronize()
    optimizer.zero_grad(set_to_none=True)
    return {
        'seconds': perf_counter() - started,
        'examples_seen': examples_seen,
        'peak_allocated_mib': torch.cuda.max_memory_allocated() / 1024**2,
        'peak_reserved_mib': torch.cuda.max_memory_reserved() / 1024**2,
        'history': history,
    }


def write_test_predictions(path, baseline, tuned):
    baseline = {row_id: (label, prediction, margin) for row_id, label, prediction, margin in baseline}
    partial = path.with_suffix('.tmp')
    with partial.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['imdb_test_row', 'label', 'baseline', 'lora', 'baseline_margin', 'lora_margin'])
        for row_id, expected, prediction, margin in sorted(tuned):
            label, previous, previous_margin = baseline[row_id]
            if label != expected:
                raise ValueError(f'Mismatched test label at IMDb row {row_id}.')
            writer.writerow([row_id, LABELS[label], LABELS[previous], LABELS[prediction], previous_margin, margin])
    partial.replace(path)


def main():
    args = arguments()
    if args.updates < 1 or args.eval_batch < 1:
        raise ValueError('Updates and evaluation batch size must be positive.')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('This run requires CUDA and BF16 support.')
    if (args.output_dir / 'metrics.json').exists():
        raise FileExistsError(f'A completed run already exists at {args.output_dir}.')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(SEED)
    torch.set_float32_matmul_precision('high')
    model_path = args.cache_dir / 'model'
    splits = make_splits(args.cache_dir / 'dataset')
    revisions = json.loads((args.cache_dir / 'revisions.json').read_text(encoding='utf-8'))
    write_json(args.output_dir / 'splits.json', {
        'seed': SEED, 'revisions': revisions,
        'imdb_row_indices': {name: sorted(row_id for row_id, _, _ in rows) for name, rows in splits.items()},
    })

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    prompt = tokenizer.apply_chat_template(
        [{'role': 'user', 'content': INSTRUCTION + REVIEW_MARKER}],
        tokenize=False, add_generation_prompt=True,
    )
    prefix, suffix = prompt.split(REVIEW_MARKER)
    candidate_ids = response_tokens(tokenizer, prefix + 'A movie review.' + suffix)
    selected = f'train_{args.train_size}'
    tokenized = {
        split: tokenize_split(splits[split], tokenizer, prefix, suffix, args.max_tokens)
        for split in (selected, 'dev', 'test')
    }
    lengths = {name: {'n': len(rows), 'truncated': truncated} for name, (rows, truncated) in tokenized.items()}
    print('SPLITS', json.dumps(lengths), flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        model_path, local_files_only=True, use_safetensors=True, dtype=torch.bfloat16,
        device_map={'': 0}, attn_implementation='sdpa',
    )
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, bias='none',
        target_modules=list(TARGET_MODULES), task_type='CAUSAL_LM',
    ))
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    trainable, total = model.get_nb_trainable_parameters()
    print('MODEL', json.dumps({'gpu': torch.cuda.get_device_name(), 'trainable': trainable, 'total': total}), flush=True)

    def evaluate_split(split):
        return evaluate(model, tokenized[split][0], candidate_ids, tokenizer.pad_token_id, args.eval_batch)

    with model.disable_adapter():
        baseline_dev = metric_summary(evaluate_split('dev'))
    print('BASELINE_DEV', json.dumps(baseline_dev), flush=True)
    training = train(model, tokenized[selected][0], candidate_ids, args)
    model.peft_config['default'].base_model_name_or_path = MODEL_ID
    model.peft_config['default'].revision = revisions[MODEL_ID]
    model.save_pretrained(args.output_dir / 'adapter', safe_serialization=True)
    tuned_dev = metric_summary(evaluate_split('dev'))
    print('LORA_DEV', json.dumps(tuned_dev), flush=True)
    with model.disable_adapter():
        baseline_test = evaluate_split('test')
    tuned_test = evaluate_split('test')
    write_test_predictions(args.output_dir / 'predictions.csv', baseline_test, tuned_test)

    baseline_by_row = {row: expected == prediction for row, expected, prediction, _ in baseline_test}
    improved = sum(not baseline_by_row[row] and expected == prediction for row, expected, prediction, _ in tuned_test)
    regressed = sum(baseline_by_row[row] and expected != prediction for row, expected, prediction, _ in tuned_test)
    metrics = {
        'model': MODEL_ID,
        'dataset': DATASET_ID,
        'gpu': torch.cuda.get_device_name(),
        'torch_version': torch.__version__,
        'rank': args.rank,
        'lora_alpha': 2 * args.rank,
        'target_modules': TARGET_MODULES,
        'trainable_parameters': trainable,
        'total_parameters_with_adapter': total,
        'setup': {
            'seed': SEED, 'max_tokens': args.max_tokens, 'update_batch': UPDATE_BATCH,
            'updates': args.updates, 'peak_learning_rate': 2e-4, 'dtype': 'bfloat16',
            'gradient_checkpointing': args.gradient_checkpointing,
        },
        'splits': lengths,
        'training': training,
        'dev': {'baseline': baseline_dev, 'lora': tuned_dev},
        'test': {
            'baseline': metric_summary(baseline_test), 'lora': metric_summary(tuned_test),
            'wrong_to_right': improved, 'right_to_wrong': regressed,
        },
    }
    write_json(args.output_dir / 'metrics.json', metrics)
    print('TEST', json.dumps(metrics['test']), flush=True)


if __name__ == '__main__':
    main()
