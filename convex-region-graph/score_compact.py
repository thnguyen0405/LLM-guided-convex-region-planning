"""Compact LLM scoring of the regions: short context, grouped targets, scores only.

Run in convex-region-graph/ with Ollama running:

    python score_compact.py --maps hole
    python score_compact.py --maps hole narrow u_shaped flappy clustering room

Input:  outputs/<map>/query_labeled_data_llm_01.json (class-1 labels). If it is
        missing, it is created from research/data/<map>/map.json.
Output: outputs/<map>/llm_scores.json   the region scores, highest first
        outputs/<map>/llm_scores.png    the map with every region colored by its score
        test_plan_compact/<map>.json    timing, tokens and validity of the run

Only regions are scored, because the region selection does not use portal scores.
The portals and their labels stay in the prompt as evidence for the region scores.

score_maps.py and its results are not changed. If test_plan_llm/<map>_llm_00.json
exists, the region scores of the two versions are compared.

    python score_compact.py --export-only --maps hole   # rewrite the scores and the
                                                        # image of a finished run, no LLM

Differences from score_maps.py:
  1. one short line per region and connection, numbers rounded to 2 decimals
  2. several targets per request, so targets are judged against each other
  3. the model returns integers 0-100 without a reason; they are stored as 0-1
"""
import argparse
import json
from pathlib import Path
import statistics
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
MODEL = 'qwen3:4b-instruct'
# The prompt is the one of the recorded runs. It also describes connections, because
# they are part of the graph that the model reads.
SYSTEM = """You rank regions and connections of a convex-region graph for one start-goal path-planning query.
All labels and graph facts are computed by Python. Trust them and do not recompute them.

For every target return an integer priority from 0 to 100:
0 = lowest query priority, 50 = neutral or mixed, 100 = highest query priority.
A priority is a sampling preference. It is not a probability and not a feasibility decision.

Guidance:
- Judge the targets against each other. Targets with different evidence should get different priorities.
- mandatory means that every start-goal path uses the connection.
- seq lists the returned shortest sequences that use the item; seq=- means none of them.
- route=no means that the item lies on no simple start-goal path.
- narrow connections are passable but harder to sample. A narrow mandatory connection is important.
- dead_end and pocket regions are side branches.
Return only the JSON object with one integer per target ID."""


def number(value):
    return '?' if value is None else f'{value:.2f}'.rstrip('0').rstrip('.')


def label_text(item):
    parts = [name + ('!' if item['memberships'][name]['label'] == 'very' else '') for name in item['labels']]
    missing = [name + '?' for name, m in item['memberships'].items() if m['value'] is None]
    return ','.join(parts + missing) or '-'


def sequence_text(features):
    return ','.join(s.replace('sequence_', '') for s in features['on_returned_sequences']) or '-'


def route_text(features):
    value = features['on_any_simple_start_goal_path']
    return '?' if value is None else 'yes' if value else 'no'


def edge_id(edge):
    return f"{edge['source']}-{edge['target']}"


def context_text(data):
    query = data['query']
    lines = [f"START {','.join(query['start_regions'])}  GOAL {','.join(query['goal_regions'])}",
             'Labels: ! = very active, ? = unavailable.', '', 'SEQUENCES (shortest first)']
    for i, s in enumerate(data['sequences'], 1):
        lines.append(f"{i}: cost={number(s['total_weight'])} {'>'.join(s['regions'])}")
    lines += ['', 'REGIONS id | labels | degree | width/robot_radius | seq | route']
    for r in data['regions']:
        f = r['structural_features']
        lines.append(f"{r['id']} | {label_text(r)} | {f['degree']} | {number(f['normalized_width'])} | "
                     f"{sequence_text(f)} | {route_text(f)}")
    lines += ['', 'CONNECTIONS id | labels | cost | opening/robot_diameter | seq | route | mandatory']
    for e in data['connections']:
        f = e['structural_features']
        lines.append(f"{edge_id(e)} | {label_text(e)} | {number(e['weight'])} | {number(f['normalized_width'])} | "
                     f"{sequence_text(f)} | {route_text(f)} | "
                     f"{'yes' if f['mandatory_on_all_start_goal_paths'] else 'no'}")
    return '\n'.join(lines)


def schema_for(ids):
    return {'type': 'object', 'additionalProperties': False, 'required': ids,
            'properties': {i: {'type': 'integer', 'minimum': 0, 'maximum': 100} for i in ids}}


def ask(context, ids, args):
    # The unchanged context comes first, so Ollama can reuse it between requests.
    user = f"{context}\n\nTARGET REGIONS: {' '.join(ids)}"
    payload = {'model': args.model, 'stream': False, 'format': schema_for(ids),
               'messages': [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user}],
               'options': {'temperature': 0, 'num_ctx': args.num_ctx, 'num_predict': 24 * len(ids) + 32}}
    request = Request(args.base_url.rstrip('/') + '/api/chat', data=json.dumps(payload).encode(),
                      headers={'Content-Type': 'application/json'})
    with urlopen(request, timeout=600) as response:
        result = json.load(response)
    if result.get('done_reason') == 'length':
        raise ValueError('Response was cut at the output limit')
    tokens = result.get('prompt_eval_count') or 0
    if tokens >= args.num_ctx - payload['options']['num_predict']:
        raise ValueError('Prompt does not fit the context window; raise --num-ctx')
    return json.loads(result['message']['content']), tokens, result.get('eval_count') or 0


def validate(answer, ids):
    if not isinstance(answer, dict) or set(answer) != set(ids):
        raise ValueError('Returned IDs do not match the targets')
    for key, value in answer.items():
        if type(value) is not int or not 0 <= value <= 100:
            raise ValueError(f'Invalid priority for {key}')
    return {key: value / 100 for key, value in answer.items()}


def ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    result = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            result[order[k]] = (i + j) / 2
        i = j + 1
    return result


def spearman(a, b):
    if len(a) < 3 or len(set(a)) < 2 or len(set(b)) < 2:
        return None
    x, y = ranks(a), ranks(b)
    mx, my = statistics.fmean(x), statistics.fmean(y)
    top = sum((p - mx) * (q - my) for p, q in zip(x, y))
    return top / (sum((p - mx) ** 2 for p in x) * sum((q - my) ** 2 for q in y)) ** 0.5


def spread(scores):
    values = [v for v in scores.values() if v is not None]
    if not values:
        return None
    return {'count': len(values), 'distinct_at_2_decimals': len({round(v, 2) for v in values}),
            'share_at_least_0.85': sum(v >= 0.85 for v in values) / len(values),
            'median': statistics.median(values), 'stdev': statistics.pstdev(values)}


def baseline(name):
    """Region scores and their total time in the original version, if that run is finished."""
    scores, summary = (ROOT / 'test_plan_llm' / f for f in (f'{name}_llm_00.json', f'{name}.json'))
    if not scores.exists() or not summary.exists():
        return None, None
    result = json.loads(scores.read_text(encoding='utf-8'))
    if result.get('status') != 'complete':
        return None, None
    values = {r['id']: r['score'] for r in result['regions']}
    calls = json.loads(summary.read_text(encoding='utf-8'))['llm'][0]['calls']
    return values, sum(c['latency_s'] for c in calls if c['task'] == 'query_region_priority')


def load_labels(name):
    path = ROOT / 'outputs' / name / 'query_labeled_data_llm_01.json'
    if not path.exists():
        from prepare_scoring_data import map_path, prepare_file
        print(f'{name}: preparing graph and class-1 labels', flush=True)
        prepare_file(map_path(name), map_name=name, output=path)
    return json.loads(path.read_text(encoding='utf-8'))


def export_scores(data, result):
    """Write the region scores next to the labels, highest first; rejected regions come last."""
    scores = {r['id']: result['scores'][r['id']] for r in data['regions']}
    regions = [{'id': r['id'], 'score': scores[r['id']], 'labels': r['labels']} for r in data['regions']]
    regions.sort(key=lambda item: (item['score'] is None, -(item['score'] or 0)))
    output = {'schema': 'llm-scores/v2', 'map': result['map'], 'model': result['model'],
              'score_range': [0, 1], 'meaning': 'Sampling priority from the LLM, not a safety or feasibility result',
              'start_regions': data['query']['start_regions'], 'goal_regions': data['query']['goal_regions'],
              'unscored': sum(value is None for value in scores.values()),
              'regions': regions}
    path = ROOT / 'outputs' / result['map'] / 'llm_scores.json'
    path.write_text(json.dumps(output, indent=2) + '\n', encoding='utf-8')
    return path


def save_image(name):
    """Draw outputs/<map>/llm_scores.png. A missing matplotlib does not lose the scores."""
    try:
        from plot_scores import save_map
    except ImportError:
        print(f'{name}: no image, run "python -m pip install matplotlib" and then --export-only', flush=True)
        return
    print(f'{name}: saved {save_map(name).relative_to(ROOT)}', flush=True)


def score_map(name, args):
    data = load_labels(name)
    if data['query']['status'] != 'connected':
        raise ValueError(f'{name}: the query is not connected')
    context = context_text(data)
    ids = [r['id'] for r in data['regions']]
    groups = [ids[i:i + args.batch] for i in range(0, len(ids), args.batch)]
    scores, calls = {}, []
    for n, ids in enumerate(groups, 1):
        start = time.perf_counter()
        call = {'kind': 'REGIONS', 'targets': len(ids), 'valid': False}
        try:
            answer, call['prompt_tokens'], call['output_tokens'] = ask(context, ids, args)
            scores.update(validate(answer, ids))
            call['valid'] = True
        except ValueError as error:   # rejected answer; connection errors stop the run
            call['error'] = str(error)[:200]
            scores.update({i: None for i in ids})
        call['latency_s'] = time.perf_counter() - start
        calls.append(call)
        print(f"{name}: request {n}/{len(groups)} {'ok' if call['valid'] else call['error']} "
              f"{call['latency_s']:.1f}s", flush=True)
    total = sum(c['latency_s'] for c in calls)
    old, old_time = baseline(name)
    result = {'schema': 'compact-query-priority/v2', 'map': name, 'model': args.model, 'num_ctx': args.num_ctx,
              'batch': args.batch, 'total_s': total, 'valid_requests': sum(c['valid'] for c in calls),
              'calls': calls, 'scores': scores, 'spread': spread(scores)}
    line = f'{name}: {total:.0f}s, {len(calls)} requests, valid {result["valid_requests"]}/{len(calls)}'
    if old:
        common = [k for k in scores if scores[k] is not None and old.get(k) is not None]
        result['original'] = {'total_s': old_time, 'spread': spread(old),
                              'spearman': spearman([scores[k] for k in common], [old[k] for k in common])}
        line += f' | original {old_time:.0f}s, {old_time / total:.1f}x faster'
        line += f", share >=0.85: {result['original']['spread']['share_at_least_0.85']:.0%}"
        line += f" -> {result['spread']['share_at_least_0.85']:.0%}" if result['spread'] else ''
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / f'{name}.json').write_text(json.dumps(result, indent=1) + '\n', encoding='utf-8')
    print(line, flush=True)
    print(f'{name}: saved {export_scores(data, result).relative_to(ROOT)}', flush=True)
    save_image(name)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--maps', nargs='+', required=True)
    parser.add_argument('--batch', type=int, default=20, help='regions per request')
    parser.add_argument('--num-ctx', type=int, default=16384)
    parser.add_argument('--model', default=MODEL)
    parser.add_argument('--base-url', default='http://localhost:11434')
    parser.add_argument('--output', type=Path, default=ROOT / 'test_plan_compact')
    parser.add_argument('--export-only', action='store_true', help='rewrite the scores and the image of a finished run')
    args = parser.parse_args()
    if args.batch < 1:
        parser.error('--batch must be positive')
    for name in args.maps:
        if args.export_only:
            result = json.loads((args.output / f'{name}.json').read_text(encoding='utf-8'))
            print(f'{name}: saved {export_scores(load_labels(name), result).relative_to(ROOT)}')
            save_image(name)
        else:
            score_map(name, args)


if __name__ == '__main__':
    main()
