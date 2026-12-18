"""Run the Test Plan of Chapter 5 and save raw results.

Put this file in convex-region-graph/ and run it there:

    python run_test_plan.py                       # pipeline only, all 30 maps
    python run_test_plan.py --llm --maps hole narrow flappy room   # also Ollama

It never writes into outputs/ or research/data/. Results go to --output.
"""
import argparse
import copy
import json
from pathlib import Path
import platform
import statistics
import time

import numpy
import shapely
from shapely.geometry import Polygon
from shapely.ops import unary_union

import build_graph as bg
import prepare_scoring_data as psd
import region_descriptors as rd
import score_maps as sm

ROOT = Path(__file__).resolve().parent if (Path(__file__).resolve().parent / 'build_graph.py').exists() else Path.cwd()


def timed(function, *args, **kwargs):
    start = time.perf_counter()
    value = function(*args, **kwargs)
    return value, (time.perf_counter() - start) * 1000.0


def one_run(source, config, name):
    """One pass over the pipeline, timing each stage in milliseconds."""
    python_source = {key: value for key, value in source.items() if key != 'acd2d_reference'}
    (python_regions, _), acd_ms = timed(bg.regions_from_map, python_source)
    regions, geometry = (bg.regions_from_map(source) if 'acd2d_reference' in source
                         else bg.regions_from_map(python_source))
    clearance = geometry['planning']['required_clearance']
    graph, graph_ms = timed(bg.build_graph, regions, 1e-9, required_clearance=clearance)
    graph['planning'] = geometry['planning']
    for role in ('start', 'goal'):
        point = tuple(graph['planning'][role])
        inside = [v['id'] for v in graph['vertices']
                  if bg.point_in_polygon(point, [tuple(p) for p in v['polygon']], 1e-9)]
        graph['planning'][role + '_region'] = inside[0]
        graph['planning'][role + '_regions'] = inside
    _, features_ms = timed(rd.enrich_graph, graph, geometry)
    data, labels_ms = timed(psd.prepare, graph, config, name)
    times = {'acd': acd_ms, 'graph': graph_ms, 'features': features_ms, 'labels': labels_ms}
    return times, python_regions, regions, geometry, graph, data


def check(regions, geometry, graph, data):
    """Correctness checks that do not depend on the timing."""
    free = Polygon(geometry['boundary']).difference(unary_union([Polygon(o) for o in geometry['obstacles']]))
    polygons = [Polygon(r['polygon']) for r in regions['regions']]
    union = unary_union(polygons)
    limit = 2 * geometry['planning']['required_clearance']
    edges = {(e['source'], e['target']) for e in graph['directed_edges']}
    items = data['regions'] + data['connections']
    memberships = [m for item in items for m in item['memberships'].values()]
    return {
        'free_area': free.area,
        'coverage_error': union.symmetric_difference(free).area / free.area,
        'overlap': (sum(p.area for p in polygons) - union.area) / free.area,
        'all_convex': all(abs(p.convex_hull.area - p.area) <= 1e-9 * max(1.0, p.area) for p in polygons),
        'min_portal_width': min(c['portal_width'] for c in data['connections']),
        'portals_wide_enough': all(c['portal_width'] >= limit - 1e-9 for c in data['connections']),
        'sequences_valid': all((a, b) in edges for s in data['sequences']
                               for a, b in zip(s['regions'], s['regions'][1:])),
        'memberships': len(memberships),
        'memberships_missing': sum(m['value'] is None for m in memberships),
    }


def llm_run(data, args, folder, repeat):
    """One scoring pass. Every request is timed; a rejected response ends the pass."""
    calls = []

    def request(task, features, **kwargs):
        start = time.perf_counter()
        record = {'task': task, 'valid': False}
        calls.append(record)
        try:
            answer = sm.validate_answer(sm.ask_ollama(task, features, **kwargs))
            record['valid'] = True
            return answer
        except Exception as error:
            record['error'] = str(error)[:200]
            return {'status': 'insufficient_data', 'score': None, 'reason': 'Rejected response in the test run.'}
        finally:
            record['latency_s'] = time.perf_counter() - start

    output = folder / f"{data['map']}_llm_{repeat:02d}.json"
    output.unlink(missing_ok=True)
    result = sm.score_prepared(data, model=args.model, output=output, base_url=args.base_url,
                               num_ctx=args.num_ctx, request_fn=request)
    scores = {**{r['id']: r['score'] for r in result['regions']},
              **{f"{e['source']}-{e['target']}": e['score'] for e in result['edges']}}
    return {'calls': calls, 'scores': scores, 'flagged': result['review']['flagged_items']}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--maps', nargs='+')
    parser.add_argument('--repeats', type=int, default=10)
    parser.add_argument('--output', type=Path, default=Path('test_plan_results'))
    parser.add_argument('--llm', action='store_true', help='also score with a running Ollama server')
    parser.add_argument('--llm-repeats', type=int, default=10)
    parser.add_argument('--model', default=sm.MODEL)
    parser.add_argument('--base-url', default='http://localhost:11434')
    parser.add_argument('--num-ctx', type=int, default=32768)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    maps = args.maps or sorted(p.parent.name for p in (ROOT / 'research/data').glob('*/map.json'))
    config = psd.load_config()
    machine = {'platform': platform.platform(), 'machine': platform.machine(),
               'python': platform.python_version(), 'numpy': numpy.__version__, 'shapely': shapely.__version__}
    for name in maps:
        source = json.loads(psd.map_path(name).read_text(encoding='utf-8'))
        one_run(copy.deepcopy(source), config, name)  # warm-up, not recorded
        rows = []
        for _ in range(args.repeats):
            times, python_regions, regions, geometry, graph, data = one_run(copy.deepcopy(source), config, name)
            rows.append(times)
        labels = {}
        for item in data['regions'] + data['connections']:
            for label in item['labels']:
                labels[label] = labels.get(label, 0) + 1
        record = {
            'map': name, 'machine': machine, 'repeats': args.repeats, 'times_ms': rows,
            'median_ms': {k: statistics.median(r[k] for r in rows) for k in rows[0]},
            'obstacles': len(geometry['obstacles']),
            'vertices': len(geometry['boundary']) + sum(len(o) for o in geometry['obstacles']),
            'obstacle_ratio': graph['map_metrics']['obstacle_area_ratio'],
            'reference_partition': 'acd2d_reference' in source,
            'python_acd_regions': len(python_regions['regions']),
            'regions': len(data['regions']), 'portals': len(data['connections']),
            'sequences': data['query']['returned_k'], 'labels': labels,
            'checks': check(regions, geometry, graph, data),
            'request_chars': [len(json.dumps({'context': sm.context_for(data), 'item': item}, separators=(',', ':')))
                              for item in (data['regions'][0],)],
        }
        if args.llm:
            record['llm'] = [llm_run(data, args, args.output, i) for i in range(args.llm_repeats)]
            calls = [c for run in record['llm'] for c in run['calls']]
            record['llm_valid_rate'] = sum(c['valid'] for c in calls) / len(calls)
            record['llm_median_latency_s'] = statistics.median(c['latency_s'] for c in calls)
        (args.output / f'{name}.json').write_text(json.dumps(record, indent=1) + '\n', encoding='utf-8')
        print(name, record['regions'], record['portals'],
              {k: round(v, 1) for k, v in record['median_ms'].items()},
              record.get('llm_valid_rate', ''), record.get('llm_median_latency_s', ''), flush=True)


if __name__ == '__main__':
    main()
