"""Compare the ranked native experiments using the shared PA2 grading rubric.

Run 'development' after all 18 policy variants and the baseline have finished.
Run 'final' after freezing selection.json, measuring the combined file and the
baseline on the held-out inputs, and measuring the combined public run.
Use --public-run to point at an official run.py --all results directory.
"""
import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from score_rubric import aggregate, case_from_summary


MODELS = ('small', 'medium', 'large')
KEYS = dict(zip(MODELS, ('8b', '70b', '400b')))
TRAFFIC = ('sustained', 'shift')
ARMS = {
    'small': ('08', '09', '13', '13b', '16'),
    'medium': ('01', '02', '03', '04', '05', '05b', '06', '07', '11', '12'),
    'large': ('10', '14', '15'),
}


def read(path):
    return json.loads(path.read_bytes())


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temp.replace(path)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def case_name(model, traffic):
    return model + ('-shift' if traffic == 'shift' else '')


class Measurements:
    def __init__(self, lab, baseline):
        self.lab = lab
        self.baseline = baseline
        self.binary = read(baseline / '.runtime/manifest.json')['binary_sha256']

    @lru_cache(maxsize=None)
    def policy(self, arm):
        if arm == 'base':
            return self.baseline / 'student.py'
        if arm == 'final':
            return self.lab / 'results-review/ML_Systems-PA2/student.py'
        rank = int(arm[:2])
        trees = list(self.lab.glob(f'{rank:02d}-*'))
        require(len(trees) == 1, f'Expected one worktree for {arm}: {trees}')
        filename = ((self.lab / f'alt{rank}.txt').read_text().strip()
                    if arm.endswith('b') else 'student.py')
        return trees[0] / 'ML_Systems-PA2' / filename

    @lru_cache(maxsize=None)
    def source_hash(self, arm):
        return sha256(self.policy(arm))

    @lru_cache(maxsize=None)
    def expected_input(self, model, traffic, seed):
        name = case_name(model, traffic)
        path = (self.baseline / 'public/cases' / f'{name}.json' if seed == 101 else
                self.lab / 'inputs' / f'{name}-s{seed}.json')
        case = read(path)
        identity = (case['model_size'], case['family'], int(case['seed']))
        require(identity == (KEYS[model], traffic, seed), f'Unexpected input identity in {path}')
        return case['id'], sha256(path)

    def official(self, summary, model, traffic, seed, where):
        audit = summary['native_audit']
        require(summary['status'] == 'complete' and summary['metrics']['complete'] is True
                and summary['timing_cache_used'] is False
                and summary['native_binary_sha256'] == self.binary
                and audit['resource_intervals_verified'] is True
                and audit['release_times_verified'] is True
                and audit['resource_overlap_violations'] == 0
                and audit['submitted_nodes'] == audit['completed_nodes'] > 0,
                f'Incomplete native audit: {where}')
        return case_from_summary(summary['learning_score'], model=KEYS[model],
                                 traffic=traffic, seed=str(seed))

    @lru_cache(maxsize=None)
    def case(self, arm, model, traffic, seed):
        name = case_name(model, traffic)
        folder = self.lab / 'measurements' / arm / f'{name}-{seed}'
        expected_hash = self.source_hash(arm)
        case_id, input_hash = self.expected_input(model, traffic, seed)
        complete = []
        for summary_path in sorted(folder.glob('native-*/summary.json')):
            run = summary_path.parent
            manifest, outer = read(run / 'run.json'), read(summary_path)
            if manifest['policy_sha256'] != expected_hash or outer.get('complete') is not True:
                continue
            require(manifest['check_only'] is False and sha256(run / 'student.py') == expected_hash,
                    f'Unexpected policy/check-only run: {run}')
            require(len(outer['cases']) == 1, f'Expected one case in {run}')
            row = outer['cases'][0]
            require(row['status'] == 'complete' and row['case'] == case_id
                    and row['input_sha256'] == input_hash, f'Unpaired input or failure: {run}')
            summaries = list(run.glob('01-*/official_summary.json'))
            require(len(summaries) == 1, f'Expected one official summary in {run}')
            case_dir = summaries[0].parent
            require(sha256(case_dir / 'input.json') == input_hash,
                    f'Unexpected saved input: {case_dir}')
            official = read(summaries[0])
            require(row['per_class'] == official['learning_score']['per_class']
                    and row['score'] == official['learning_score']['automated_score_100']
                    and row['native_binary_sha256'] == self.binary
                    and row['timing_cache_used'] is False, f'Outer summary differs from native result: {run}')
            complete.append(self.official(official, model, traffic, seed, run))
        require(complete, f'Missing complete matching run for {arm}, {name}, seed {seed}')
        require(all(row == complete[0] for row in complete), f'Conflicting repeated runs in {folder}')
        return complete[0]

    def score(self, choices, seeds):
        rows = [self.case(choices[model], model, traffic, seed)
                for model in choices for traffic in TRAFFIC for seed in seeds]
        return pool(rows, tuple(choices), seeds)

    def public_run(self, path):
        package, manifest = read(path / 'summary.json'), read(path / 'run.json')
        policy_hash = self.source_hash('final')
        required = {case_name(m, t) for m in MODELS for t in TRAFFIC}
        require(package['schema'] == 'pa2-tp-suite-v2' and set(manifest['cases']) == required
                and len(package['cases']) == len(required)
                and {row['case'] for row in package['cases']} == required
                and all(row['status'] == 'complete' for row in package['cases'])
                and manifest['check_only'] is False and manifest['policy_sha256'] == policy_hash
                and sha256(path / 'student.py') == policy_hash, f'Unexpected public suite: {path}')
        rows = []
        for model in MODELS:
            for traffic in TRAFFIC:
                case_id, input_hash = self.expected_input(model, traffic, 101)
                folder = path / case_name(model, traffic)
                summary = read(folder / 'summary.json')
                require(summary['case_id'] == case_id and summary['policy_sha256'] == policy_hash
                        and summary['case_sha256'] == sha256(folder / 'input.json') == input_hash,
                        f'Public source or input mismatch in {folder}')
                rows.append(self.official(summary, model, traffic, 101, folder))
        result = pool(rows, MODELS, [101])
        # The public CLI labels these strata small/medium/large, steady/shift and public.
        by_model = {key: model for model, key in KEYS.items()}
        cli_rows = [dict(row, model=by_model[row['model']], seed='public',
                         traffic='steady' if row['traffic'] == 'sustained' else 'shift')
                    for row in rows]
        cli_result = aggregate(cli_rows, expected_seeds=['public'])
        require(cli_result == package['overall_score'], f'Public official suite disagrees with reaggregation: {path}')
        return result


def pool(rows, models, seeds):
    return aggregate(rows, expected_models=tuple(KEYS[m] for m in models),
                     expected_traffic=TRAFFIC, expected_seeds=list(map(str, seeds)))


def describe(score, model):
    key = KEYS[model]
    return dict(steady=score['details'][key]['sustained']['score'],
                shift=score['details'][key]['shift']['score'], model=score['model_scores'][key])


def paired(differences):
    return {'wins': sum(v > 0 for v in differences), 'ties': sum(v == 0 for v in differences),
            'losses': sum(v < 0 for v in differences), 'deltas': differences}


def compact(score):
    return dict(overall=score['raw_score'], models={m: describe(score, m) for m in MODELS})


def development(data, protocol, output):
    seeds = protocol['selection_seeds']
    diag = protocol['previously_inspected_diagnostic_seeds']
    originals = dict.fromkeys(MODELS, 'base')
    base = data.score(originals, seeds)
    public_base = data.score(originals, [101])
    rows, selected = [], {}
    for model in MODELS:
        model_rows = []
        original = describe(base, model)['model']
        single_base = [describe(data.score({model: 'base'}, [s]), model)['model'] for s in seeds]
        for arm in ('base', *ARMS[model]):
            choices = dict(originals, **{model: arm})
            pooled = data.score(choices, seeds)
            values = describe(pooled, model)
            single = [describe(data.score({model: arm}, [s]), model)['model'] for s in seeds]
            public = data.score(choices, [101])
            model_rows.append({
                'arm': arm, 'target': model, 'policy_sha256': data.source_hash(arm),
                **values, 'model_delta': values['model'] - original,
                'overall': pooled['raw_score'], 'overall_delta': pooled['raw_score'] - base['raw_score'],
                'public': {**describe(public, model), 'overall': public['raw_score']},
                'previous_seed_model_scores': {str(s): describe(data.score({model: arm}, [s]), model)['model']
                                               for s in diag},
                'paired': paired([v - b for v, b in zip(single, single_base)])
            })
        # Stable max implements the predefined preference for baseline, then earlier arm/variant.
        best = max(model_rows, key=lambda row: row['model'])
        selected[model] = {name: best[name] for name in ('arm', 'model', 'policy_sha256')}
        rows.extend(model_rows)
    rows.sort(key=lambda row: (0, MODELS.index(row['target'])) if row['arm'] == 'base'
              else (int(row['arm'][:2]), int(row['arm'].endswith('b'))))
    winner = {m: selected[m]['arm'] for m in MODELS}
    freeze = {'selection_seeds': seeds, 'choices': selected, 'protocol_sha256': sha256(protocol_path()),
              'native_binary_sha256': data.binary}
    target = output / 'selection.json'
    if target.exists():
        require(read(target) == freeze, f'Different frozen choices exist in {target}')
    else:
        write(target, freeze)
    write(output / 'development.json', {
        'selection_seeds': seeds, 'diagnostics_only': [101, *diag], 'baseline': compact(base),
        'public_baseline': compact(public_base), 'arms': rows, 'choices': winner,
        'combined_from_independent_model_cases': compact(data.score(winner, seeds)),
        'public_combined_from_independent_model_cases': compact(data.score(winner, [101])),
    })
    print('target   arm   steady    shift    model    delta   public      dev    W/T/L')
    for row in rows:
        print(f"{row['target']:6} {row['arm']:>4} {row['steady']:8.4f} {row['shift']:8.4f} "
              f"{row['model']:8.4f} {row['model_delta']:+8.4f} {row['public']['overall']:8.4f} "
              f"{row['overall']:8.4f}  {row['paired']['wins']}/{row['paired']['ties']}/{row['paired']['losses']}")
    print('Selected', winner)


def final(data, protocol, output, public_run):
    selection = read(output / 'selection.json')
    require(selection['selection_seeds'] == protocol['selection_seeds']
            and selection['protocol_sha256'] == sha256(protocol_path())
            and selection['native_binary_sha256'] == data.binary, 'Unexpected frozen selection/protocol')
    selected = {}
    for model in MODELS:
        entry = selection['choices'][model]
        require(entry['arm'] in ('base', *ARMS[model])
                and data.source_hash(entry['arm']) == entry['policy_sha256'],
                f'Selected source changed for {model}')
        selected[model] = entry['arm']
    base, combined = dict.fromkeys(MODELS, 'base'), dict.fromkeys(MODELS, 'final')
    public = data.public_run(public_run) if public_run else data.score(combined, [101])
    expected_public = data.score(selected, [101])
    require(public['model_scores'] == expected_public['model_scores']
            and public['details'] == expected_public['details'],
            'Public combined policy differs from selected component performance')
    seeds = protocol['held_out_seeds']
    reference, candidate = data.score(base, seeds), data.score(combined, seeds)
    singles = []
    for seed in seeds:
        ref, cand = data.score(base, [seed]), data.score(combined, [seed])
        singles.append({'seed': seed, 'base': compact(ref), 'final': compact(cand),
                        'delta': cand['raw_score'] - ref['raw_score']})
    report = {
        'selected': selected, 'final_policy_sha256': data.source_hash('final'),
        'selection_sha256': sha256(output / 'selection.json'), 'held_out_seeds': seeds,
        'held_out': {'baseline': compact(reference), 'final': compact(candidate),
                     'delta': candidate['raw_score'] - reference['raw_score'],
                     'paired_overall': paired([row['delta'] for row in singles]), 'per_seed': singles,
                     'pooled_class_details': {'base': reference['details'], 'final': candidate['details']}},
        'public': {'baseline': compact(data.score(base, [101])), 'final': compact(public),
                   'matches_selected_components': True},
    }
    write(output / 'final.json', report)
    print(f"Held-out {reference['raw_score']:.6f} -> {candidate['raw_score']:.6f}; "
          f"public {report['public']['baseline']['overall']:.6f} -> {public['raw_score']:.6f}")


def protocol_path():
    return Path(__file__).with_name('protocol.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('development', 'final'))
    parser.add_argument('--lab', type=Path, default=ROOT.parents[1])
    parser.add_argument('--baseline-root', type=Path, help='Original ML_Systems-PA2 checkout')
    parser.add_argument('--output', type=Path, default=Path(__file__).parent)
    parser.add_argument('--public-run', type=Path, help='Final policy official run.py --all directory')
    args = parser.parse_args()
    baseline = args.baseline_root
    if not baseline:
        trees = subprocess.check_output(['git', '-C', str(ROOT), 'worktree', 'list', '--porcelain'], text=True)
        baseline = Path(trees.splitlines()[0].removeprefix('worktree ')) / 'ML_Systems-PA2'
    data = Measurements(args.lab.resolve(), baseline.resolve())
    protocol = read(protocol_path())
    if args.mode == 'development':
        development(data, protocol, args.output)
    else:
        final(data, protocol, args.output, args.public_run)


if __name__ == '__main__':
    main()
