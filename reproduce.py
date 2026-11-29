import argparse
import csv
import hashlib
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

GAPS = (0, 0.5, 1, 2)
AGES = (0, 0.8, 1.2, 2)
METHODS = ('cv_two_points', 'mlp_random', 'mlp_random_age',
           'mlp_tail', 'mlp_tail_age', 'cv_three_points')
HASHES = {
    'eth': 'd452ae2185ecb1164c2fdf31e75f6236f4c2ffc02c751a6b2ae921740cbc60d1',
    'hotel': '2b8577595204a6b780b80258fd50da35adb7293e3e06ad6f8e1b60965e7dde6e',
}

def read_tracks(path, scene):
    if hashlib.sha256(path.read_bytes()).hexdigest() != HASHES[scene]:
        raise ValueError(f'Unexpected dataset bytes: {path}')
    tracks = defaultdict(dict)
    for frame, ident, x, _, y, *_ in np.loadtxt(path):
        tracks[int(ident)][int(frame)] = np.array([x, y])
    return tracks

def load(scene, tracks):
    stride = 6 if scene == 'eth' else 10
    data, keys = [], []
    for ident, track in tracks.items():
        windows, frames = [], []
        for frame in sorted(track):
            if all(frame + stride * k in track for k in range(-7, 3)):
                history = np.stack([track[frame + stride*k] for k in range(-7, 1)])
                target = .75 * track[frame+stride] + .25 * track[frame+2*stride]
                windows.append((history, target))
                frames.append(frame)
        if windows:
            data.append(windows)
            keys.append((ident, frames[(len(frames)-1)//2]))
    return data, keys

def first_experiment(tracks):
    keys, rows = [], []
    for ident, track in tracks.items():
        candidates = [f for f in sorted(track) if all(f+6*k in track for k in range(-6,3))]
        if not candidates:
            continue
        frame = candidates[(len(candidates)-1)//2]
        target = .75*track[frame+6]+.25*track[frame+12]
        errors = []
        for missing in (0, 2, 3, 5):
            last = frame - 6*missing
            velocity = (track[last]-track[last-6])/.4
            errors.append(np.linalg.norm(track[last]+velocity*(.5+.4*missing)-target))
        keys.append((ident, frame))
        rows.append(errors)
    return keys, np.array(rows)

def third_experiment(data):
    errors = []
    for windows in data:
        history, target = windows[(len(windows)-1)//2]
        row = []
        for missing in (0, 2, 3, 5):
            last = 7-missing
            velocity = (history[last]-history[last-2])/.8
            row.append(np.linalg.norm(history[last]+velocity*(.5+.4*missing)-target))
        errors.append(row)
    return np.array(errors)

def example(history,target,keep,age):
    j=np.flatnonzero(keep)
    origin=history[j[-1]]
    offsets=np.zeros_like(history)
    offsets[j]=history[j]-origin
    x=np.r_[offsets.ravel(),keep.astype(float)]
    elapsed=(7-j[-1])*.4
    if age:x=np.r_[x,elapsed]
    velocity=(history[j[-1]]-history[j[-2]])/((j[-1]-j[-2])*.4)
    cv=np.linalg.norm(origin+velocity*(.5+elapsed)-target)
    return x,target-origin,cv

def samples(data,tail,age,training):
    rng=np.random.default_rng(2303)
    out=[[] for _ in range(4)]
    for windows in data:
        chosen=windows if training else [windows[(len(windows)-1)//2]]
        for h,y in chosen:
            for i,k in enumerate((0,2,3,5)):
                keep=np.ones(8,dtype=bool)
                if k:
                    removal=rng.choice(8,k,replace=False) if training and not tail else np.arange(8-k,8)
                    keep[removal]=False
                out[i].append(example(h,y,keep,age))
    return [(np.stack(x),np.stack(y),np.array(cv)) for x,y,cv in (zip(*batch) for batch in out)]


def main():
    parser = argparse.ArgumentParser(description='Reproduce the three trajectory experiments.')
    parser.add_argument('--eth', type=Path, required=True)
    parser.add_argument('--hotel', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('results'))
    args = parser.parse_args()
    tracks = {name: read_tracks(getattr(args, name), name) for name in ('eth', 'hotel')}
    scenes, keys = {}, {}
    for name, data in tracks.items():
        scenes[name], keys[name] = load(name, data)
    report={}
    errors={}
    for scene,test in scenes.items():
        train=scenes['hotel' if scene=='eth' else 'eth']
        arr=[]
        for tail,age in ((False,False),(False,True),(True,False),(True,True)):
            tr=samples(train,tail,age,True)
            model=make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=(32,32),solver='adam',max_iter=160,batch_size=128,random_state=2303,tol=0,n_iter_no_change=160))
            model.fit(np.concatenate([x for x,y,cv in tr]),np.concatenate([y for x,y,cv in tr]))
            te=samples(test,tail,age,False)
            arr.append(np.stack([np.linalg.norm(model.predict(x)-y,axis=1) for x,y,cv in te],axis=1))
        arr.insert(0,np.stack([cv for x,y,cv in te],axis=1))
        errors[scene]=np.stack(arr)
        report[scene]={'n':len(test),'train_windows':sum(map(len,train)),'median':np.median(errors[scene],axis=1).tolist()}
    pooled=np.concatenate(list(errors.values()),axis=1)
    delta=pooled[4]-pooled[1]
    rng=np.random.default_rng(2303)
    ids=np.concatenate([rng.integers(0,len(scenes['eth']),(10000,len(scenes['eth']))),len(scenes['eth'])+rng.integers(0,len(scenes['hotel']),(10000,len(scenes['hotel'])))],axis=1)
    report['pooled']={'median':np.median(pooled,axis=1).tolist(),'delta':np.median(delta,axis=0).tolist(),'ci':np.quantile(np.median(delta[ids],axis=1),[.025,.975],axis=0).tolist()}
    first_keys, first = first_experiment(tracks['eth'])
    first_draws = np.random.default_rng(2303).integers(0, len(first), (10000, len(first)))
    first_delta = first-first[:, [0]]
    third = {name: third_experiment(data) for name, data in scenes.items()}
    pooled_third = np.concatenate(list(third.values()))
    third_delta = pooled_third-pooled[0]

    def stats(differences, draws):
        bootstrap = np.median(differences[draws], axis=1)
        return {
            'median': np.median(differences, axis=0).tolist(),
            'ci': np.quantile(bootstrap, [.025, .975], axis=0).tolist(),
        }

    report['first'] = {
        'n': len(first), 'quartiles': np.quantile(first, [.25, .5, .75], axis=0).tolist(),
        'paired_differences': stats(first_delta, first_draws),
    }
    report['third'] = {
        'n': len(pooled_third), 'two_points': np.median(pooled[0], axis=0).tolist(),
        'three_points': np.median(pooled_third, axis=0).tolist(),
        'paired_differences': stats(third_delta, ids),
    }
    report['effects'] = {
        'tail_mask': stats(pooled[3]-pooled[1], ids),
        'age_after_tail_mask': stats(pooled[4]-pooled[3], ids),
    }
    changes = []
    for data in scenes.values():
        for windows in data:
            h,y = windows[(len(windows)-1)//2]
            changes.append(np.linalg.norm((y-h[-1])/.5-(h[2]-h[0])/.8))
    report['speed_groups'] = {}
    changes = np.array(changes)
    for threshold in (.4, .5, .6):
        report['speed_groups'][str(threshold)] = []
        for mask in (changes<threshold, changes>=threshold):
            err = pooled[:, mask, 3]
            report['speed_groups'][str(threshold)].append({
                'n': int(mask.sum()), 'median': np.median(err, axis=1).tolist(),
                'adapted_wins_share': float((err[4]<err[0]).mean()),
            })

    def write_errors(writer, experiment, scene, sample_keys, method, values):
        for (ident, frame), errors_per_gap in zip(sample_keys, values, strict=True):
            for gap, age, error in zip(GAPS, AGES, errors_per_gap, strict=True):
                writer.writerow((experiment, scene, ident, frame, gap, age, method, f'{error:.12f}'))

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output/'trajectory_errors.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(('experiment','scene','pedestrian_id','forecast_frame',
                         'occlusion_s','observation_age_s','method','error_m'))
        write_errors(writer, 1, 'eth', first_keys, METHODS[0], first)
        for name, names in keys.items():
            for method, errors_by_gap in zip(METHODS[:5], errors[name], strict=True):
                write_errors(writer, 2, name, names, method, errors_by_gap)
            write_errors(writer, 3, name, names, METHODS[0], errors[name][0])
            write_errors(writer, 3, name, names, METHODS[5], third[name])
    (args.output/'summary.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(f'Wrote results to {args.output}')


if __name__ == "__main__":
    main()
