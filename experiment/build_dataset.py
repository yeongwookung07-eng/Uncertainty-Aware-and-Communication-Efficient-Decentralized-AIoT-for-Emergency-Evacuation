"""Run python3 -m experiment.build_dataset from the project root."""
import csv
import gzip
import random
import statistics
import zipfile
from collections import defaultdict
from math import dist
from pathlib import Path

from environment.simulation import Simulation

DATA = Path(__file__).resolve().parents[1] / 'data'
OUTPUT = DATA / 'generated'
SPLITS = [('train', 1000, (1, 2, 3)), ('validation', 200, (4,)), ('test', 300, (5,))]


def walking_times():
    tracks = defaultdict(list)
    for line in (DATA / 'bottleneck.txt').read_text().splitlines():
        person, frame, x, y = line.split()
        tracks[int(person)].append((int(frame), (float(x), float(y))))
    speeds = {}
    for person, points in tracks.items():
        steps = [dist(a, b) for (i, a), (j, b) in zip(points, points[1:]) if j == i + 1]
        if steps:
            speeds[person] = statistics.mean(steps)
    return speeds


def profiles():
    curves = {}
    with zipfile.ZipFile(DATA / 'room.zip') as archive:
        for name in sorted(archive.namelist()):
            if '/FFoam' not in name:
                continue
            series = []
            for line in archive.read(name).decode('latin1').splitlines()[1:]:
                fields = line.split('\t')
                if len(fields) >= 14 and fields[3].strip() and fields[13].strip():
                    series.append((float(fields[3]), float(fields[13])))
            low, high = min(series)[0], max(series)[0]
            peak = max(s for _, s in series)
            curves[Path(name).stem] = [((t-low)/(high-low), max(0, s/peak)) for t, s in series]
    return curves


class DatasetSimulation(Simulation):
    def fire(self):
        # Compress a measured source profile onto the synthetic episode timeline.
        index = min(len(self.curve)-1, int(self.time * self.rate * len(self.curve)))
        for node in self.sources:
            self.heat[node], self.smoke[node] = self.curve[index]
        super().fire()


def episode(seed, curves, paces, writer, metadata):
    rng = random.Random(seed)
    trace = rng.choice(list(curves))
    delay = rng.choice([0, 1, 3, 5, 10, 20, 30])
    loss = rng.choice([0, .1, .3, .5, .7, .9, 1])
    failure = rng.choice([0, .1, .3, .5])
    budget = rng.choice([1, .75, .5, .25, .1, .05])
    outage = (15, 25) if rng.random() < .25 else None
    count = rng.randint(100, 300)
    sim = DatasetSimulation('B2', seed, count, loss, delay, budget, failure,
                            fires=rng.randint(1, 3), outage=outage)
    sim.curve = curves[trace]
    sim.rate = 1 / rng.randint(30, 90)
    sim.pace = rng.choices(paces, k=count)
    if rng.random() < .5:
        sim.closed.add(f'E{rng.randrange(4)}')
    metadata.writerow([seed, trace, sim.rate, count, ' '.join(sim.sources),
                       ' '.join(sim.closed), ' '.join(sorted(sim.failed)), delay,
                       loss, failure, budget, bool(outage)])
    targets = defaultdict(list)
    for second in range(1, 61):
        if second > 40:
            sim.time += 1
            sim.fire()
        else:
            sim.step()
            for node in sim.sensors:
                reading = sim.views['server'].get(node)
                features = ['', '', '', '', '']
                if reading:
                    features = [round(reading.temperature, 3), round(reading.smoke, 5),
                                round(reading.slope, 5), reading.crowd, second-reading.time]
                eta = rng.choice([1, 3, 5, 10, 20])
                targets[second+eta].append([seed, second, node, *features, delay, loss,
                                            budget, int(bool(outage and 15 <= second < 25)), eta])
        for row in targets.pop(second, []):
            node = row[2]
            unsafe = (sim.heat[node]+sim.smoke[node])/2 >= .6
            writer.writerow([*row, int(unsafe)])


def main():
    OUTPUT.mkdir(exist_ok=True)
    speeds = walking_times()
    curves = profiles()
    seed = 0
    for split, size, groups in SPLITS:
        traces = {k: v for k,v in curves.items() if int(k[6]) in groups}
        subset = [v for k,v in speeds.items() if (k-1) % 5 + 1 in groups]
        reference = statistics.median(subset)
        paces = [max(.65, min(2, reference/v)) for v in subset if v > 0]
        path = OUTPUT / f'{split}.csv.gz'
        with gzip.open(path, 'wt', compresslevel=2, newline='') as data, (
            OUTPUT / f'{split}_scenarios.csv').open('w', newline='') as scenarios:
            writer = csv.writer(data)
            metadata = csv.writer(scenarios)
            writer.writerow('scenario second sensor temperature smoke risk_delta crowd age delay loss budget outage eta future_unsafe'.split())
            metadata.writerow('scenario trace rate people fires closed failed delay loss failure budget outage'.split())
            for _ in range(size):
                seed += 1
                episode(seed, traces, paces, writer, metadata)
        print(split, size, flush=True)


if __name__ == '__main__':
    main()
