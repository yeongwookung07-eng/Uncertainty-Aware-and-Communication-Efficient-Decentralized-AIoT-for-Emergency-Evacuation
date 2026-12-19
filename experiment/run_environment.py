"""Run from the project root with python3 -m experiment.run_environment."""
import argparse
import csv
from pathlib import Path
from environment.simulation import Simulation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--policy', choices=[f'B{i}' for i in range(6)] + ['AEGIS','AEGIS-TabM','AEGIS-DualTabM','AEGIS-v2'], default='B3')
    for name, default in dict(seed=1, people=150, delay=3, fires=1, loss=.3, budget=1., failure=.1).items():
        parser.add_argument('--'+name, type=type(default), default=default)
    parser.add_argument('--server-down', action='store_true')
    parser.add_argument('--outage', type=int, nargs=2, metavar=('START','END'))
    parser.add_argument('--closed-exit', choices=['E0','E1','E2','E3'])
    args = vars(parser.parse_args())
    closed = args.pop('closed_exit')
    if args['policy']=='AEGIS-v2':
        from experiment.cooperative import Cooperative
        args.pop('policy')
        sim = Cooperative(**args)
    elif args['policy'].startswith('AEGIS'):
        from experiment.agents import Agents
        policy = args.pop('policy')
        predictor = 'risk' if policy == 'AEGIS' else 'tabm'
        value_predictor = 'tabm' if policy == 'AEGIS-DualTabM' else 'boosting'
        sim = Agents(predictor, value_predictor, **args)
    else:
        sim = Simulation(**args)
    if closed:
        sim.closed.add(closed)
    path = Path(__file__).parent / 'result' / 'environment_latest.csv'
    path.parent.mkdir(exist_ok=True)
    with path.open('w', newline='') as output:
        for tick in range(300):
            row = sim.step()
            if hasattr(sim, 'signs'):
                row.update(sim.signs)
            if tick == 0:
                writer = csv.DictWriter(output, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            if not sim.people:
                break
    print(row)


if __name__ == '__main__':
    main()
