import argparse
import os

import yaml

from data.dataset import cacheDataSet
from data.test import test
from evaluate import evaluate
from train_filter import train as train_filter
from train_25d import train as train_25d

def parse_arguments():
    parser = argparse.ArgumentParser('')
    parser.add_argument('--test', action='store_true')
    parser.add_argument('--train', action='store_true')
    parser.add_argument('--cache', action='store_true')
    parser.add_argument('--inference', action='store_true')
    parser.add_argument('-f', required=False, type=os.path.abspath, help='Path to a config .yml file')
    parser.add_argument('--evaluate', action='store_true')
    return parser.parse_args()

def main():
    args = parse_arguments()
    if args.test:
        test()
    elif args.train:
        if not args.f:
            raise RuntimeError('No path to config file provided')
        with open(args.f, 'r') as handle:
            config = yaml.full_load(handle)

        model_type = config.get('model_type', None)
        print(f'Training {config["name"]}')
        if model_type == 'Filter':
            train_filter(config)
        elif model_type == 'Slice':
            train_25d(config)
        else:
            raise NotImplementedError('Specified model type not available')
    elif args.inference:
        pass
    elif args.cache:
        cacheDataSet()
    elif args.evaluate:
        with open(args.f, 'r') as handle:
            evaluate(yaml.full_load(handle))
    else:
        raise RuntimeError('No known argument provided')

if __name__ == '__main__':
    main()
    
