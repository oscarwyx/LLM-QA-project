"""python -m genqa prepare / run / report / pretrained."""
import argparse
import json
import os


def main():
    parser = argparse.ArgumentParser(description='SQuAD 1.1: baseline / prompting / LoRA joint search')
    parser.add_argument('command', choices=['prepare','run','report','pretrained'])
    parser.add_argument('--config',default='configs/experiment.json')
    parser.add_argument('--raw-dir',help='Optional cache containing the four source files')
    parser.add_argument('--model-dir',help='Optional model cache at the pinned revision')
    parser.add_argument('--run-dir',help='Run directory required by report')
    parser.add_argument('--smoke',action='store_true',help='Smoke test: 64/8/8 questions and one trajectory; not a formal result')
    parser.add_argument('--published-dir',default='published/search_winner',help='Published weights and fixed evaluation data')
    parser.add_argument('--split',choices=['train','validation','test'],default='test',help='Split to re-evaluate with published weights')
    parser.add_argument('--verify-only',action='store_true',help='Verify published files without GPU use or downloads')
    args = parser.parse_args()
    if args.verify_only and args.command != 'pretrained':
        parser.error('--verify-only is only valid for pretrained')
    if args.smoke and args.command != 'run':
        parser.error('--smoke is only valid for run')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    from .workflow import read_config, prepare_experiment, run_experiment
    if args.command == 'prepare':
        if args.smoke:
            parser.error('--smoke is only valid for run')
        root, config = read_config(args.config)
        prepare_experiment(root,config,raw_dir=args.raw_dir,model_dir=args.model_dir)
    elif args.command == 'run':
        run_experiment(args.config,raw_dir=args.raw_dir,model_dir=args.model_dir,smoke=args.smoke)
    elif args.command == 'report':
        if not args.run_dir:
            parser.error('report requires --run-dir')
        from .report import make_report
        print(make_report(args.run_dir))
    else:
        from .pretrained import verify_published, evaluate_published
        root, _ = read_config(args.config)
        if args.verify_only:
            result = verify_published(root,args.published_dir,model_dir=args.model_dir)
            print(json.dumps(result,ensure_ascii=False,indent=2))
        else:
            result = evaluate_published(root,args.published_dir,split=args.split,model_dir=args.model_dir)
            print(json.dumps(result['metrics']['overall'],ensure_ascii=False,indent=2))
            print('Published-model evaluation results: ',result['run_dir'])


if __name__ == '__main__':
    main()
