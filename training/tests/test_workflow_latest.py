"""Mock tests for workflow ordering and published-weight protection."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from genqa import engine, hpo, workflow


class LatestWorkflowTests(unittest.TestCase):
    def setUp(self):
        # Mock optional plotting/table dependencies; test control flow only.
        fake_pandas = SimpleNamespace(DataFrame=lambda *args, **kwargs:
                                      SimpleNamespace(to_csv=lambda *a, **k: None))
        fake_report = SimpleNamespace(metric_rows=lambda metrics, method, phase:
                         {'method':method, 'phase':phase, 'n':metrics['overall']['n'],
                          'EM (%)':metrics['overall']['em'], 'F1 (%)':metrics['overall']['f1']})
        optional_modules = patch.dict('sys.modules', {'pandas':fake_pandas, 'genqa.training_report':fake_report})
        optional_modules.start()
        self.addCleanup(optional_modules.stop)
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.run = self.root / 'runs/joint_test'
        self.run.mkdir(parents=True)
        self.search = {'seeds':[17], 'learning_rates':[0.0001, 0.0004],
                       'effective_batches':[8], 'fractions':[1.0],
                       'training_data':{'seed':17, 'train_examples':2048, 'epochs':2,
                                        'max_seq_length':768, 'max_train_tokens':1000000}}
        self.config = {'training':dict(self.search['training_data']), 'model':{'id':'fixture'},
                       'runtime':{'precision':'auto', 'strict_determinism':True},
                       'evaluation':{'batch_size':4}, 'paths':{'runs':'runs'}}
        self.prepared = {'root':self.root, 'config':self.config, 'smoke':True,
                         'model_dir':self.root/'model', 'tokenizer':'fixture tokenizer',
                         'baseline':{'instruction':'short answer'},
                         'splits':{s:[{'id':s}] for s in ('train','validation','test')}}
        adapter = self.run/'search/trial/checkpoint'
        adapter.mkdir(parents=True)
        (adapter/'adapter_model.safetensors').write_bytes(b'fixture only')
        engine.save_json(adapter/'adapter_config.json', {'fixture':True})
        self.chosen = {'seed':17, 'adapter_dir':str(adapter), 'adapter_sha256':engine.file_sha256(adapter/'adapter_model.safetensors'),
                       'validation_n':1, 'em':50., 'f1':75.}
        self.selection = {'winner':{'checkpoints':[self.chosen], 'seeds':[17]}}
        engine.save_json(self.run/'search/selection_frozen_before_test.json', self.selection)

    def test_search_only_receives_train_and_validation_and_freezes_selection(self):
        # Search requires a fresh directory; existing outputs cannot be reused.
        fresh_run = self.root/'runs/new'
        fresh_run.mkdir()
        record = {'fraction':1.0}
        with patch.object(engine, 'tokenize_training_rows', return_value=['tokens']), \
             patch.object(hpo, 'make_checkpoint_plan', return_value={'full_horizon_tokens':100}), \
             patch.object(hpo, 'train_trajectory') as train, \
             patch.object(hpo, 'evaluate_trajectory', side_effect=[[record], [record]]) as evaluate, \
             patch.object(hpo, 'select_best', return_value=self.selection) as choose:
            records, selection, total = workflow.search_lora(self.prepared, fresh_run, self.search)
        self.assertEqual(len(records), 2)
        self.assertEqual(total, 200)
        for call in train.call_args_list:
            self.assertIs(call.args[0], self.prepared['splits']['train'])
        for call in evaluate.call_args_list:
            self.assertIs(call.args[1], self.prepared['splits']['validation'])
        choose.assert_called_once_with(records, expected_seeds=(17,))
        self.assertEqual(engine.load_json(fresh_run/'search/selection_frozen_before_test.json'), selection)

    def test_changed_selection_is_rejected_before_loading_model(self):
        changed = deepcopy(self.selection)
        changed['winner']['checkpoints'][0]['f1'] = 100.
        with patch.object(engine, 'load_model') as load:
            with self.assertRaisesRegex(ValueError, 'Frozen'):
                workflow.evaluate_winner(self.prepared, self.run, changed)
        load.assert_not_called()

    def test_winner_evaluation_uses_frozen_checkpoint_train_then_test(self):
        with patch.object(engine, 'load_model', return_value=object()) as load, \
             patch.object(engine, 'evaluate', return_value={'overall':{'n':1,'em':40.,'f1':60.}}) as evaluate, \
             patch.object(engine, 'free_memory'), \
             patch.object(engine, 'train_lora') as old_train:
            rows = workflow.evaluate_winner(self.prepared, self.run, self.selection)
        self.assertEqual([r['phase'] for r in rows], ['validation','train','test'])
        self.assertEqual(rows[0]['F1 (%)'], 75.)
        self.assertEqual(load.call_args.kwargs['adapter_dir'], Path(self.chosen['adapter_dir']))
        self.assertEqual([c.args[2] for c in evaluate.call_args_list],
                         [self.prepared['splits']['train'], self.prepared['splits']['test']])
        old_train.assert_not_called()

    def test_export_preserves_published_and_rejects_other_run_checkpoint(self):
        sentinel = self.root/'published/search_winner/adapter/adapter_model.safetensors'
        sentinel.parent.mkdir(parents=True)
        sentinel.write_bytes(b'keep teammates weights')
        best = workflow.export_winner(self.prepared, self.run, self.selection, self.search)
        self.assertEqual((best/'adapter_model.safetensors').read_bytes(), b'fixture only')
        self.assertEqual(sentinel.read_bytes(), b'keep teammates weights')
        self.assertTrue((self.run/'best_adapter.zip').is_file())
        changed = deepcopy(self.selection)
        changed['winner']['checkpoints'][0]['adapter_dir'] = str(sentinel.parent)
        engine.save_json(self.run/'search/selection_frozen_before_test.json', changed)
        with self.assertRaisesRegex(ValueError, 'another run'):
            workflow.export_winner(self.prepared, self.run, changed, self.search)
        self.assertEqual(sentinel.read_bytes(), b'keep teammates weights')

    def test_command_run_routes_to_search_and_never_old_fixed_training(self):
        from genqa import report
        engine.save_json(self.root/'configs/joint_search.json', self.search)
        fake_model = SimpleNamespace(parameters=lambda:iter([SimpleNamespace(dtype='fixture')]))
        rows = [{'method':'Baseline','phase':'test','n':1,'EM (%)':1.,'F1 (%)':2.}]
        with patch.object(workflow, 'read_config', return_value=(self.root,self.config)), \
             patch.object(workflow, 'setup_reproducibility', return_value={}), \
             patch.object(workflow, 'check_cuda', return_value={}), \
             patch.object(workflow, 'new_run', return_value=self.run), \
             patch.object(workflow, 'prepare_experiment', return_value=self.prepared), \
             patch.object(workflow, 'record_run'), \
             patch.object(workflow, 'evaluate_method', return_value=rows) as evaluate_methods, \
             patch.object(workflow, 'search_lora', return_value=([{}],self.selection,200)) as search, \
             patch.object(workflow, 'evaluate_winner', return_value=rows) as winner, \
             patch.object(workflow, 'export_winner') as export, \
             patch.object(engine, 'load_model', return_value=fake_model), \
             patch.object(engine, 'free_memory'), \
             patch.object(engine, 'train_lora') as old_train, \
             patch.object(report, 'make_report'):
            result = workflow.run_experiment(smoke=True)
        self.assertEqual(result,self.run)
        self.assertEqual([c.args[3] for c in evaluate_methods.call_args_list], ['Baseline','Prompting'])
        search.assert_called_once()
        winner.assert_called_once_with(self.prepared,self.run,self.selection)
        export.assert_called_once()
        old_train.assert_not_called()
        self.assertEqual(engine.load_json(self.run/'status.json')['kind'], 'joint_search')


if __name__ == '__main__':
    unittest.main()
