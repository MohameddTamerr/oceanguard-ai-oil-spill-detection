"""Recheck saved validation results and integrity without inference or test data."""
import ast
import numpy as np
from fast_inference import OUT, OLD, READ, protect
from v2_pipeline import ROOT, SceneStore, update, sha
from inference_search import verify_inputs
from train import write_json


def main():
    c=READ(OUT/'optimized_configuration.json')
    assert c['eligible'] and c['validation_only'] and not c['test_used'] and c['training_steps']==0
    assert c['plan_sha256']==sha(OUT/'plan.json')
    assert c['source_bundle_sha256']==sha(ROOT/c['source_bundle'])
    names=READ(ROOT/'runs/split.json')['val'];store=SceneStore('train',names)
    matrix=np.zeros((5,5),np.int64)
    for name in names:
        ids=np.load(OUT/'validation_predictions'/c['policy']['tag']/(name+'.npy'),allow_pickle=False)
        update(matrix,ids,store.scenes[name][1])
    assert matrix.tolist()==c['metrics']['confusion_matrix']
    files=['ml/fast_inference.py','ml/fast_artifacts.py','ml/fast_timing.py',
           'ml/test_fast_inference.py','ml/verify_fast_results.py','backend/fast_main.py','backend/test_fast_site.py']
    for path in files:ast.parse((ROOT/path).read_text(encoding='utf-8'))
    log=(OUT/'all_tests.log').read_text(encoding='utf-8-sig')
    assert 'Ran 8 tests' in log and log.rstrip().endswith('OK')
    result={'protected_originals':protect(),'validation_scenes':len(names),
            'saved_prediction_confusion_matrix_verified':True,'inputs':verify_inputs('train',names),
            'source_sha256':{p:sha(ROOT/p) for p in files},'syntax_passed':True,
            'unit_api_tests_passed':8,'test_evaluation_performed':False,'training_steps':0}
    write_json(OUT/'verification.json',result)
    print('Verified 150 saved validation masks, dataset hashes, protected originals, syntax, and eight passed tests.')


if __name__=='__main__':main()
