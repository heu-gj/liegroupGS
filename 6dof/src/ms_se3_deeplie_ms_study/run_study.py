"""Phases D/E/F CPU runner. Existing artifacts are never overwritten."""
import json,os,traceback,unittest
from .common import CODE,OUT,write,cpu_setup
from .experiments import experiment
from .validation import validation
from .spd_study import run as spd_run
from . import tests

def main():
    cpu_setup()
    cfg=json.loads((CODE/'study_config.json').read_text())
    if (OUT/'study_summary.json').exists():raise FileExistsError('Do not overwrite prior study')
    phase='D'
    try:
        write('experiment_config.json',cfg)
        phase='E';experiment(cfg)
        phase='F';counts=validation(cfg)
        spd_run();tests.CFG=cfg
        suite=unittest.defaultTestLoader.loadTestsFromModule(tests);result=unittest.TestResult();suite.run(result)
        report={'passed':result.wasSuccessful(),'tests_run':result.testsRun,
                'errors':[{'test':str(t),'traceback':s} for t,s in result.errors],
                'failures':[{'test':str(t),'traceback':s} for t,s in result.failures]}
        write('unit_test_results.json',report)
        if not result.wasSuccessful():raise AssertionError('Unit suite failure, persisted')
        write('study_summary.json',{'validation_passed':True,'status':'awaiting_report_plots_protection','counts':counts,
             'models':cfg['mechanisms'],'CPU':True,'dtype':'float64','training_steps':0,'optimizer_steps':0,'Step1C_started':False})
        print('VALIDATION_COMPLETE',counts,flush=True)
    except Exception as e:
        write('failure.json',{'phase':phase,'error':repr(e),'traceback':traceback.format_exc(),
                             'current_run_stopped':True,'training_steps':0})
        raise
if __name__=='__main__':main()
